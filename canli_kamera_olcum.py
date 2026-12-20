# Canli kamera ve kayitli video uzerinden rPPG nabiz olcumu

import argparse
import csv
import os
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from nabiz_algoritmalari import (
    FaceROITracker,
    analyze_rppg,
    save_measurement_plots,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar")
LIVE_SAVE_DIR = os.path.join(RESULTS_DIR, "canli_olcumler")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "deney_sonuclari.csv")


def ensure_summary_csv() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if not os.path.exists(SUMMARY_CSV):
        with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "tarih",
                    "etiket",
                    "sure_sn",
                    "gercek_bpm",
                    "green_bpm",
                    "green_snr_db",
                    "chrom_bpm",
                    "chrom_snr_db",
                    "pos_bpm",
                    "pos_snr_db",
                    "grafik_dosyasi",
                ]
            )


def append_summary_row(etiket, sure_sn, gercek_bpm, results, grafik_dosyasi):
    ensure_summary_csv()
    with open(SUMMARY_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                etiket,
                f"{sure_sn:.1f}",
                f"{gercek_bpm:.1f}" if gercek_bpm is not None else "",
                f"{results['Green'].bpm:.2f}",
                f"{results['Green'].snr_db:.2f}",
                f"{results['CHROM'].bpm:.2f}",
                f"{results['CHROM'].snr_db:.2f}",
                f"{results['POS'].bpm:.2f}",
                f"{results['POS'].snr_db:.2f}",
                os.path.basename(grafik_dosyasi),
            ]
        )


def save_raw_signal_csv(
    csv_path: str, timestamps: np.ndarray, rgb_values: np.ndarray
) -> None:
    t0 = timestamps[0]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["zaman_sn", "R", "G", "B"])
        for t, (r, g, b) in zip(timestamps, rgb_values):
            writer.writerow([f"{t - t0:.4f}", f"{r:.4f}", f"{g:.4f}", f"{b:.4f}"])


def assess_lighting(rgb_mean):
    if rgb_mean is None:
        return "Yuz Bekleniyor", (160, 170, 185)
    luma = 0.299 * rgb_mean[0] + 0.587 * rgb_mean[1] + 0.114 * rgb_mean[2]
    if luma < 65:
        return "Isik: Cok Karanlik", (70, 90, 255)
    elif luma < 95:
        return "Isik: Biraz Los", (60, 200, 255)
    elif luma > 230:
        return "Isik: Cok Parlak", (60, 180, 255)
    else:
        return "Isik: Iyi", (80, 235, 130)


def assess_quality(results):
    pos_r = results["POS"]
    chr_r = results["CHROM"]
    best_snr = max(pos_r.snr_db, chr_r.snr_db)
    diff = abs(pos_r.bpm - chr_r.bpm)

    if best_snr >= 0.5 or (diff <= 3.0 and best_snr >= -1.5):
        return "Yuksek", (80, 235, 130), True
    elif best_snr >= -3.0 or diff <= 5.0:
        return "Orta", (60, 215, 255), True
    else:
        return "Dusuk", (70, 95, 255), False


def bpm_category_text(bpm: float) -> str:
    if bpm < 60:
        return "Dusuk / Sporcu Dinlenme (<60 BPM)"
    elif bpm <= 100:
        return "Normal Dinlenme Araligi (60-100 BPM)"
    else:
        return "Yuksek Nabiz / Heyecan-Egzersiz (>100 BPM)"


def draw_live_waveform(canvas, signal, panel_height=115):
    H, W = canvas.shape[:2]
    panel = np.full((panel_height, W, 3), (20, 22, 28), dtype=np.uint8)

    for y in range(25, panel_height, 28):
        cv2.line(panel, (0, y), (W, y), (40, 44, 54), 1)

    cv2.putText(
        panel,
        "Canli PPG Kalp Dalgasi (POS Yontemi - Bandpass 0.75-3.0 Hz)",
        (12, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (190, 210, 230),
        1,
        cv2.LINE_AA,
    )

    if signal is not None and len(signal) > 20:
        seg = signal[-180:]
        seg = seg - np.mean(seg)
        max_abs = np.max(np.abs(seg))
        if max_abs > 1e-8:
            seg = seg / max_abs

        pts = []
        n = len(seg)
        margin_x = 16
        plot_w = W - 2 * margin_x
        mid_y = int(panel_height * 0.63)
        amp_y = int(panel_height * 0.29)

        for i, val in enumerate(seg):
            px = int(margin_x + (i / max(1, n - 1)) * plot_w)
            py = int(mid_y - val * amp_y)
            pts.append((px, py))

        cv2.polylines(
            panel,
            [np.array(pts, dtype=np.int32)],
            isClosed=False,
            color=(80, 235, 140),
            thickness=2,
            lineType=cv2.LINE_AA,
        )
    else:
        cv2.putText(
            panel,
            "Sinyal toplaniyor... Yuzunuzu isiga donuk ve sabit tutun.",
            (12, int(panel_height * 0.65)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (140, 155, 175),
            1,
            cv2.LINE_AA,
        )

    return np.vstack([canvas, panel])


def draw_result_card(vis, final_results, saved_filename):
    H, W = vis.shape[:2]
    card_w = min(W - 36, 570)
    card_h = 262
    x1 = (W - card_w) // 2
    y1 = max(84, (H - card_h) // 2)
    x2 = x1 + card_w
    y2 = y1 + card_h

    pos_r = final_results["POS"]
    chr_r = final_results["CHROM"]
    grn_r = final_results["Green"]
    qual_txt, qual_col, is_reliable = assess_quality(final_results)
    border_col = qual_col

    overlay = vis.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 22, 30), -1)
    vis = cv2.addWeighted(overlay, 0.90, vis, 0.10, 0)
    cv2.rectangle(vis, (x1, y1), (x2, y2), border_col, 2)

    title_str = (
        "OLCUM TAMAMLANDI (15 sn Sonuc)"
        if is_reliable
        else "UYARI: ISIK / HAREKET GURULTUSU YUKSEK!"
    )
    cv2.putText(
        vis,
        title_str,
        (x1 + 18, y1 + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        border_col,
        2,
        cv2.LINE_AA,
    )
    cv2.line(vis, (x1 + 16, y1 + 44), (x2 - 16, y1 + 44), (60, 70, 85), 1)

    main_bpm_str = f"NABZINIZ: {pos_r.bpm:.0f} BPM"
    cv2.putText(
        vis,
        main_bpm_str,
        (x1 + 22, y1 + 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.30,
        (255, 255, 255) if is_reliable else (170, 185, 255),
        3,
        cv2.LINE_AA,
    )

    sub_msg = (
        bpm_category_text(pos_r.bpm)
        if is_reliable
        else "Yuzu isiga donuk tutun (ters isik olmasin) ve sabit durun!"
    )
    cv2.putText(
        vis,
        sub_msg,
        (x1 + 22, y1 + 132),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (170, 220, 255) if is_reliable else (110, 150, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Sinyal Kalitesi: {qual_txt}  (SNR: {pos_r.snr_db:+.1f} dB)",
        (x1 + 22, y1 + 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        qual_col,
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        vis,
        f"POS: {pos_r.bpm:.1f} BPM   |   CHROM: {chr_r.bpm:.1f} BPM   |   Green: {grn_r.bpm:.1f} BPM",
        (x1 + 22, y1 + 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (200, 210, 225),
        1,
        cv2.LINE_AA,
    )

    cv2.line(vis, (x1 + 16, y1 + 206), (x2 - 16, y1 + 206), (60, 70, 85), 1)
    cv2.putText(
        vis,
        f"Grafik kaydedildi: {saved_filename}",
        (x1 + 18, y1 + 228),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (140, 160, 180),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        "[BOSLUK]: Tekrar Olc   |   [C]: Canli Moda Don   |   [Q]: Cikis",
        (x1 + 18, y1 + 248),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (100, 240, 255),
        1,
        cv2.LINE_AA,
    )
    return vis


def draw_overlay(
    frame,
    face_box,
    rois,
    rgb_mean,
    live_results,
    smooth_bpm,
    mode,
    elapsed_rec,
    target_duration,
    final_results,
    saved_filename,
    live_fps=0.0,
):
    vis = frame.copy()
    H, W = vis.shape[:2]

    # Ust bilgi paneli
    header = np.full((84, W, 3), (18, 20, 26), dtype=np.uint8)
    cv2.line(header, (0, 83), (W, 83), (50, 56, 68), 1)

    if face_box is not None and rois is not None:
        fx, fy, fw, fh = face_box
        cv2.rectangle(vis, (fx, fy), (fx + fw, fy + fh), (255, 160, 60), 2)
        for roi_name, (rx, ry, rw, rh) in rois.items():
            cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (60, 235, 120), 2)
            cv2.putText(
                vis,
                roi_name,
                (rx, max(14, ry - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (60, 235, 120),
                1,
                cv2.LINE_AA,
            )

    light_txt, light_col = assess_lighting(rgb_mean)
    fps_str = f"FPS:{live_fps:.0f}" if live_fps > 0 else ""

    if mode == "RECORDING":
        rem = max(0.0, target_duration - elapsed_rec)
        pct = min(1.0, elapsed_rec / max(0.1, target_duration))
        bar_w = int((W - 24) * pct)
        cv2.rectangle(header, (12, 58), (W - 12, 74), (55, 60, 72), -1)
        cv2.rectangle(header, (12, 58), (12 + bar_w, 74), (80, 235, 130), -1)

        cv2.putText(
            header,
            f"KESIN OLCUM ALINIYOR | Kalan: {rem:4.1f} sn (Sabit durun!)",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (80, 245, 140),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            header,
            f"{light_txt}   |   {fps_str}",
            (12, 49),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            light_col,
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            header,
            f"[BOSLUK]: {target_duration:.0f}sn Kesin Olcum | [R]: Sifirla | [Q]: Cikis  {fps_str}",
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (220, 228, 240),
            1,
            cv2.LINE_AA,
        )
        if live_results is not None and smooth_bpm is not None:
            pos_r = live_results["POS"]
            chr_r = live_results["CHROM"]
            grn_r = live_results["Green"]
            q_txt, q_col, is_rel = assess_quality(live_results)

            cv2.putText(
                header,
                f"NABIZ: {smooth_bpm:.0f} BPM",
                (12, 64),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.88,
                (90, 245, 150) if is_rel else (90, 175, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                header,
                f"POS:{pos_r.bpm:.1f}  CHROM:{chr_r.bpm:.1f}  Green:{grn_r.bpm:.1f}",
                (260, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (195, 218, 238),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                header,
                f"{light_txt} | Kalite: {q_txt}",
                (260, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                q_col,
                1,
                cv2.LINE_AA,
            )
        else:
            msg = (
                f"Yuz algilandi ({light_txt}) - 5 sn sabit durun..."
                if face_box is not None
                else "Yuz algilanamadi! Kameraya duz ve aydinlikta bakin."
            )
            cv2.putText(
                header,
                msg,
                (12, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (140, 210, 255) if face_box is not None else (80, 110, 255),
                1,
                cv2.LINE_AA,
            )

    if mode == "RESULT" and final_results is not None:
        vis = draw_result_card(vis, final_results, saved_filename)

    combined = np.vstack([header, vis])

    if mode == "RESULT" and final_results is not None:
        wave_sig = final_results["POS"].filtered_signal
    elif live_results is not None:
        wave_sig = live_results["POS"].filtered_signal
    else:
        wave_sig = None

    return draw_live_waveform(combined, wave_sig)


def print_results_table(results, gercek_bpm=None):
    print("\n--- rPPG Nabiz Sonuclari ---")
    for name in ["Green", "CHROM", "POS"]:
        r = results[name]
        line = f"{name:<6} | {r.bpm:6.2f} BPM | {r.peak_hz:.3f} Hz | SNR: {r.snr_db:5.2f} dB"
        if gercek_bpm:
            line += f" | Hata: {abs(r.bpm - gercek_bpm):.2f}"
        print(line)
    if gercek_bpm:
        print(f"Referans Nabiz: {gercek_bpm:.1f} BPM")
    print()


def _try_read_nonblack(cap, attempts=20):
    for _ in range(attempts):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0 and float(frame.mean()) > 2.0:
            return True
        time.sleep(0.03)
    return False


def open_camera(source):
    if isinstance(source, str) and not source.isdigit():
        return cv2.VideoCapture(source)

    camera_idx = int(source)

    if camera_idx == 0:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        for _ in range(15):
            cap.read()
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        return cap

    # Harici kameralar icin uyumlu backend secimi
    for backend_name, backend in [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW), ("AUTO", cv2.CAP_ANY)]:
        cap = cv2.VideoCapture(camera_idx, backend)
        if cap.isOpened():
            if _try_read_nonblack(cap, attempts=25):
                print(f"Kamera {camera_idx} ({backend_name}) acildi.")
                return cap
            cap.release()

    return cv2.VideoCapture(camera_idx)


def save_live_artifacts_async(etiket, t_arr, rgb_arr, t_u, rgb_u, results, roi_snap):
    try:
        os.makedirs(LIVE_SAVE_DIR, exist_ok=True)
        plot_path = os.path.join(LIVE_SAVE_DIR, f"{etiket}_analiz.png")
        sig_csv = os.path.join(LIVE_SAVE_DIR, f"{etiket}_sinyal.csv")
        save_raw_signal_csv(sig_csv, t_arr, rgb_arr)
        save_measurement_plots(
            plot_path, t_u, rgb_u, results, title_prefix=f"Canli Olcum: {etiket}"
        )
        if roi_snap is not None:
            cv2.imwrite(os.path.join(LIVE_SAVE_DIR, f"{etiket}_roi.png"), roi_snap)
        print(f"Grafik kaydedildi: {plot_path}", flush=True)
    except Exception as exc:
        print(f"Kayit hatasi: {exc}", flush=True)


def run_live_camera(camera_source, duration_sec):
    os.makedirs(LIVE_SAVE_DIR, exist_ok=True)
    cap = open_camera(camera_source)
    if not cap.isOpened():
        raise RuntimeError(f"Kamera ({camera_source}) acilamadi.")

    tracker = FaceROITracker(smooth_alpha=0.15, deadband_px=12.0)

    live_times = deque(maxlen=380)
    live_rgbs = deque(maxlen=380)
    bpm_history = deque(maxlen=6)
    live_results = None
    smooth_bpm = None
    last_live_compute = 0.0

    mode = "LIVE"
    rec_start_time = 0.0
    rec_times = []
    rec_rgbs = []
    saved_roi_snapshot = None
    final_results = None
    saved_filename = ""

    window_name = "rPPG Temassiz Nabiz Olcumu"
    print(f"Kamera acildi. [BOSLUK]: {duration_sec:.0f}sn olcum | [C]: Canli mod | [R]: Sifirla | [M]: Ayna | [Q]: Cikis")

    live_fps = 0.0
    fps_times = deque(maxlen=30)
    mirror_mode = str(camera_source) == "0"

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Kameradan kare alinamadi, cikiliyor...")
                break

            now = time.perf_counter()
            fps_times.append(now)
            if len(fps_times) >= 5:
                live_fps = (len(fps_times) - 1) / max(1e-3, fps_times[-1] - fps_times[0])
            if frame.shape[1] > 720:
                scale = 640.0 / frame.shape[1]
                frame = cv2.resize(frame, (640, int(frame.shape[0] * scale)))
            if mirror_mode:
                frame = cv2.flip(frame, 1)

            face_box = tracker.detect_face(frame)
            rois = tracker.get_sub_rois(face_box) if face_box is not None else None
            if face_box is not None and rois is not None and face_box[1] < 18:
                rois.pop("alin", None)

            rgb_mean = None
            if rois is not None:
                rgb_mean, _ = tracker.extract_skin_rgb_mean(frame, rois, use_skin_mask=False)

            if rgb_mean is not None:
                live_times.append(now)
                live_rgbs.append(rgb_mean)

                if mode == "RECORDING":
                    rec_times.append(now)
                    rec_rgbs.append(rgb_mean)
                    if saved_roi_snapshot is None and (now - rec_start_time) >= 2.0:
                        snap = frame.copy()
                        fx, fy, fw, fh = face_box
                        cv2.rectangle(snap, (fx, fy), (fx + fw, fy + fh), (255, 160, 60), 2)
                        for rname, (rx, ry, rw, rh) in rois.items():
                            cv2.rectangle(snap, (rx, ry), (rx + rw, ry + rh), (60, 235, 120), 2)
                        saved_roi_snapshot = snap

            # Canli dalga ve anlik BPM guncellemesi
            if (
                mode in ("LIVE", "RECORDING")
                and len(live_times) >= 90
                and (live_times[-1] - live_times[0]) >= 5.0
                and (now - last_live_compute) >= 0.6
            ):
                try:
                    _, _, _, live_results = analyze_rppg(
                        np.array(live_times), np.array(live_rgbs), target_fs=30.0
                    )
                    bpm_history.append(live_results["POS"].bpm)
                    smooth_bpm = float(np.median(bpm_history))
                    last_live_compute = now
                except Exception:
                    pass

            elapsed_rec = (now - rec_start_time) if mode == "RECORDING" else 0.0

            # Olcum suresi doldugunda sonucu hesapla ve ekranda goster
            if mode == "RECORDING" and elapsed_rec >= duration_sec:
                if len(rec_times) >= 60:
                    t_arr = np.array(rec_times)
                    rgb_arr = np.array(rec_rgbs)
                    t_u, rgb_u, _, final_results = analyze_rppg(
                        t_arr, rgb_arr, target_fs=30.0
                    )
                    print_results_table(final_results)

                    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
                    etiket = f"Canli_{ts_tag}"
                    saved_filename = f"{etiket}_analiz.png"

                    # Grafik kaydini arka planda calistir
                    threading.Thread(
                        target=save_live_artifacts_async,
                        args=(
                            etiket,
                            t_arr,
                            rgb_arr,
                            t_u,
                            rgb_u,
                            final_results,
                            saved_roi_snapshot.copy() if saved_roi_snapshot is not None else None,
                        ),
                        daemon=True,
                    ).start()

                    mode = "RESULT"
                else:
                    print("Yeterli yuz verisi toplanamadi, tekrar deneyin.")
                    mode = "LIVE"

            vis = draw_overlay(
                frame,
                face_box,
                rois,
                rgb_mean,
                live_results,
                smooth_bpm,
                mode,
                elapsed_rec,
                duration_sec,
                final_results,
                saved_filename,
                live_fps=live_fps,
            )
            cv2.imshow(window_name, vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord(" "):
                if mode != "RECORDING":
                    mode = "RECORDING"
                    rec_start_time = time.perf_counter()
                    rec_times = []
                    rec_rgbs = []
                    saved_roi_snapshot = None
                    final_results = None
                    print(f"\n{duration_sec:.0f} saniyelik olcum basladi...")
            elif key in (ord("c"), ord("C")):
                if mode == "RESULT":
                    mode = "LIVE"
            elif key in (ord("m"), ord("M")):
                mirror_mode = not mirror_mode
            elif key in (ord("r"), ord("R")):
                mode = "LIVE"
                live_times.clear()
                live_rgbs.clear()
                bpm_history.clear()
                live_results = None
                smooth_bpm = None
                final_results = None
                tracker.reset()
                print("Yeni kisi icin tampon sifirlandi.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_video_file(video_path, etiket, gercek_bpm):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video bulunamadi: {video_path}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1.0 or np.isnan(fps):
        fps = 30.0

    tracker = FaceROITracker(smooth_alpha=0.15, deadband_px=12.0)
    times = []
    rgbs = []
    roi_snap = None
    frame_idx = 0

    print(f"Video analiz ediliyor: {video_path} (FPS: {fps:.2f})")
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        face_box = tracker.detect_face(frame)
        if face_box is not None:
            rois = tracker.get_sub_rois(face_box)
            rgb_mean, _ = tracker.extract_skin_rgb_mean(frame, rois)
            if rgb_mean is not None:
                times.append(frame_idx / fps)
                rgbs.append(rgb_mean)
                if roi_snap is None and frame_idx >= int(fps):
                    roi_snap = frame.copy()
                    fx, fy, fw, fh = face_box
                    cv2.rectangle(roi_snap, (fx, fy), (fx + fw, fy + fh), (255, 160, 60), 2)
                    for rname, (rx, ry, rw, rh) in rois.items():
                        cv2.rectangle(roi_snap, (rx, ry), (rx + rw, ry + rh), (60, 235, 120), 2)
        frame_idx += 1

    cap.release()
    if len(times) < 60:
        raise RuntimeError("Videoda yeterli sayida yuz karesi tespit edilemedi.")

    t_arr = np.array(times)
    rgb_arr = np.array(rgbs)
    t_u, rgb_u, _, results = analyze_rppg(t_arr, rgb_arr, target_fs=30.0)
    print_results_table(results, gercek_bpm=gercek_bpm)

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    label = etiket if etiket else base_name
    safe_label = "".join(c if (c.isalnum() or c in "-_") else "_" for c in label)

    plot_path = os.path.join(RESULTS_DIR, f"{safe_label}_analiz.png")
    sig_csv = os.path.join(RESULTS_DIR, f"{safe_label}_sinyal.csv")
    save_raw_signal_csv(sig_csv, t_arr, rgb_arr)
    save_measurement_plots(
        plot_path, t_u, rgb_u, results, title_prefix=f"Video: {label}", reference_bpm=gercek_bpm
    )
    if roi_snap is not None:
        cv2.imwrite(os.path.join(RESULTS_DIR, f"{safe_label}_roi.png"), roi_snap)

    append_summary_row(label, float(t_arr[-1] - t_arr[0]), gercek_bpm, results, plot_path)
    print(f"Grafik kaydedildi: {plot_path}")


def run_synthetic_test() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rng = np.random.default_rng(42)
    fs = 30.0
    duration = 20.0
    t = np.arange(0.0, duration, 1.0 / fs)
    true_bpm = 78.0
    f_hr = true_bpm / 60.0

    pulse = np.sin(2 * np.pi * f_hr * t) + 0.35 * np.sin(4 * np.pi * f_hr * t + 0.6)
    intensity_artifact = (
        1.8 * np.sin(2 * np.pi * 0.25 * t)
        + 0.9 * np.sin(2 * np.pi * 1.85 * t)
    )

    R = 175.0 + intensity_artifact - 0.25 * pulse + rng.normal(0, 0.20, len(t))
    G = 135.0 + intensity_artifact - 1.15 * pulse + rng.normal(0, 0.20, len(t))
    B = 115.0 + intensity_artifact - 0.55 * pulse + rng.normal(0, 0.20, len(t))
    rgb = np.column_stack([R, G, B])

    t_u, rgb_u, _, results = analyze_rppg(t, rgb, target_fs=fs)
    print(f"\nSentetik test - Hedef: {true_bpm:.1f} BPM")
    print_results_table(results, gercek_bpm=true_bpm)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Temassiz Nabiz Olcumu (rPPG)"
    )
    parser.add_argument("--kamera", type=str, default="0", help="Kamera indeksi (0, 1...) veya telefon IP URL (orn. http://192.168.1.20:8080/video)")
    parser.add_argument("--sure", type=float, default=15.0, help="Kesin olcum suresi saniye (varsayilan: 15)")
    parser.add_argument("--video", type=str, default=None, help="Kayitli video dosya yolu")
    parser.add_argument("--etiket", type=str, default=None, help="Video modu icin deney etiketi")
    parser.add_argument("--gercek", type=float, default=None, help="Referans gercek nabiz (BPM)")
    parser.add_argument("--sentetik-test", action="store_true", help="Sentetik dogrulama testi")
    args = parser.parse_args()

    if args.sentetik_test:
        run_synthetic_test()
    elif args.video:
        run_video_file(args.video, args.etiket, args.gercek)
    else:
        run_live_camera(args.kamera, args.sure)


if __name__ == "__main__":
    main()
