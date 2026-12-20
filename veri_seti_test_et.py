# UBFC-rPPG veri seti toplu degerlendirme ve grafik uretimi

import csv
import os
import time

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nabiz_algoritmalari import (
    FaceROITracker,
    analyze_rppg,
    bandpass_filter,
    estimate_bpm_fft,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "veri_seti", "UBFC-rPPG")
OUT_DIR = os.path.join(BASE_DIR, "sonuclar", "ubfc_sonuclari")
SUMMARY_CSV = os.path.join(BASE_DIR, "sonuclar", "deney_sonuclari.csv")


def load_ubfc_ground_truth(gt_path):
    arr = np.loadtxt(gt_path)
    if arr.ndim != 2 or arr.shape[0] < 3:
        raise ValueError(f"Beklenmeyen ground_truth.txt formati: {arr.shape}")
    gt_ppg = arr[0, :].astype(np.float64)
    gt_hr = arr[1, :].astype(np.float64)
    gt_time = arr[2, :].astype(np.float64)
    gt_time = gt_time - gt_time[0]
    return gt_ppg, gt_hr, gt_time


def extract_video_rgb(video_path, gt_time):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1.0 or np.isnan(fps):
        fps = 30.0

    tracker = FaceROITracker(smooth_alpha=0.25)
    rgbs = []
    times = []
    valid_indices = []
    roi_snap = None
    idx = 0
    n_gt = len(gt_time)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        face_box = tracker.detect_face(frame)
        if face_box is not None:
            rois = tracker.get_sub_rois(face_box)
            rgb_mean, _ = tracker.extract_skin_rgb_mean(frame, rois)
            if rgb_mean is not None:
                t_val = float(gt_time[idx]) if idx < n_gt else (idx / fps)
                times.append(t_val)
                rgbs.append(rgb_mean)
                valid_indices.append(idx)

                if roi_snap is None and idx >= 30:
                    snap = frame.copy()
                    fx, fy, fw, fh = face_box
                    cv2.rectangle(snap, (fx, fy), (fx + fw, fy + fh), (255, 160, 60), 2)
                    for rname, (rx, ry, rw, rh) in rois.items():
                        cv2.rectangle(snap, (rx, ry), (rx + rw, ry + rh), (60, 235, 120), 2)
                        cv2.putText(
                            snap,
                            rname,
                            (rx, max(14, ry - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (60, 235, 120),
                            1,
                            cv2.LINE_AA,
                        )
                    roi_snap = snap
        idx += 1

    cap.release()
    if len(times) < 90:
        raise RuntimeError(f"Yeterli yuz karesi bulunamadi ({len(times)} kare).")

    return (
        np.array(times, dtype=np.float64),
        np.array(rgbs, dtype=np.float64),
        np.array(valid_indices, dtype=np.int64),
        roi_snap,
    )


def evaluate_sliding_windows(t_u, rgb_u, gt_ppg_u, gt_hr_u, fs, win_sec=15.0, step_sec=5.0):
    win_n = int(win_sec * fs)
    step_n = int(step_sec * fs)
    N = len(t_u)

    win_centers = []
    win_gt = []
    win_preds = {"Green": [], "CHROM": [], "POS": []}
    win_snrs = {"Green": [], "CHROM": [], "POS": []}

    starts = list(range(0, max(1, N - win_n + 1), step_n))
    for s in starts:
        e = min(N, s + win_n)
        if (e - s) < int(10 * fs):
            continue
        t_seg = t_u[s:e]
        rgb_seg = rgb_u[s:e]
        gt_hr_seg = float(np.mean(gt_hr_u[s:e]))
        gt_ppg_filt = bandpass_filter(gt_ppg_u[s:e], fs)
        gt_fft_bpm, _, _, _, _ = estimate_bpm_fft(gt_ppg_filt, fs)
        ref_bpm = gt_hr_seg if abs(gt_hr_seg - gt_fft_bpm) <= 10.0 else gt_fft_bpm

        _, _, _, res = analyze_rppg(t_seg, rgb_seg, target_fs=fs)
        win_centers.append(float(0.5 * (t_seg[0] + t_seg[-1])))
        win_gt.append(ref_bpm)
        for m in ["Green", "CHROM", "POS"]:
            win_preds[m].append(res[m].bpm)
            win_snrs[m].append(res[m].snr_db)

    return {
        "centers": np.array(win_centers),
        "gt": np.array(win_gt),
        "preds": {m: np.array(v) for m, v in win_preds.items()},
        "snrs": {m: np.array(v) for m, v in win_snrs.items()},
    }


def save_subject_comparison_plot(out_path, subject_name, t_u, gt_ppg_filt, results, gt_bpm, win_data):
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 10.0), dpi=220)
    plt.subplots_adjust(hspace=0.42)

    ax1 = axes[0]
    t_mid = 0.5 * (t_u[0] + t_u[-1])
    zoom_mask = (t_u >= max(t_u[0], t_mid - 6.0)) & (t_u <= min(t_u[-1], t_mid + 6.0))
    tz = t_u[zoom_mask]

    gt_z = gt_ppg_filt[zoom_mask]
    gt_z = (gt_z - np.mean(gt_z)) / (np.std(gt_z) + 1e-8)

    pos_z = results["POS"].filtered_signal[zoom_mask]
    pos_z = (pos_z - np.mean(pos_z)) / (np.std(pos_z) + 1e-8)
    if np.corrcoef(gt_z, pos_z)[0, 1] < 0:
        pos_z = -pos_z

    ax1.plot(tz, gt_z, color="#d62728", linewidth=1.8, label="Tibbi Parmak Oksimetresi (Ground Truth PPG)")
    ax1.plot(tz, pos_z, color="#1f77b4", linewidth=1.6, linestyle="--", label="Web Kamerasi Tahmini (POS rPPG)")
    ax1.set_title(
        f"UBFC-rPPG {subject_name} - 1. Tibbi Oksimetre PPG vs Kamera POS rPPG Dalga Formu (12 sn Kesit)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Zaman (saniye)")
    ax1.set_ylabel("Normalize Genlik (z-skor)")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2 = axes[1]
    styles = {
        "Green": ("#2ca02c", "--", 1.2),
        "CHROM": ("#ff7f0e", "-.", 1.3),
        "POS": ("#1f77b4", "-", 1.7),
    }
    for name in ["Green", "CHROM", "POS"]:
        r = results[name]
        p_norm = r.power_spectrum / (np.max(r.power_spectrum) + 1e-12)
        color, ls, lw = styles[name]
        ax2.plot(
            r.freqs_hz * 60.0,
            p_norm,
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=f"{name}: {r.bpm:.1f} BPM (SNR={r.snr_db:.1f} dB)",
        )
    ax2.axvline(
        gt_bpm,
        color="#d62728",
        linestyle=":",
        linewidth=2.2,
        label=f"Tibbi Oksimetre Ortalama Nabiz: {gt_bpm:.1f} BPM",
    )
    ax2.set_title("2. FFT Guc Spektrumu Karsilastirmasi (45 - 180 BPM)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Nabiz (BPM)")
    ax2.set_ylabel("Normalize Spektral Guc")
    ax2.set_xlim(45, 180)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.35)

    ax3 = axes[2]
    wc = win_data["centers"]
    if len(wc) > 0:
        ax3.plot(wc, win_data["gt"], "o-", color="#111111", linewidth=2.2, label="Tibbi Oksimetre (Gercek)")
        ax3.plot(wc, win_data["preds"]["Green"], "^--", color="#2ca02c", linewidth=1.2, label="Green")
        ax3.plot(wc, win_data["preds"]["CHROM"], "s-.", color="#ff7f0e", linewidth=1.3, label="CHROM")
        ax3.plot(wc, win_data["preds"]["POS"], "D-", color="#1f77b4", linewidth=1.8, label="POS")
    ax3.set_title("3. Zaman Icinde Dinamik Nabiz Takibi (15 sn Kayan Pencere)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Zaman (saniye)")
    ax3.set_ylabel("Nabiz (BPM)")
    ax3.legend(loc="best", ncol=4, fontsize=8.5)
    ax3.grid(True, linestyle="--", alpha=0.35)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(
            f"UBFC-rPPG klasoru bulunamadi: {DATA_DIR}"
        )

    subjects = [
        d
        for d in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, d))
        and os.path.exists(os.path.join(DATA_DIR, d, "vid.avi"))
        and os.path.exists(os.path.join(DATA_DIR, d, "ground_truth.txt"))
    ]
    subjects.sort(key=lambda s: int("".join(c for c in s if c.isdigit()) or "0"))

    if not subjects:
        raise RuntimeError("Islenecek UBFC-rPPG denegi bulunamadi.")

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(SUMMARY_CSV), exist_ok=True)

    print(f"Toplam {len(subjects)} denek analiz ediliyor: {', '.join(subjects)}\n")

    summary_rows = []
    all_win_gt = []
    all_win_preds = {"Green": [], "CHROM": [], "POS": []}

    for idx, sub in enumerate(subjects, start=1):
        t0 = time.perf_counter()
        sub_dir = os.path.join(DATA_DIR, sub)
        gt_path = os.path.join(sub_dir, "ground_truth.txt")
        vid_path = os.path.join(sub_dir, "vid.avi")

        gt_ppg, gt_hr, gt_time = load_ubfc_ground_truth(gt_path)
        times, rgbs, _, roi_snap = extract_video_rgb(vid_path, gt_time)

        t_u, rgb_u, fs, results = analyze_rppg(times, rgbs, target_fs=30.0)
        gt_ppg_u = np.interp(t_u, gt_time, gt_ppg)
        gt_hr_u = np.interp(t_u, gt_time, gt_hr)
        gt_ppg_filt = bandpass_filter(gt_ppg_u, fs)

        win_data = evaluate_sliding_windows(
            t_u, rgb_u, gt_ppg_u, gt_hr_u, fs, win_sec=15.0, step_sec=5.0
        )

        if len(win_data["gt"]) > 0:
            gt_mean_bpm = float(np.mean(win_data["gt"]))
            pred_bpm = {
                m: float(np.median(win_data["preds"][m])) for m in ["Green", "CHROM", "POS"]
            }
            mean_snr = {
                m: float(np.mean(win_data["snrs"][m])) for m in ["Green", "CHROM", "POS"]
            }
            all_win_gt.extend(win_data["gt"].tolist())
            for m in ["Green", "CHROM", "POS"]:
                all_win_preds[m].extend(win_data["preds"][m].tolist())
        else:
            gt_mean_bpm = float(np.mean(gt_hr_u))
            pred_bpm = {m: results[m].bpm for m in ["Green", "CHROM", "POS"]}
            mean_snr = {m: results[m].snr_db for m in ["Green", "CHROM", "POS"]}

        plot_path = os.path.join(OUT_DIR, f"{sub}_analiz.png")
        save_subject_comparison_plot(
            plot_path, sub, t_u, gt_ppg_filt, results, gt_mean_bpm, win_data
        )
        if roi_snap is not None:
            cv2.imwrite(os.path.join(OUT_DIR, f"{sub}_roi.png"), roi_snap)

        elapsed = time.perf_counter() - t0
        print(
            f"[{idx:2d}/{len(subjects)}] {sub:<10} | Gercek: {gt_mean_bpm:6.2f} BPM | "
            f"Green: {pred_bpm['Green']:6.2f} | CHROM: {pred_bpm['CHROM']:6.2f} | "
            f"POS: {pred_bpm['POS']:6.2f}  ({elapsed:.1f}s)",
            flush=True,
        )

        summary_rows.append(
            [
                time.strftime("%Y-%m-%d %H:%M:%S"),
                sub,
                f"{t_u[-1]:.1f}",
                f"{gt_mean_bpm:.2f}",
                f"{pred_bpm['Green']:.2f}",
                f"{mean_snr['Green']:.2f}",
                f"{pred_bpm['CHROM']:.2f}",
                f"{mean_snr['CHROM']:.2f}",
                f"{pred_bpm['POS']:.2f}",
                f"{mean_snr['POS']:.2f}",
                os.path.basename(plot_path),
            ]
        )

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
        writer.writerows(summary_rows)

    if all_win_gt:
        gt_arr = np.array(all_win_gt)
        print(f"\nKayan Pencere Sonuclari ({len(gt_arr)} pencere):")
        for m in ["Green", "CHROM", "POS"]:
            p_arr = np.array(all_win_preds[m])
            mae = float(np.mean(np.abs(p_arr - gt_arr)))
            rmse = float(np.sqrt(np.mean((p_arr - gt_arr) ** 2)))
            r = float(np.corrcoef(gt_arr, p_arr)[0, 1]) if len(gt_arr) > 1 else float("nan")
            print(f"  {m:<6} -> MAE: {mae:.2f} BPM | RMSE: {rmse:.2f} BPM | r: {r:.3f}")

    print(f"\nCSV kaydedildi: {SUMMARY_CSV}")
    print(f"Grafikler: {OUT_DIR}")


if __name__ == "__main__":
    main()
