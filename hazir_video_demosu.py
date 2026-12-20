# UBFC-rPPG video uzerinden canli demo oynatici

import argparse
import os
import time
from collections import deque

import cv2
import numpy as np

from canli_kamera_olcum import draw_live_waveform
from nabiz_algoritmalari import FaceROITracker, analyze_rppg
from veri_seti_test_et import DATA_DIR, load_ubfc_ground_truth


def run_demo(subject_name):
    sub_dir = os.path.join(DATA_DIR, subject_name)
    vid_path = os.path.join(sub_dir, "vid.avi")
    gt_path = os.path.join(sub_dir, "ground_truth.txt")

    if not os.path.exists(vid_path) or not os.path.exists(gt_path):
        raise FileNotFoundError(f"Denek dosyalari bulunamadi: {sub_dir}")

    _, gt_hr, gt_time = load_ubfc_ground_truth(gt_path)
    cap = cv2.VideoCapture(vid_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1.0 or np.isnan(fps):
        fps = 30.0

    tracker = FaceROITracker(smooth_alpha=0.25)
    buf_times = deque(maxlen=420)
    buf_rgbs = deque(maxlen=420)
    live_res = None

    win_name = f"UBFC-rPPG Video Demosu - {subject_name}"
    idx = 0
    frame_delay_ms = max(1, int(1000 / fps))

    print(f"Video oynatiliyor: {subject_name} ([Q] ile cikis)")
    try:
        while True:
            t_loop = time.perf_counter()
            ret, frame = cap.read()
            if not ret or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                idx = 0
                buf_times.clear()
                buf_rgbs.clear()
                live_res = None
                tracker.reset()
                continue

            t_val = float(gt_time[idx]) if idx < len(gt_time) else (idx / fps)
            cur_gt_hr = float(gt_hr[idx]) if idx < len(gt_hr) else float(np.mean(gt_hr))

            face_box = tracker.detect_face(frame)
            rois = tracker.get_sub_rois(face_box) if face_box is not None else None
            if rois is not None:
                rgb_mean, _ = tracker.extract_skin_rgb_mean(frame, rois)
                if rgb_mean is not None:
                    buf_times.append(t_val)
                    buf_rgbs.append(rgb_mean)

            if len(buf_times) >= 150 and idx % 15 == 0:
                try:
                    _, _, _, live_res = analyze_rppg(
                        np.array(buf_times), np.array(buf_rgbs), target_fs=30.0
                    )
                except Exception:
                    pass

            vis = frame.copy()
            H, W = vis.shape[:2]
            overlay = vis.copy()
            cv2.rectangle(overlay, (0, 0), (W, 78), (18, 20, 26), -1)
            vis = cv2.addWeighted(overlay, 0.75, vis, 0.25, 0)

            if face_box is not None and rois is not None:
                fx, fy, fw, fh = face_box
                cv2.rectangle(vis, (fx, fy), (fx + fw, fy + fh), (255, 160, 60), 2)
                for rname, (rx, ry, rw, rh) in rois.items():
                    cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (60, 235, 120), 2)
                    cv2.putText(
                        vis, rname, (rx, max(14, ry - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 235, 120), 1, cv2.LINE_AA
                    )

            cv2.putText(
                vis,
                f"UBFC-rPPG ({subject_name})  |  Gercek Oksimetre: {cur_gt_hr:.1f} BPM  |  [Q]: Cikis",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (100, 230, 255),
                2,
                cv2.LINE_AA,
            )

            if live_res is not None:
                pos_bpm = live_res["POS"].bpm
                chr_bpm = live_res["CHROM"].bpm
                grn_bpm = live_res["Green"].bpm
                err = abs(pos_bpm - cur_gt_hr)
                cv2.putText(
                    vis,
                    f"POS: {pos_bpm:.1f} BPM (Hata: {err:.1f})  |  CHROM: {chr_bpm:.1f}  |  Green: {grn_bpm:.1f}",
                    (12, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    (80, 245, 140),
                    2,
                    cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    vis,
                    "Ilk 5 saniyelik pencere dolduruluyor...",
                    (12, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (190, 200, 220),
                    1,
                    cv2.LINE_AA,
                )

            sig = live_res["POS"].filtered_signal if live_res is not None else None
            vis = draw_live_waveform(vis, sig)
            cv2.imshow(win_name, vis)

            spent_ms = int((time.perf_counter() - t_loop) * 1000)
            wait_ms = max(1, frame_delay_ms - spent_ms)
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="UBFC-rPPG Video Demo")
    parser.add_argument("--denek", type=str, default="subject1")
    args = parser.parse_args()
    run_demo(args.denek)


if __name__ == "__main__":
    main()
