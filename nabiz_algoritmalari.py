# rPPG temel goruntu ve sinyal isleme modulu (Green, CHROM, POS, Bandpass, FFT)

import os
from dataclasses import dataclass

import cv2
import matplotlib
import numpy as np
from scipy.signal import butter, detrend, filtfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOW_HZ = 0.75
HIGH_HZ = 3.00


@dataclass
class MethodResult:
    name: str
    bpm: float
    peak_hz: float
    snr_db: float
    filtered_signal: np.ndarray
    freqs_hz: np.ndarray
    power_spectrum: np.ndarray


class FaceROITracker:
    def __init__(self, smooth_alpha=0.25, deadband_px=0.0):
        cascade_path = os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
        )
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError(f"Haar cascade yuklenemedi: {cascade_path}")

        self.smooth_alpha = smooth_alpha
        self.deadband_px = deadband_px
        self.smoothed_box = None
        self.missed_frames = 0
        self.max_missed_frames = 15

    def reset(self):
        self.smoothed_box = None
        self.missed_frames = 0

    def detect_face(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        if len(faces) > 0:
            largest = max(faces, key=lambda b: b[2] * b[3])
            box = np.array(largest, dtype=np.float64)
            if self.smoothed_box is None:
                self.smoothed_box = box
            else:
                if self.deadband_px <= 0.0 or np.max(np.abs(box - self.smoothed_box)) > self.deadband_px:
                    self.smoothed_box = (
                        self.smooth_alpha * box
                        + (1.0 - self.smooth_alpha) * self.smoothed_box
                    )
            self.missed_frames = 0
        else:
            self.missed_frames += 1
            if self.missed_frames > self.max_missed_frames:
                self.smoothed_box = None

        if self.smoothed_box is None:
            return None

        x, y, w, h = self.smoothed_box.astype(int)
        H, W = frame_bgr.shape[:2]
        x = max(0, min(x, W - 1))
        y = max(0, min(y, H - 1))
        w = max(1, min(w, W - x))
        h = max(1, min(h, H - y))
        return (x, y, w, h)

    @staticmethod
    def get_sub_rois(face_box):
        x, y, w, h = face_box
        return {
            "alin": (
                int(x + 0.28 * w),
                int(y + 0.08 * h),
                int(0.44 * w),
                int(0.18 * h),
            ),
            "sol_yanak": (
                int(x + 0.14 * w),
                int(y + 0.52 * h),
                int(0.22 * w),
                int(0.20 * h),
            ),
            "sag_yanak": (
                int(x + 0.64 * w),
                int(y + 0.52 * h),
                int(0.22 * w),
                int(0.20 * h),
            ),
        }

    @staticmethod
    def extract_skin_rgb_mean(frame_bgr, rois, use_skin_mask=True):
        H, W = frame_bgr.shape[:2]
        collected_pixels = []
        total_pixels = 0
        skin_pixels = 0

        for rx, ry, rw, rh in rois.values():
            x1 = max(0, rx)
            y1 = max(0, ry)
            x2 = min(W, rx + rw)
            y2 = min(H, ry + rh)
            if x2 <= x1 or y2 <= y1:
                continue

            patch_bgr = frame_bgr[y1:y2, x1:x2]
            n_tot = patch_bgr.shape[0] * patch_bgr.shape[1]
            total_pixels += n_tot
            patch_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)

            if not use_skin_mask:
                gray_p = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
                bright = gray_p > 55
                if int(np.count_nonzero(bright)) >= max(20, int(0.30 * n_tot)):
                    skin_pixels += int(np.count_nonzero(bright))
                    collected_pixels.append(patch_rgb[bright])
                else:
                    skin_pixels += n_tot
                    collected_pixels.append(patch_rgb.reshape(-1, 3))
                continue

            patch_ycrcb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2YCrCb)
            mask = cv2.inRange(
                patch_ycrcb,
                np.array([0, 133, 77], dtype=np.uint8),
                np.array([255, 173, 127], dtype=np.uint8),
            )
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            n_skin = int(np.count_nonzero(mask))
            skin_pixels += n_skin

            if n_skin >= max(20, int(0.25 * n_tot)):
                collected_pixels.append(patch_rgb[mask > 0])
            else:
                collected_pixels.append(patch_rgb.reshape(-1, 3))

        if not collected_pixels:
            return None, 0.0

        all_rgb = np.vstack(collected_pixels).astype(np.float64)
        skin_ratio = (skin_pixels / total_pixels) if total_pixels > 0 else 0.0
        return np.mean(all_rgb, axis=0), skin_ratio


def resample_rgb_signal(timestamps, rgb_values, target_fs=30.0):
    t = np.asarray(timestamps, dtype=np.float64)
    rgb = np.asarray(rgb_values, dtype=np.float64)

    valid = np.concatenate(([True], np.diff(t) > 1e-6))
    t = t[valid]
    rgb = rgb[valid]

    t = t - t[0]
    duration = t[-1]
    if duration <= 1.0:
        raise ValueError("Olcum suresi cok kisa.")

    num_samples = int(np.floor(duration * target_fs))
    t_uniform = np.linspace(0.0, duration, num_samples)
    rgb_uniform = np.zeros((num_samples, 3), dtype=np.float64)
    for ch in range(3):
        rgb_uniform[:, ch] = np.interp(t_uniform, t, rgb[:, ch])

    return t_uniform, rgb_uniform, target_fs


def bandpass_filter(signal, fs, low_hz=LOW_HZ, high_hz=HIGH_HZ, order=4):
    sig = detrend(np.asarray(signal, dtype=np.float64))
    nyq = 0.5 * fs
    low = max(1e-4, low_hz / nyq)
    high = min(0.999, high_hz / nyq)
    b, a = butter(order, [low, high], btype="band")
    if len(sig) <= 3 * max(len(a), len(b)):
        return sig
    return filtfilt(b, a, sig)


def extract_green_signal(rgb):
    g = rgb[:, 1].astype(np.float64)
    mean_g = np.mean(g)
    if abs(mean_g) < 1e-8:
        return np.zeros_like(g)
    return -(g - mean_g) / mean_g


def extract_chrom_signal(rgb, fs, window_sec=1.6):
    N = rgb.shape[0]
    L = max(8, int(round(window_sec * fs)))
    H = np.zeros(N, dtype=np.float64)
    counts = np.zeros(N, dtype=np.float64)

    for start in range(0, N - L + 1):
        end = start + L
        C = rgb[start:end, :]
        mean_c = np.mean(C, axis=0)
        mean_c[mean_c < 1e-8] = 1.0
        Cn = C / mean_c

        Xs = 3.0 * Cn[:, 0] - 2.0 * Cn[:, 1]
        Ys = 1.5 * Cn[:, 0] + Cn[:, 1] - 1.5 * Cn[:, 2]

        std_y = np.std(Ys)
        alpha = (np.std(Xs) / std_y) if std_y > 1e-8 else 0.0
        S = Xs - alpha * Ys
        S = S - np.mean(S)
        H[start:end] += S
        counts[start:end] += 1.0

    counts[counts < 1.0] = 1.0
    return H / counts


def extract_pos_signal(rgb, fs, window_sec=1.6):
    N = rgb.shape[0]
    L = max(8, int(round(window_sec * fs)))
    H = np.zeros(N, dtype=np.float64)
    counts = np.zeros(N, dtype=np.float64)

    for start in range(0, N - L + 1):
        end = start + L
        C = rgb[start:end, :]
        mean_c = np.mean(C, axis=0)
        mean_c[mean_c < 1e-8] = 1.0
        Cn = C / mean_c

        S1 = Cn[:, 1] - Cn[:, 2]
        S2 = -2.0 * Cn[:, 0] + Cn[:, 1] + Cn[:, 2]

        std_s2 = np.std(S2)
        alpha = (np.std(S1) / std_s2) if std_s2 > 1e-8 else 0.0
        h = S1 + alpha * S2
        h = h - np.mean(h)
        H[start:end] += h
        counts[start:end] += 1.0

    counts[counts < 1.0] = 1.0
    return H / counts


def estimate_bpm_fft(filtered_sig, fs, low_hz=LOW_HZ, high_hz=HIGH_HZ):
    sig = np.asarray(filtered_sig, dtype=np.float64)
    N = len(sig)
    if N < 16:
        return 0.0, 0.0, -20.0, np.array([0.0]), np.array([0.0])

    windowed = sig * np.hanning(N)
    nfft = max(4096, 1 << int(np.ceil(np.log2(N * 8))))
    fft_vals = np.fft.rfft(windowed, n=nfft)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    power = np.abs(fft_vals) ** 2

    band_mask = (freqs >= low_hz) & (freqs <= high_hz)
    band_freqs = freqs[band_mask]
    band_power = power[band_mask]

    if len(band_power) == 0 or np.max(band_power) <= 1e-12:
        return 0.0, 0.0, -20.0, band_freqs, band_power

    peak_idx = int(np.argmax(band_power))
    peak_hz = float(band_freqs[peak_idx])
    bpm = peak_hz * 60.0

    sig_mask = (np.abs(band_freqs - peak_hz) <= 0.15) | (
        np.abs(band_freqs - 2.0 * peak_hz) <= 0.15
    )
    signal_power = float(np.sum(band_power[sig_mask]))
    noise_power = float(np.sum(band_power[~sig_mask])) + 1e-12
    snr_db = float(10.0 * np.log10((signal_power + 1e-12) / noise_power))

    return bpm, peak_hz, snr_db, band_freqs, band_power


def analyze_rppg(timestamps, rgb_values, target_fs=30.0):
    t_uniform, rgb_uniform, fs = resample_rgb_signal(
        timestamps, rgb_values, target_fs=target_fs
    )

    raw_methods = {
        "Green": extract_green_signal(rgb_uniform),
        "CHROM": extract_chrom_signal(rgb_uniform, fs),
        "POS": extract_pos_signal(rgb_uniform, fs),
    }

    results = {}
    for name, raw_sig in raw_methods.items():
        filt_sig = bandpass_filter(raw_sig, fs)
        trim = int(0.5 * fs) if len(filt_sig) > int(8 * fs) else 0
        eval_sig = filt_sig[trim : len(filt_sig) - trim] if trim > 0 else filt_sig

        bpm, peak_hz, snr_db, freqs, power = estimate_bpm_fft(eval_sig, fs)
        results[name] = MethodResult(
            name=name,
            bpm=bpm,
            peak_hz=peak_hz,
            snr_db=snr_db,
            filtered_signal=filt_sig,
            freqs_hz=freqs,
            power_spectrum=power,
        )

    return t_uniform, rgb_uniform, fs, results


def save_measurement_plots(
    output_path,
    t_uniform,
    rgb_uniform,
    results,
    title_prefix="rPPG Nabiz Analizi",
    reference_bpm=None,
):
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), dpi=220)
    plt.subplots_adjust(hspace=0.42)

    ax1 = axes[0]
    for idx, (label, color) in enumerate(
        [("Kirmizi (R)", "#d62728"), ("Yesil (G)", "#2ca02c"), ("Mavi (B)", "#1f77b4")]
    ):
        ch = rgb_uniform[:, idx]
        ch_norm = ch - np.mean(ch)
        ax1.plot(t_uniform, ch_norm, label=label, color=color, linewidth=1.2, alpha=0.85)
    ax1.set_title(f"{title_prefix} - 1. Ham ROI Renk Kanallari (Ortalamadan Sapma)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Zaman (saniye)")
    ax1.set_ylabel("Piksel Yogunluk Degisimi")
    ax1.legend(loc="upper right", ncol=3, fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2 = axes[1]
    styles = {
        "Green": ("#2ca02c", "--", 1.1),
        "CHROM": ("#ff7f0e", "-.", 1.2),
        "POS": ("#1f77b4", "-", 1.6),
    }
    for name in ["Green", "CHROM", "POS"]:
        res = results[name]
        sig = res.filtered_signal
        std = np.std(sig)
        sig_z = (sig - np.mean(sig)) / (std if std > 1e-8 else 1.0)
        color, ls, lw = styles[name]
        ax2.plot(
            t_uniform,
            sig_z,
            label=f"{name} ({res.bpm:.1f} BPM, SNR={res.snr_db:.1f} dB)",
            color=color,
            linestyle=ls,
            linewidth=lw,
            alpha=0.9,
        )
    ax2.set_title("2. Bandpass Filtrelenmis PPG Sinyalleri (0.75 - 3.0 Hz / 45 - 180 BPM)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Zaman (saniye)")
    ax2.set_ylabel("Normalize Genlik (z-skor)")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.35)

    ax3 = axes[2]
    for name in ["Green", "CHROM", "POS"]:
        res = results[name]
        bpm_axis = res.freqs_hz * 60.0
        p_norm = res.power_spectrum / (np.max(res.power_spectrum) + 1e-12)
        color, ls, lw = styles[name]
        ax3.plot(
            bpm_axis,
            p_norm,
            label=f"{name}: {res.bpm:.1f} BPM",
            color=color,
            linestyle=ls,
            linewidth=lw,
        )
        ax3.scatter([res.bpm], [1.0], color=color, s=35, zorder=5)

    if reference_bpm is not None and reference_bpm > 0:
        ax3.axvline(
            reference_bpm,
            color="#d62728",
            linestyle=":",
            linewidth=2.0,
            label=f"Gercek Nabiz (Referans): {reference_bpm:.1f} BPM",
        )

    ax3.set_title("3. FFT Guc Spektrumu ve Baskin Nabiz Frekansi", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Nabiz (BPM - Atim/Dakika)")
    ax3.set_ylabel("Normalize Spektral Guc")
    ax3.set_xlim(45, 180)
    ax3.legend(loc="upper right", fontsize=8.5)
    ax3.grid(True, linestyle="--", alpha=0.35)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
