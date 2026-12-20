# Deney sonuclari uzerinden hata metrikleri ve rapor grafikleri

import csv
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUMMARY_CSV = os.path.join(BASE_DIR, "sonuclar", "deney_sonuclari.csv")
REPORT_DIR = os.path.join(BASE_DIR, "sonuclar", "rapor_grafikleri")


def load_experiments():
    if not os.path.exists(SUMMARY_CSV):
        raise FileNotFoundError(f"Dosya bulunamadi: {SUMMARY_CSV}")

    rows = []
    with open(SUMMARY_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("gercek_bpm", "").strip():
                rows.append(row)
    return rows


def compute_metrics(y_true, y_pred):
    err = y_pred - y_true
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(abs_err / np.maximum(1.0, y_true)) * 100.0)

    if len(y_true) >= 2 and np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8:
        corr = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        corr = float("nan")

    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "r": corr}


def main():
    rows = load_experiments()
    if not rows:
        print("deney_sonuclari.csv icinde referans nabiz verisi yok.")
        return

    os.makedirs(REPORT_DIR, exist_ok=True)

    labels = [r["etiket"] for r in rows]
    y_true = np.array([float(r["gercek_bpm"]) for r in rows], dtype=np.float64)
    preds = {
        "Green": np.array([float(r["green_bpm"]) for r in rows], dtype=np.float64),
        "CHROM": np.array([float(r["chrom_bpm"]) for r in rows], dtype=np.float64),
        "POS": np.array([float(r["pos_bpm"]) for r in rows], dtype=np.float64),
    }

    methods = ["Green", "CHROM", "POS"]
    metrics = {m: compute_metrics(y_true, preds[m]) for m in methods}

    print(f"\nToplu Sonuclar ({len(rows)} denek):")
    for m in methods:
        d = metrics[m]
        r_str = f"{d['r']:.3f}" if not np.isnan(d["r"]) else "N/A"
        print(f"  {m:<6} -> MAE: {d['MAE']:.2f} BPM | RMSE: {d['RMSE']:.2f} BPM | Bagil Hata: %{d['MAPE']:.2f} | r: {r_str}")

    #MAE ve RMSE karsilastirma grafigi
    fig, ax = plt.subplots(figsize=(8, 5), dpi=240)
    x = np.arange(len(methods))
    width = 0.34
    maes = [metrics[m]["MAE"] for m in methods]
    rmses = [metrics[m]["RMSE"] for m in methods]

    bars1 = ax.bar(x - width / 2, maes, width, label="MAE (Ortalama Mutlak Hata)", color="#1f77b4")
    bars2 = ax.bar(x + width / 2, rmses, width, label="RMSE (Karekoku Ortalama Hata)", color="#ff7f0e")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_ylabel("Hata (BPM)")
    ax.set_title("rPPG Yontemlerinin Hata Karsilastirmasi (Dusuk = Daha Iyi)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    p1 = os.path.join(REPORT_DIR, "yontem_karsilastirma_mae_rmse.png")
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)

    #Deneklere gore gercek ve tahmin edilen nabiz
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=240)
    idx = np.arange(len(labels))
    ax.plot(idx, y_true, marker="o", linewidth=2.4, color="#111111", label="Gercek Nabiz (Referans)")
    ax.plot(idx, preds["Green"], marker="^", linestyle="--", color="#2ca02c", label="Green Tahmini")
    ax.plot(idx, preds["CHROM"], marker="s", linestyle="-.", color="#ff7f0e", label="CHROM Tahmini")
    ax.plot(idx, preds["POS"], marker="D", linewidth=2.0, color="#1f77b4", label="POS Tahmini")

    ax.set_title("Deneylere Gore Gercek ve Tahmin Edilen Nabiz Degerleri", fontweight="bold")
    ax.set_ylabel("Nabiz (BPM)")
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.35)
    p2 = os.path.join(REPORT_DIR, "gercek_vs_tahmin_bpm.png")
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)

    #Bland-Altman uyum grafigi
    best_m = min(methods, key=lambda m: metrics[m]["MAE"])
    y_best = preds[best_m]
    means = 0.5 * (y_true + y_best)
    diffs = y_best - y_true
    bias = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0

    fig, ax = plt.subplots(figsize=(8, 5), dpi=240)
    ax.scatter(means, diffs, color="#1f77b4", s=65, alpha=0.85, edgecolors="white")
    ax.axhline(bias, color="#d62728", linestyle="-", linewidth=1.8, label=f"Ortalama Fark (Bias): {bias:+.2f} BPM")
    ax.axhline(bias + 1.96 * sd, color="#555555", linestyle="--", label=f"+1.96 SD: {bias + 1.96 * sd:+.2f} BPM")
    ax.axhline(bias - 1.96 * sd, color="#555555", linestyle="--", label=f"-1.96 SD: {bias - 1.96 * sd:+.2f} BPM")
    ax.axhline(0, color="#aaaaaa", linestyle=":", linewidth=1.0)

    ax.set_title(f"Bland-Altman Uyum Grafigi ({best_m} Yontemi)", fontweight="bold")
    ax.set_xlabel("Ortalama Nabiz: (Gercek + Tahmin) / 2  [BPM]")
    ax.set_ylabel("Fark: Tahmin - Gercek  [BPM]")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.35)
    p3 = os.path.join(REPORT_DIR, f"bland_altman_{best_m.lower()}.png")
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)

    print(f"\nGrafikler kaydedildi: {REPORT_DIR}")


if __name__ == "__main__":
    main()
