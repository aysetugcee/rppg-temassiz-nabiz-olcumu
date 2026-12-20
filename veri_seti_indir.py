# UBFC-rPPG veri seti indirici

import argparse
import json
import os
import time
import urllib.request

REPO_ID = "thachha901/UBFC"
SUB_PREFIX = "UBFC"
API_ROOT = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/main/{SUB_PREFIX}"
RESOLVE_ROOT = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/{SUB_PREFIX}"
DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "veri_seti", "UBFC-rPPG"
)


def list_subjects():
    req = urllib.request.Request(API_ROOT, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    subs = [
        os.path.basename(d["path"])
        for d in items
        if d.get("type") == "directory" and os.path.basename(d["path"]).startswith("subject")
    ]
    subs.sort(key=lambda s: int("".join(c for c in s if c.isdigit()) or "0"))
    return subs


def download_file(url, dest_path):
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + ".part"

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", "0"))

        if os.path.exists(dest_path) and total > 0 and os.path.getsize(dest_path) == total:
            print(f"  Mevcut: {os.path.basename(dest_path)} ({total / 1e6:.1f} MB)")
            return

        downloaded = 0
        t0 = time.perf_counter()
        last_print = 0.0
        chunk_size = 1024 * 1024

        with open(tmp_path, "wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                now = time.perf_counter()
                if now - last_print >= 1.5 or (total > 0 and downloaded >= total):
                    elapsed = max(0.01, now - t0)
                    speed = (downloaded / 1e6) / elapsed
                    if total > 0:
                        pct = (downloaded / total) * 100.0
                        print(
                            f"  {os.path.basename(dest_path)}: {downloaded/1e6:6.1f} / {total/1e6:6.1f} MB "
                            f"({pct:5.1f}%) - {speed:5.1f} MB/s",
                            flush=True,
                        )
                    else:
                        print(f"  {os.path.basename(dest_path)}: {downloaded/1e6:6.1f} MB", flush=True)
                    last_print = now

    os.replace(tmp_path, dest_path)


def main():
    parser = argparse.ArgumentParser(description="UBFC-rPPG veri seti indirici")
    parser.add_argument(
        "--adet",
        type=int,
        default=10,
        help="Indirilecek denek (subject) sayisi (varsayilan: 10)",
    )
    parser.add_argument(
        "--sadece-gt",
        action="store_true",
        help="Sadece ground_truth.txt dosyalarini indirir (hizli kontrol icin)",
    )
    args = parser.parse_args()

    subjects = list_subjects()
    selected = subjects[: args.adet]
    print(f"UBFC-rPPG deposunda toplam {len(subjects)} denek bulundu.")
    print(f"Secilen {len(selected)} denek indirilecek: {', '.join(selected)}")
    print(f"Hedef klasor: {DATA_DIR}\n", flush=True)

    for idx, sub in enumerate(selected, start=1):
        print(f"[{idx}/{len(selected)}] {sub} indiriliyor...", flush=True)
        sub_dir = os.path.join(DATA_DIR, sub)
        gt_url = f"{RESOLVE_ROOT}/{sub}/ground_truth.txt"
        download_file(gt_url, os.path.join(sub_dir, "ground_truth.txt"))
        if not args.sadece_gt:
            vid_url = f"{RESOLVE_ROOT}/{sub}/vid.avi"
            download_file(vid_url, os.path.join(sub_dir, "vid.avi"))

    print("\nIndirme tamamlandi.")


if __name__ == "__main__":
    main()
