"""Download the Tsuboyama 2023 processed ddG table from Zenodo.

Fetches Processed_K50_dG_datasets.zip (~1 GB) from https://zenodo.org/records/7844779
and extracts only the table we need into data/raw/.

    python scripts/download_data.py
"""
import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/records/7844779/files/Processed_K50_dG_datasets.zip?download=1"
TARGET = "Tsuboyama2023_Dataset2_Dataset3_20230416.csv"


def download(url: str, dest: Path) -> None:
    print(f"Downloading {url}\n  -> {dest}")
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    print()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--keep-zip", action="store_true")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / TARGET
    if csv_path.exists():
        print(f"{csv_path} already exists, nothing to do.")
        return

    zip_path = args.out / "Processed_K50_dG_datasets.zip"
    if not zip_path.exists():
        download(URL, zip_path)

    with zipfile.ZipFile(zip_path) as z:
        member = next((m for m in z.namelist() if m.endswith(TARGET)), None)
        if member is None:
            raise SystemExit(f"{TARGET} not found in zip. Contents:\n" + "\n".join(z.namelist()))
        with z.open(member) as src, open(csv_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"Extracted {csv_path}")

    if not args.keep_zip:
        zip_path.unlink()


if __name__ == "__main__":
    main()
