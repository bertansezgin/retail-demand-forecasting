"""Download the M5 files.

The M5 competition data (Makridakis, Spiliotis & Assimakopoulos, 2022; Kaggle
"M5 Forecasting - Accuracy") is not stored in this repo. This fetches the
public mirror that Nixtla's `datasetsforecast` package also uses and unpacks
only the three files the pipeline reads.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

M5_URL = "https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip"
M5_ZIP_BYTES = 50_219_189
M5_ZIP_SHA256 = "cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774"  # seen 2026-12-16
NEEDED = ("sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def have_raw(raw_dir: Path) -> bool:
    return all((raw_dir / f).exists() for f in NEEDED)


def download_m5(raw_dir: Path, url: str = M5_URL) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    if have_raw(raw_dir):
        return raw_dir
    zip_path = raw_dir / "m5.zip"
    if not zip_path.exists():
        print(f"downloading {url} (~{M5_ZIP_BYTES / 1e6:.0f} MB) ...")
        tmp = zip_path.with_suffix(".part")
        with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.rename(zip_path)
    digest = sha256(zip_path)
    if digest != M5_ZIP_SHA256:
        raise ValueError(f"m5.zip sha256 {digest} differs from the one this code was run with")
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            name = Path(member.filename).name
            if name in NEEDED and not member.is_dir():
                with zf.open(member) as src, open(raw_dir / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    missing = [f for f in NEEDED if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"m5.zip did not contain {missing}")
    return raw_dir
