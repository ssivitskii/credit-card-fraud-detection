"""Downloading, loading and splitting the credit card transactions dataset."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

# Original Kaggle file (ULB Machine Learning Group), mirrored by TensorFlow for its
# "Classification on imbalanced data" tutorial.
DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DATA_MD5 = "e90efcb83d69faf99fcab8b0255024de"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "creditcard.csv"

FEATURES = tuple(f"V{i}" for i in range(1, 29)) + ("Amount",)
TARGET = "Class"
TIME = "Time"


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(path: Path = DATA_PATH, url: str = DATA_URL, md5: str = DATA_MD5) -> Path:
    """Download the dataset unless a file with the expected checksum is already there."""
    if path.exists() and md5sum(path) == md5:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        actual = md5sum(tmp)
        if actual != md5:
            raise ValueError(f"Checksum mismatch for {url}: expected {md5}, got {actual}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the dataset, ordered by transaction time."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Run `python -m fraud_detection download` first.")
    df = pd.read_csv(path)
    df[TARGET] = df[TARGET].astype(int)
    return df.sort_values(TIME, kind="stable").reset_index(drop=True)


def time_split(
    df: pd.DataFrame, fractions: tuple[float, float] = (0.6, 0.2)
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split time-ordered rows into train, validation and test (the rest), oldest first."""
    n = len(df)
    train_end = int(n * fractions[0])
    val_end = train_end + int(n * fractions[1])
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]
