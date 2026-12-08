"""Download Kaggle `ritvik1909/document-classification-dataset` via kagglehub."""

from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub

KAGGLE_SLUG = "ritvik1909/document-classification-dataset"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "docs"


def fetch_docs(force: bool = False) -> Path:
    if RAW_DIR.exists() and any(RAW_DIR.iterdir()) and not force:
        print(f"Dataset already present at {RAW_DIR}")
        return RAW_DIR

    cached_path = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for item in cached_path.iterdir():
        dest = RAW_DIR / item.name
        if item.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)
    print(f"Dataset ready at {RAW_DIR}")
    return RAW_DIR


if __name__ == "__main__":
    fetch_docs()
