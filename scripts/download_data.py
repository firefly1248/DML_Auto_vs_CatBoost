"""Download all raw datasets used in the DML-Auto vs CatBoost benchmark.

Run once before starting experiments:

    uv run python scripts/download_data.py

Each loader caches data in data/<dataset>/ — re-running is safe (skips
already-downloaded files).  Synthetic datasets (Nie & Wager, EconML, DoWhy,
Packt) require no download — they are generated on the fly.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from loguru import logger


def download_ihdp() -> None:
    logger.info("IHDP — downloading from fredjo.com …")
    from src.datasets.ihdp import _ensure_npz
    _ensure_npz(n_reps=1000)  # downloads 1-1000 train+test NPZ (covers A and B)
    logger.success("IHDP done.")


def download_jobs() -> None:
    logger.info("Jobs — downloading from fredjo.com …")
    from src.datasets.jobs import DATA_DIR, URLS, _download
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _download(URLS["train"], DATA_DIR / "jobs_train.npz")
    _download(URLS["test"],  DATA_DIR / "jobs_test.npz")
    logger.success("Jobs done.")


def download_twins() -> None:
    logger.info("Twins — downloading from GitHub (CEVAE) …")
    from src.datasets.twins import _load_raw
    _load_raw()
    logger.success("Twins done.")


TASKS = [
    ("ihdp",  download_ihdp),
    ("jobs",  download_jobs),
    ("twins", download_twins),
]


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", default="all",
        help="Which dataset to download: ihdp | jobs | twins | all (default: all)",
    )
    args = parser.parse_args()

    tasks = TASKS if args.dataset == "all" else [(n, fn) for n, fn in TASKS if n == args.dataset]
    if not tasks:
        logger.error(f"Unknown dataset: {args.dataset!r}. Choose from: {[n for n,_ in TASKS]} or 'all'")
        sys.exit(1)

    for name, fn in tasks:
        try:
            fn()
        except Exception as e:
            logger.error(f"{name} failed: {e}")

    logger.info("Synthetic datasets (Nie & Wager, EconML, DoWhy, Packt) need no download.")


if __name__ == "__main__":
    main()
