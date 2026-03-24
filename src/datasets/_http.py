"""Shared HTTP download utility for dataset loaders."""
from __future__ import annotations

from pathlib import Path

import requests
from loguru import logger


def download_file(url: str, dest: Path, timeout: int = 60) -> bool:
    """Download *url* to *dest*, skipping if the file already exists.

    Returns True on success (including skip), False on any error.
    Creates parent directories automatically.
    """
    if dest.exists():
        return True
    logger.info(f"Downloading {url} -> {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        dest.write_bytes(r.content)
        return True
    except Exception as exc:
        logger.warning(f"Failed to download {url}: {exc}")
        return False
