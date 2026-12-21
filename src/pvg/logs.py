"""Logging: one rotating studio log plus a per-product render log."""
from __future__ import annotations

import logging
import logging.handlers
import sys
from contextlib import contextmanager
from pathlib import Path

LOG = logging.getLogger("pvg")
_FMT = logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")


def setup_logging(logs_dir: Path, verbose: bool = False) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.DEBUG)
    LOG.handlers.clear()
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(_FMT)
    LOG.addHandler(console)
    fh = logging.handlers.RotatingFileHandler(
        logs_dir / "studio.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(_FMT)
    LOG.addHandler(fh)
    LOG.propagate = False


@contextmanager
def product_log(path: Path):
    """Temporarily mirror all log output into a product-specific log file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(path, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(_FMT)
    LOG.addHandler(fh)
    try:
        yield
    finally:
        LOG.removeHandler(fh)
        fh.close()
