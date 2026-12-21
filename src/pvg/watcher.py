"""Folder monitoring: detects new or changed product folders and renders them.

Polling (rather than OS file events) is deliberate: it behaves identically on
macOS, Linux, Windows, network shares and synced folders (Dropbox, iCloud,
Google Drive), and a folder is only rendered once its contents have stopped
changing for `watch.settle_seconds` — so half-copied photos are never used.
"""
from __future__ import annotations

import os
import signal
import time
from pathlib import Path

from .analysis import list_photos
from .config import Config
from .logs import LOG
from .pipeline import fingerprint, process_product, read_report


def product_folders(cfg: Config) -> list[Path]:
    root = cfg.input_dir
    root.mkdir(parents=True, exist_ok=True)
    return sorted(p for p in root.iterdir()
                  if p.is_dir() and not p.name.startswith((".", "_")))


def needs_render(folder: Path, cfg: Config, fp: str) -> bool:
    rep = read_report(cfg.output_dir / folder.name)
    if rep is None:
        return True
    if rep.get("fingerprint") != fp:
        return bool(cfg.get("watch.rerender_on_change", True)) or rep.get("status") != "success"
    if rep.get("status") == "running":  # interrupted previous run
        return True
    if rep.get("status") == "success" and not (cfg.output_dir / folder.name / f"{folder.name}.mp4").exists():
        return True
    return False  # same photos: done, or already explained why it can't be done


class _Lock:
    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        if self.path.exists():
            try:
                pid = int(self.path.read_text().strip())
                if os.name == "nt":  # os.kill(pid, 0) is not a liveness probe on Windows
                    raise ValueError
                os.kill(pid, 0)
                raise SystemExit(f"Another watcher is already running (pid {pid}). Stop it first.")
            except (ValueError, ProcessLookupError, PermissionError):
                pass  # stale lock
        self.path.write_text(str(os.getpid()))
        return self

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


def watch(cfg: Config, once: bool = False) -> None:
    poll = float(cfg.get("watch.poll_seconds", 5))
    settle = float(cfg.get("watch.settle_seconds", 10))
    formats = cfg.get("analysis.formats")
    seen: dict[str, tuple[str, float]] = {}   # folder -> (fingerprint, first seen with it)
    stop = {"flag": False}

    def _stop(*_):
        stop["flag"] = True
        LOG.info("Stopping after the current step…")
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    with _Lock(cfg.logs_dir / "watch.lock"):
        LOG.info("Watching %s for product folders (Ctrl+C to stop)", cfg.input_dir)
        LOG.info("Finished videos appear in %s", cfg.output_dir)
        while not stop["flag"]:
            for folder in product_folders(cfg):
                if stop["flag"]:
                    break
                try:
                    if not list_photos(folder, formats):
                        continue
                    fp = fingerprint(folder, cfg)
                except OSError:
                    continue  # folder vanished mid-scan
                if not needs_render(folder, cfg, fp):
                    seen.pop(folder.name, None)
                    continue
                prev = seen.get(folder.name)
                now = time.time()
                if prev is None or prev[0] != fp:
                    seen[folder.name] = (fp, now)
                    if not once:
                        LOG.info("%s: new photos detected; waiting %.0fs for copying to finish",
                                 folder.name, settle)
                        continue
                elif now - prev[1] < settle and not once:
                    continue
                res = process_product(folder, cfg, force=True)
                seen.pop(folder.name, None)
                LOG.info("%s: %s", folder.name, res.get("status"))
            if once:
                break
            for _ in range(int(poll * 10)):
                if stop["flag"]:
                    break
                time.sleep(0.1)
