"""Command line interface.

    pvg watch                 start the folder-monitoring studio (main workflow)
    pvg render product-001    render one product folder now
    pvg render --all          render every folder in input/ that needs it
    pvg analyze product-001   show analysis + storyboard without rendering
    pvg qc path/to/video.mp4  run quality control on any video
    pvg doctor                check the installation
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__
from .config import ConfigError, load_config
from .logs import LOG, setup_logging


def _resolve_folder(cfg, name: str) -> Path:
    p = Path(name)
    if p.is_dir():
        return p.resolve()
    q = cfg.input_dir / name
    if q.is_dir():
        return q
    raise SystemExit(f"Product folder not found: {name} (looked in {cfg.input_dir})")


def cmd_watch(cfg, args) -> int:
    from .watcher import watch
    watch(cfg, once=args.once)
    return 0


def cmd_render(cfg, args) -> int:
    from .pipeline import fingerprint, process_product
    from .watcher import needs_render, product_folders
    if args.all:
        folders = product_folders(cfg)
        if not args.force:
            folders = [f for f in folders if needs_render(f, cfg, fingerprint(f, cfg))]
    else:
        if not args.products:
            raise SystemExit("Name one or more product folders, or use --all")
        folders = [_resolve_folder(cfg, n) for n in args.products]
    if not folders:
        LOG.info("Nothing to render: all product folders are up to date.")
        return 0
    worst = 0
    for f in folders:
        res = process_product(f, cfg, force=args.force or not args.all)
        status = res.get("status")
        LOG.info("%-24s %s", f.name, status)
        if status != "success":
            worst = 1
    return worst


def cmd_analyze(cfg, args) -> int:
    from .analysis import InsufficientPhotos, analyse_folder
    from .audio.music import seed_for
    from .planner import plan
    folder = _resolve_folder(cfg, args.product)
    try:
        infos, prepared = analyse_folder(folder, cfg)
    except InsufficientPhotos as e:
        print("\nNOT ENOUGH TO MAKE A QUALITY VIDEO:")
        for r in e.reasons:
            print("  -", r)
        for a in e.advice:
            print("  >", a)
        return 1
    board = plan(prepared, cfg, seed_for(folder.name))
    if args.json:
        print(json.dumps({"photos": [i.summary() for i in infos], "storyboard": board.to_dict()},
                         indent=2, default=str))
    return 0


def cmd_qc(cfg, args) -> int:
    from .qc import run_qc
    rep = run_qc(Path(args.video), cfg, expect_audio=not args.no_audio)
    for c in rep.checks:
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['check']:<16} {c['detail']}")
    print("RESULT:", "PASSED" if rep.passed else "FAILED")
    return 0 if rep.passed else 1


def cmd_doctor(cfg, args) -> int:
    ok = True

    def line(good, what, detail=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'OK' if good else '!!'}] {what}{(' — ' + detail) if detail else ''}")

    print(f"Product Video Generator {__version__}")
    print(f"  project root: {cfg.root}")
    line(sys.version_info >= (3, 10), "Python >= 3.10", sys.version.split()[0])
    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        line(path, tool, path or "not found on PATH — install FFmpeg")
    if shutil.which("ffmpeg"):
        enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        line("libx264" in enc, "FFmpeg has libx264 (H.264 encoder)")
    for mod in ("numpy", "PIL", "yaml"):
        try:
            __import__(mod)
            line(True, f"python package {mod}")
        except ImportError:
            line(False, f"python package {mod}", "pip install -r requirements.txt")
    from .segmentation import rembg_available
    seg = cfg.get("analysis.segmentation")
    if rembg_available():
        line(True, "rembg (product isolation)")
        if args.download_models:
            from PIL import Image
            from .segmentation import _rembg_mask
            _rembg_mask(Image.new("RGB", (64, 64), "white"), cfg.get("analysis.rembg_model"))
            line(True, f"segmentation model '{cfg.get('analysis.rembg_model')}' ready")
    else:
        print(f"  [--] rembg not installed: using classic background keying (segmentation={seg})")
    for d in ("paths.input", "paths.output", "paths.logs"):
        p = cfg.path(d)
        p.mkdir(parents=True, exist_ok=True)
        line(p.is_dir(), f"folder {p.relative_to(cfg.root) if p.is_relative_to(cfg.root) else p}")
    from .audio.music import load_library
    tracks, warns = load_library(cfg)
    print(f"  [..] music library: {len(tracks)} licensed track(s); mode={cfg.get('music.mode')}")
    for w in warns:
        print(f"       note: {w}")
    print(f"  [..] branding: {'enabled' if cfg.get('branding.enabled') else 'disabled'}; template: {cfg.get('template')}")
    print("All good." if ok else "Some checks failed — see above.")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pvg", description="Automated premium product-video studio")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("-v", "--verbose", action="store_true", help="show debug output")
    ap.add_argument("--config", type=Path, help="alternative settings.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    w = sub.add_parser("watch", help="monitor input/ and render new products automatically")
    w.add_argument("--once", action="store_true", help="process pending folders once, then exit")
    w.set_defaults(fn=cmd_watch)

    r = sub.add_parser("render", help="render product folder(s) now")
    r.add_argument("products", nargs="*", help="folder names in input/ (or paths)")
    r.add_argument("--all", action="store_true", help="every folder that needs rendering")
    r.add_argument("--force", action="store_true", help="re-render even if up to date")
    r.set_defaults(fn=cmd_render)

    a = sub.add_parser("analyze", help="show photo analysis and storyboard (no rendering)")
    a.add_argument("product")
    a.add_argument("--json", action="store_true")
    a.set_defaults(fn=cmd_analyze)

    q = sub.add_parser("qc", help="run quality control on a video file")
    q.add_argument("video")
    q.add_argument("--no-audio", action="store_true", help="do not require an audio track")
    q.set_defaults(fn=cmd_qc)

    d = sub.add_parser("doctor", help="check installation and dependencies")
    d.add_argument("--download-models", action="store_true", help="pre-download the segmentation model")
    d.set_defaults(fn=cmd_doctor)

    args = ap.parse_args(argv)
    try:
        cfg = load_config(settings_file=args.config.resolve() if args.config else None)
    except ConfigError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        return 2
    setup_logging(cfg.logs_dir, args.verbose)
    return args.fn(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
