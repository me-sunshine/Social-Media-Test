"""One product folder in, one finished, QC-checked video out."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from . import __version__, branding, look
from .analysis import InsufficientPhotos, analyse_folder, list_photos
from .audio import music
from .config import Config
from .logs import LOG, product_log
from .planner import plan
from .qc import run_qc
from .renderer import render_video


def fingerprint(folder: Path, cfg: Config) -> str:
    h = hashlib.sha1()
    for p in list_photos(folder, cfg.get("analysis.formats")):
        st = p.stat()
        h.update(f"{p.name}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def read_report(out_dir: Path) -> dict | None:
    f = out_dir / "report.json"
    try:
        return json.loads(f.read_text())
    except Exception:
        return None


def _write_report(out_dir: Path, report: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "report.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, default=str))
    tmp.replace(out_dir / "report.json")


def _write_failure(out_dir: Path, title: str, reasons: list[str], advice: list[str]) -> None:
    lines = [f"# {title}", "", "No video was published for this product.", "", "## Why", ""]
    lines += [f"- {r}" for r in reasons]
    if advice:
        lines += ["", "## How to fix it", ""] + [f"- {a}" for a in dict.fromkeys(advice)]
    lines += ["", "After adding or replacing photos the video is generated again automatically "
              "(or run `pvg render <product> --force`).", ""]
    (out_dir / "FAILED.md").write_text("\n".join(lines))


def _storyboard_sheet(snaps: dict, board, path: Path) -> None:
    keys = [f"shot{s.index}" for s in board.shots if f"shot{s.index}" in snaps]
    if not keys:
        return
    tw, th = 270, 480
    cols = min(len(keys), 5)
    rows = (len(keys) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * 12, rows * th + (rows + 1) * 12),
                      (236, 234, 230) if getattr(board, "backdrop", "dark") == "light" else (24, 24, 26))
    for n, k in enumerate(keys):
        im = snaps[k].resize((tw, th), Image.LANCZOS)
        sheet.paste(im, (12 + (n % cols) * (tw + 12), 12 + (n // cols) * (th + 12)))
    sheet.save(path, quality=90)


def process_product(folder: Path, cfg: Config, force: bool = False) -> dict:
    name = folder.name
    out_dir = cfg.output_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(folder, cfg)
    prev = read_report(out_dir)
    final = out_dir / f"{name}.mp4"
    if not force and prev and prev.get("fingerprint") == fp and prev.get("status") == "success" and final.exists():
        LOG.info("%s: up to date, skipping (use --force to re-render)", name)
        return prev

    work = out_dir / ".work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    t0 = time.time()
    report: dict = {"product": name, "fingerprint": fp, "status": "running", "version": __version__,
                    "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "template": cfg.get("template"), "input": str(folder)}
    _write_report(out_dir, report)

    with product_log(out_dir / "render.log"):
        LOG.info("=== %s: generating video ===", name)
        try:
            seed = music.seed_for(name)
            # 1. analysis
            LOG.info("Analysing photos…")
            try:
                infos, prepared = analyse_folder(folder, cfg)
            except InsufficientPhotos as e:
                LOG.warning("%s: photos insufficient for a quality video:", name)
                for r in e.reasons:
                    LOG.warning("  - %s", r)
                _write_failure(out_dir, f"{name}: photos are not sufficient for a quality video",
                               e.reasons, e.advice)
                report.update(status="insufficient_photos", reasons=e.reasons, advice=e.advice)
                return report
            report["photos"] = [i.summary() for i in infos]

            # 2. branding + timing
            total = float(cfg.get("video.duration"))
            intro, outro = branding.clip(cfg, "intro"), branding.clip(cfg, "outro")
            intro_d = music.probe_duration(intro) if intro else 0.0
            outro_d = music.probe_duration(outro) if outro else 0.0
            film_d = total - intro_d - outro_d
            min_film = cfg.tpl.get("structure.opening.duration") + cfg.tpl.get("structure.closing.duration") + 4
            if film_d < min_film:
                raise RuntimeError(f"branding intro/outro clips ({intro_d + outro_d:.1f}s) leave too "
                                   f"little time for the product film")

            # 3. storyboard
            board = plan(prepared, cfg, seed, film_d)
            report["storyboard"] = board.to_dict()

            # 4. picture
            LOG.info("Rendering picture…")
            snaps = {f"shot{s.index}": (s.cut_in + s.cut_out) / 2 for s in board.shots}
            hero = board.shots[-1]
            snaps["poster"] = max(hero.cut_in + 0.5, film_d - hero.effects.get("fade_out", 1.5) - 0.4)
            hero_info = next(p.info for p in prepared if p.info.name == board.hero)
            studio_mode = look.choose_backdrop_mode(cfg.tpl.get("look"), hero_info.product_lum)
            stats = render_video(cfg, board, prepared, seed, work / "video.mp4",
                                 end_card=branding.end_card(cfg, studio_mode), snapshot_times=snaps)
            report["storyboard"]["backdrop"] = board.backdrop
            shots_snap = stats.pop("snapshots", {})
            report["render"] = {k: v for k, v in stats.items() if k not in ("flat_frames", "dark_frames")}

            # 5. music
            choice = music.choose_music(cfg, seed, total)
            LOG.info("Music: %s%s", choice.source, f" — {choice.title}" if choice.title else "")
            cuts = [intro_d + s.cut_in for s in board.shots] + [intro_d + film_d]
            open_end = intro_d + board.shots[0].cut_out
            close_start = intro_d + board.shots[-1].cut_in
            audio = music.prepare_audio(cfg, choice, total, cuts, open_end, close_start, seed, work)
            report["music"] = choice.credit()
            report["music"]["notes"] = choice.notes

            # 6. mux
            muxed = work / f"{name}.mp4"
            music.mux(cfg, work / "video.mp4", audio, muxed, total, intro, outro)

            # 7. quality control
            LOG.info("Quality control…")
            qc = run_qc(muxed, cfg, expect_audio=audio is not None, render_stats=stats,
                        film_start=intro_d)
            report["qc"] = qc.checks
            for c in qc.checks:
                LOG.info("  [%s] %-16s %s", "PASS" if c["ok"] else ("WARN" if c["warning"] else "FAIL"),
                         c["check"], c["detail"])
            if not qc.passed:
                rej = out_dir / "_rejected"
                rej.mkdir(exist_ok=True)
                shutil.move(str(muxed), rej / f"{name}.mp4")
                _write_failure(out_dir, f"{name}: video failed quality control", qc.failures(),
                               ["See render.log for details. The rejected file is in _rejected/ for inspection."])
                report.update(status="qc_failed", reasons=qc.failures())
                LOG.error("%s: QC failed: %s", name, "; ".join(qc.failures()))
                return report

            # 8. publish
            tmp_final = out_dir / f".{name}.mp4.part"
            shutil.move(str(muxed), tmp_final)
            tmp_final.replace(final)
            if "poster" in shots_snap:
                shots_snap["poster"].save(out_dir / "poster.jpg", quality=92)
            if cfg.get("render.write_storyboard", True):
                _storyboard_sheet(shots_snap, board, out_dir / "storyboard.jpg")
            (out_dir / "FAILED.md").unlink(missing_ok=True)
            shutil.rmtree(out_dir / "_rejected", ignore_errors=True)
            report.update(status="success", video=str(final),
                          size_mb=round(final.stat().st_size / 1e6, 2))
            LOG.info("%s: done in %.0fs -> %s", name, time.time() - t0, final)
            return report
        except Exception as e:
            LOG.error("%s: generation failed: %s", name, e)
            LOG.debug(traceback.format_exc())
            _write_failure(out_dir, f"{name}: video generation failed", [str(e)],
                           ["Check render.log in this folder and logs/studio.log.",
                            "Run `pvg doctor` to verify FFmpeg and dependencies."])
            report.update(status="error", reasons=[str(e)])
            return report
        finally:
            report["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            report["elapsed_s"] = round(time.time() - t0, 1)
            _write_report(out_dir, report)
            if not cfg.get("render.keep_work_files"):
                shutil.rmtree(work, ignore_errors=True)
