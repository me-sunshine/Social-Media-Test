"""Automated quality control, run on every video before it is published."""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config


@dataclass
class QCReport:
    passed: bool = True
    checks: list = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str, warn_only: bool = False):
        self.checks.append({"check": name, "ok": ok, "detail": detail, "warning": warn_only and not ok})
        if not ok and not warn_only:
            self.passed = False

    def failures(self) -> list[str]:
        return [f"{c['check']}: {c['detail']}" for c in self.checks if not c["ok"] and not c["warning"]]


def _run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def probe(path: Path) -> dict:
    r = _run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)])
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "ffprobe failed")
    return json.loads(r.stdout)


def run_qc(path: Path, cfg: Config, expect_audio: bool, render_stats: dict | None = None,
           film_start: float = 0.0) -> QCReport:
    """`film_start` is where the product film begins (after a branding intro clip):
    its intentional fade-in from black is allowed there too."""
    q = cfg.get("qc")
    W, H, fps = cfg.get("video.width"), cfg.get("video.height"), cfg.get("video.fps")
    target = float(cfg.get("video.duration"))
    rep = QCReport()

    if not path.exists() or path.stat().st_size < 50_000:
        rep.add("file", False, "output file missing or implausibly small")
        return rep
    try:
        info = probe(path)
    except Exception as e:
        rep.add("container", False, f"ffprobe could not read the file: {e}")
        return rep
    rep.add("container", "mp4" in info["format"].get("format_name", ""), info["format"].get("format_name", "?"))

    vs = [s for s in info["streams"] if s["codec_type"] == "video"]
    aus = [s for s in info["streams"] if s["codec_type"] == "audio"]
    if not vs:
        rep.add("video stream", False, "no video stream")
        return rep
    v = vs[0]
    dur = float(info["format"].get("duration", 0))
    rep.add("duration", abs(dur - target) <= q["duration_tolerance"],
            f"{dur:.2f}s (target {target:.0f}s ± {q['duration_tolerance']}s)")
    rep.add("resolution", (v["width"], v["height"]) == (W, H), f"{v['width']}x{v['height']}")
    rep.add("aspect ratio", v["width"] * 16 == v["height"] * 9, f"{v['width']}:{v['height']} (9:16 expected)")
    num, den = map(int, v.get("avg_frame_rate", "0/1").split("/"))
    real_fps = num / den if den else 0
    rep.add("frame rate", abs(real_fps - fps) < 0.01, f"{real_fps:.3f} fps")
    rep.add("codec", v["codec_name"] == "h264" and v.get("pix_fmt") == "yuv420p",
            f"{v['codec_name']} / {v.get('pix_fmt')} / {v.get('profile')}")

    # playable: full decode without errors
    r = _run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"], timeout=600)
    errs = r.stderr.strip()
    rep.add("decodes cleanly", r.returncode == 0 and not errs, "ok" if not errs else errs[:300])

    # black frames: only allowed in the intentional fade-in / fade-out
    r = _run(["ffmpeg", "-hide_banner", "-i", str(path), "-vf", "blackdetect=d=0.05:pic_th=0.98:pix_th=0.04",
              "-an", "-f", "null", "-"], timeout=600)
    bad = []
    for m in re.finditer(r"black_start:([\d.]+) black_end:([\d.]+)", r.stderr):
        s, e = float(m.group(1)), float(m.group(2))
        head_ok = any(abs(s - fs) < 0.05 and e <= fs + q["max_black_head"] for fs in {0.0, film_start})
        tail_ok = e >= dur - 0.1 and s >= dur - q["max_black_tail"]
        if not (head_ok or tail_ok):
            bad.append(f"{s:.2f}-{e:.2f}s")
    rep.add("no black frames", not bad, "none outside fades" if not bad else "black at " + ", ".join(bad))

    if render_stats:
        fps_ = fps
        film_len = render_stats.get("frames", 0) / fps_
        flat = [f for f in render_stats.get("flat_frames", [])
                if q["max_black_head"] * fps_ < f < (film_len - q["max_black_tail"]) * fps_]
        rep.add("no empty frames", not flat,
                "all frames contain image detail" if not flat else f"{len(flat)} flat frames, first at {flat[0] / fps_:.2f}s")

    if expect_audio:
        if not aus:
            rep.add("audio", False, "music expected but no audio stream")
        else:
            a = aus[0]
            adur = float(a.get("duration", dur))
            r = _run(["ffmpeg", "-hide_banner", "-i", str(path), "-vn", "-af", "volumedetect", "-f", "null", "-"])
            mx = re.search(r"max_volume: ([-\d.]+) dB", r.stderr)
            mean = re.search(r"mean_volume: ([-\d.]+) dB", r.stderr)
            peak = float(mx.group(1)) if mx else -99
            ok = a["codec_name"] == "aac" and abs(adur - dur) < 0.3 and peak > q["audio_min_peak_db"] and peak <= 0.0
            rep.add("audio", ok, f"{a['codec_name']} {a.get('sample_rate')}Hz, {adur:.2f}s, "
                    f"peak {peak:.1f} dB, mean {float(mean.group(1)) if mean else -99:.1f} dB")
    else:
        rep.add("audio", True, "no music for this video (silent track not required)")
    return rep
