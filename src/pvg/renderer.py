"""Frame renderer + encoder.

Every frame is composed in floating point:
    backdrop (parallax)  ->  soft contact shadow  ->  product layer (camera move)
    -> light sweep -> transition blend -> fades -> vignette -> grain -> 8-bit
and streamed straight into FFmpeg (H.264 High, yuv420p, BT.709).
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from . import look
from .analysis import Prepared
from .config import Config
from .logs import LOG
from .planner import Shot, Storyboard


class RenderError(Exception):
    pass


# ----------------------------------------------------------------------------- easing
def ease(name: str, u: float) -> float:
    u = min(1.0, max(0.0, u))
    if name == "linear":
        return u
    if name == "ease_in_out_cubic":
        return 4 * u ** 3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2
    if name == "ease_out_cubic":
        return 1 - (1 - u) ** 3
    return 0.5 - 0.5 * math.cos(math.pi * u)  # ease_in_out_sine (default)


def smoothstep(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


# ----------------------------------------------------------------------------- layers
@dataclass
class Plate:
    rgb: Image.Image          # premultiplied RGB (studio) or plain RGB (bleed)
    alpha: Image.Image | None
    kp: float                 # plate px per source px
    src_w: int
    src_h: int


def _to_img(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8))


def _border_connected(m: np.ndarray, thr: float = 0.35) -> np.ndarray:
    """Keep only the parts of a soft mask connected to the frame edge.

    Bright surroundings (walls, floors) reach the edge of the photo; bright
    product features (labels, zip teeth, metal) are enclosed by the product.
    """
    from PIL import ImageDraw
    h, w = m.shape
    s = 256 / max(h, w)
    sw, sh = max(2, int(w * s)), max(2, int(h * s))
    small = Image.fromarray(((m > thr) * 255).astype(np.uint8)).resize((sw, sh), Image.NEAREST)
    small = small.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    a = np.asarray(small)
    seeds = [(x, 0) for x in range(sw)] + [(x, sh - 1) for x in range(sw)] + \
            [(0, y) for y in range(sh)] + [(sw - 1, y) for y in range(sh)]
    img = small.copy()
    for x, y in seeds:
        if a[y, x] == 255 and img.getpixel((x, y)) == 255:
            ImageDraw.floodfill(img, (x, y), 128)
    keep = (np.asarray(img) == 128).astype(np.uint8) * 255
    keep_full = np.asarray(Image.fromarray(keep).resize((w, h), Image.BILINEAR)
                           .filter(ImageFilter.MaxFilter(5)), np.float32) / 255.0
    return m * keep_full


def build_plate(prep: Prepared, shot: Shot, look_cfg: dict, backdrop_mode: str = "dark",
                paper: np.ndarray | None = None) -> Plate:
    """Pre-scale the source so per-frame resampling stays close to 1:1 (no aliasing)."""
    zmax = max(shot.move["zoom"])
    h, w = prep.rgb.shape[:2]
    kp = min(1.0, shot.scale * zmax * 1.02)
    rgb, alpha = prep.rgb, prep.alpha
    if shot.mode == "studio" and alpha is not None:
        rgb_out = rgb * alpha[..., None]
        a_img = _to_img(alpha)
    else:
        rgb_out = rgb
        relight = float(look_cfg.get("detail_relight", 0))
        if shot.role == "detail" and relight > 0:
            # Relight close-ups to match the studio: surroundings (outside the
            # product matte) and bright neutral walls are pulled towards the
            # studio tone - into shadow on the dark set, onto clean paper on
            # the light set.
            # detect surfaces on a smoothed copy so textured floors/walls (wood
            # grain, plaster) are keyed as one even region, not in patches
            sm = np.asarray(_to_img(rgb).resize((max(2, w // 8), max(2, h // 8)), Image.BOX)
                            .filter(ImageFilter.GaussianBlur(2)).resize((w, h), Image.BILINEAR),
                            np.float32) / 255.0
            lum = look.luminance(sm)
            sat = sm.max(axis=2) - sm.min(axis=2)
            wall = np.clip((lum - 0.50) / 0.20, 0, 1) * np.clip((0.15 - sat) / 0.08, 0, 1)
            wall = _border_connected(wall)
            # Only trust the matte as "product vs surroundings" when it covers a
            # substantial area; a tiny matte (just a button or label) means the
            # rest of the frame is product material and must not be darkened.
            use_matte = alpha is not None and prep.info.coverage >= 0.2
            bgness = np.maximum(1 - alpha, wall * 0.85) if use_matte else wall
            # grow the shadow region slightly *into* the product edge before
            # softening, so no bright rim (glow halo) survives around it
            k = int(max(w, h) * 0.006) | 1
            soft_img = _to_img(bgness).filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.GaussianBlur(k * 0.6))
            soft = np.asarray(soft_img, np.float32) / 255.0
            target = np.zeros(3, np.float32) if (backdrop_mode == "dark" or paper is None) else paper
            k3 = (relight * soft)[..., None]
            rgb_out = rgb * (1 - k3) + target[None, None, :] * k3
        a_img = None
    img = _to_img(rgb_out)
    if kp < 0.999:
        size = (max(1, round(w * kp)), max(1, round(h * kp)))
        img = img.resize(size, Image.LANCZOS)
        a_img = a_img.resize(size, Image.LANCZOS) if a_img is not None else None
        kp = size[0] / w
    if shot.scale * zmax > 1.05:  # enlarging: restore crispness
        img = img.filter(ImageFilter.UnsharpMask(radius=1.6, percent=55, threshold=2))
    return Plate(rgb=img, alpha=a_img, kp=kp, src_w=w, src_h=h)


# ----------------------------------------------------------------------------- state
class RenderState:
    """Everything a worker needs; built once, inherited by forked workers."""

    def __init__(self, cfg: Config, board: Storyboard, prepared: list[Prepared], seed: int,
                 end_card: Image.Image | None = None):
        self.cfg = cfg
        self.W, self.H = cfg.get("video.width"), cfg.get("video.height")
        self.fps = cfg.get("video.fps")
        self.board = board
        self.shots = board.shots
        tpl = cfg.tpl
        self.look = tpl.get("look")
        self.easing = tpl.get("camera.easing", "ease_in_out_sine")
        self.parallax = float(tpl.get("camera.parallax", 0.3))
        by_name = {p.info.name: p for p in prepared}
        hero = by_name[board.hero]
        override = cfg.get("branding.colors.backdrop") if cfg.get("branding.enabled") else None
        mode = look.choose_backdrop_mode(self.look, hero.info.product_lum)
        board.backdrop = mode
        self.look = look.mode_look(self.look, mode)
        pad = 0.08
        bw, bh = int(self.W * (1 + 2 * pad)), int(self.H * (1 + 2 * pad))
        spot = (bw / 2, self.H * pad + self.shots[0].anchor_out[1] * 0.92)
        self.backdrop = look.make_backdrop(bw, bh, mode, self.look, hero.info.hue_sat, spot, override)
        # colour that fades and dips go to: black in the dark studio, the
        # paper tone in the light studio (no dirty grey dips on a white set)
        self.fade_rgb = (np.zeros(3, np.float32) if mode == "dark"
                         else look.backdrop_tone(self.backdrop).astype(np.float32))
        self.plates = [build_plate(by_name[s.photo], s, self.look, mode, self.fade_rgb)
                       for s in self.shots]
        self.pad_px = (int(self.W * pad), int(self.H * pad))
        self.vignette = look.make_vignette(self.W, self.H, float(self.look.get("vignette", 0)))
        self.grain = look.make_grain_bank(self.W, self.H, 10, seed)
        self.grain_amt = float(self.look.get("grain", 0))
        rng = np.random.default_rng(seed + 1)
        self.dither = ((rng.random((self.H, self.W, 1), np.float32)
                        + rng.random((self.H, self.W, 1), np.float32)) - 1.0) * 0.5
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        ang = math.radians(float(self.look["light_sweep"].get("angle", 24)))
        # coordinate along the sweep direction, normalised 0..1 across the frame
        proj = xx * math.cos(ang) + yy * math.sin(ang) * 0.35
        self.sweep_coord = (proj - proj.min()) / (proj.max() - proj.min())
        self.end_card = None if end_card is None else np.asarray(end_card, np.float32) / 255.0
        self.end_card_dur = float(cfg.get("branding.outro.end_card.duration", 2.5))
        self.seed = seed


_STATE: RenderState | None = None


# ----------------------------------------------------------------------------- per-shot
def _camera(st: RenderState, s: Shot, t: float):
    hold = s.effects.get("hold", 0.0)
    t0, t1 = s.start, max(s.start + 0.1, s.end - hold)
    e = ease(st.easing, (t - t0) / (t1 - t0))
    z0, z1 = s.move["zoom"]
    (px0, py0), (px1, py1) = s.move["pan"]
    z = z0 + (z1 - z0) * e
    ox = (px0 + (px1 - px0) * e) * st.W
    oy = (py0 + (py1 - py0) * e) * st.H
    return z, ox, oy


def _affine(s: Shot, plate: Plate, z: float, ox: float, oy: float, out_scale: float = 1.0):
    sc = s.scale * z * out_scale
    a = plate.kp / sc
    ax_o, ay_o = (s.anchor_out[0] + ox) * out_scale, (s.anchor_out[1] + oy) * out_scale
    c = plate.kp * s.anchor_src[0] - ax_o * a
    f = plate.kp * s.anchor_src[1] - ay_o * a
    return (a, 0.0, c, 0.0, a, f)


def _clamp_bleed(st: RenderState, s: Shot, plate: Plate, z: float, ox: float, oy: float):
    """Keep full-bleed photos covering the frame (never show an edge)."""
    sc = s.scale * z
    w, h = plate.src_w * sc, plate.src_h * sc
    # top-left of the image in output coords
    x0 = s.anchor_out[0] + ox - s.anchor_src[0] * sc
    y0 = s.anchor_out[1] + oy - s.anchor_src[1] * sc
    nx0 = min(0.0, max(st.W - w, x0))
    ny0 = min(0.0, max(st.H - h, y0))
    return ox + (nx0 - x0), oy + (ny0 - y0)


def render_shot(st: RenderState, idx: int, t: float) -> np.ndarray:
    s, plate = st.shots[idx], st.plates[idx]
    W, H = st.W, st.H
    z, ox, oy = _camera(st, s, t)
    if s.mode == "bleed":
        ox, oy = _clamp_bleed(st, s, plate, z, ox, oy)
        data = _affine(s, plate, z, ox, oy)
        img = plate.rgb.transform((W, H), Image.AFFINE, data, Image.BICUBIC)
        out = np.asarray(img, np.float32) / 255.0
        alpha = None
    else:
        data = _affine(s, plate, z, ox, oy)
        fg = np.asarray(plate.rgb.transform((W, H), Image.AFFINE, data, Image.BICUBIC), np.float32) / 255.0
        alpha_img = plate.alpha.transform((W, H), Image.AFFINE, data, Image.BICUBIC)
        alpha = np.asarray(alpha_img, np.float32)[..., None] / 255.0
        # backdrop with parallax
        px, py = st.pad_px
        bx = int(round(px - ox * st.parallax))
        by = int(round(py - oy * st.parallax))
        bx = min(max(bx, 0), st.backdrop.shape[1] - W)
        by = min(max(by, 0), st.backdrop.shape[0] - H)
        bg = st.backdrop[by:by + H, bx:bx + W]
        # soft shadow cast down-and-behind the product (computed at 1/4 res)
        sh = st.look.get("shadow", {})
        if sh.get("opacity", 0) > 0:
            q = 4
            off = sh.get("offset", 0.012) * H
            d_small = _affine(s, plate, z, ox, oy + off, 1.0 / q)
            small = plate.alpha.transform((W // q, H // q), Image.AFFINE, d_small, Image.BILINEAR)
            small = small.filter(ImageFilter.GaussianBlur(sh.get("blur", 0.02) * H / q))
            shadow = np.asarray(small.resize((W, H), Image.BILINEAR), np.float32)[..., None] / 255.0
            bg = bg * (1 - sh["opacity"] * shadow)
        out = bg * (1 - alpha) + fg

    # light sweep (reveal / hero)
    sw = s.effects.get("sweep")
    if sw:
        lt = t - s.start
        t0, t1 = sw
        if t0 <= lt <= t1:
            ls = st.look["light_sweep"]
            u = ease("ease_in_out_sine", (lt - t0) / (t1 - t0))
            pos = -0.25 + 1.5 * u
            band = np.exp(-((st.sweep_coord - pos) / ls["width"]) ** 2)[..., None]
            env = math.sin(math.pi * (lt - t0) / (t1 - t0))
            lum = look.luminance(out)[..., None]
            m = alpha if alpha is not None else 1.0
            out = out + band * m * ls["intensity"] * env * (0.25 + 0.75 * np.sqrt(np.clip(lum, 0, 1)))

    # rack focus (reveal)
    rf = s.effects.get("rack_focus")
    if rf:
        lt = t - s.start
        if lt < rf["duration"]:
            r = rf["blur"] * (1 - ease("ease_out_cubic", lt / rf["duration"]))
            out = look.blur(out, r)
    return out


# ----------------------------------------------------------------------------- frame
def render_frame(st: RenderState, fi: int) -> np.ndarray:
    t = fi / st.fps
    T = st.board.duration
    active = [i for i, s in enumerate(st.shots) if s.start - 1e-6 <= t <= s.end + 1e-6]
    if not active:
        active = [min(range(len(st.shots)), key=lambda i: abs(st.shots[i].cut_in - t))]
    if len(active) == 1:
        out = render_shot(st, active[0], t)
    else:
        a, b = active[0], active[1]
        sa, sb = st.shots[a], st.shots[b]
        tr = sa.trans_out or {"type": "dissolve", "duration": 0.9}
        d = max(1e-3, tr["duration"])
        w = smoothstep((t - (sa.cut_out - d / 2)) / d)
        A = render_shot(st, a, t)
        B = render_shot(st, b, t)
        if tr["type"] == "soft_focus":
            r = float(tr.get("blur", 16))
            A = look.blur(A, r * w)
            B = look.blur(B, r * 0.6 * (1 - w))
        out = A * (1 - w) + B * w
        if tr["type"] == "dip":
            k = float(tr.get("depth", 0.8)) * math.sin(math.pi * w)
            out = out * (1 - k) + st.fade_rgb * k

    # global fades
    first, last = st.shots[0], st.shots[-1]
    fin = first.effects.get("fade_in", 0)
    if fin and t < fin:
        k = ease("ease_in_out_sine", t / fin) ** 1.3
        out = out * k + st.fade_rgb * (1 - k)
    # optional branded end card over the last seconds
    if st.end_card is not None and t > T - st.end_card_dur:
        u = smoothstep((t - (T - st.end_card_dur)) / 0.9)
        bgc = st.backdrop[st.pad_px[1]:st.pad_px[1] + st.H, st.pad_px[0]:st.pad_px[0] + st.W]
        card_rgb, card_a = st.end_card[..., :3], st.end_card[..., 3:4]
        card = bgc * (1 - card_a) + card_rgb * card_a
        out = out * (1 - u) + card * u
    else:
        fout = last.effects.get("fade_out", 0)
        if fout and t > T - fout:
            k = ease("ease_in_out_sine", (T - t) / fout)
            out = out * k + st.fade_rgb * (1 - k)

    return look.finish_frame(out, st.vignette, st.grain[(fi * 7 + st.seed) % len(st.grain)],
                             st.grain_amt, st.dither)


def _work(fi: int):
    frame = render_frame(_STATE, fi)
    small = frame[::8, ::8].astype(np.float32) / 255.0
    return fi, frame.tobytes(), float(small.std()), float(small.mean())


# ----------------------------------------------------------------------------- encode
def ffmpeg_video_cmd(cfg: Config, out: Path) -> list[str]:
    W, H, fps = cfg.get("video.width"), cfg.get("video.height"), cfg.get("video.fps")
    e = cfg.get("video.encoder")
    maxrate = str(e.get("max_bitrate", "16M"))
    buf = f"{int(''.join(c for c in maxrate if c.isdigit())) * 2}M"
    return ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-c:v", "libx264", "-preset", str(e.get("preset", "slow")), "-crf", str(e.get("crf", 16)),
            "-maxrate", maxrate, "-bufsize", buf, "-profile:v", "high", "-level:v", "4.2",
            "-tune", "film", "-x264-params", "aq-mode=3:aq-strength=0.9",
            "-g", str(fps * 2), "-keyint_min", str(fps), "-sc_threshold", "0",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-r", str(fps), "-movflags", "+faststart", "-an", str(out)]


def render_video(cfg: Config, board: Storyboard, prepared: list[Prepared], seed: int,
                 out: Path, end_card: Image.Image | None = None,
                 snapshot_times: dict | None = None) -> dict:
    """Render all frames into `out` (video only). Returns render statistics."""
    global _STATE
    t_start = time.time()
    _STATE = RenderState(cfg, board, prepared, seed, end_card)
    fps = cfg.get("video.fps")
    n = int(round(board.duration * fps))
    snaps_idx = {k: min(n - 1, int(round(v * fps))) for k, v in (snapshot_times or {}).items()}
    snaps: dict = {}

    workers = cfg.get("render.workers", "auto")
    workers = (os.cpu_count() or 2) if workers in (None, "auto") else int(workers)
    use_pool = workers > 1 and "fork" in mp.get_all_start_methods()

    cmd = ffmpeg_video_cmd(cfg, out)
    LOG.debug("ffmpeg: %s", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    stats = {"frames": n, "flat_frames": [], "dark_frames": []}
    min_std = float(cfg.get("qc.min_frame_detail", 0.004))
    try:
        if use_pool:
            ctx = mp.get_context("fork")
            pool = ctx.Pool(workers)
            it = pool.imap(_work, range(n), chunksize=2)
        else:
            pool = None
            it = map(_work, range(n))
        last_log = time.time()
        for fi, buf, std, mean in it:
            try:
                proc.stdin.write(buf)
            except BrokenPipeError:
                break
            if std < min_std:
                stats["flat_frames"].append(fi)
            if mean < 0.01:
                stats["dark_frames"].append(fi)
            for k, v in snaps_idx.items():
                if v == fi:
                    snaps[k] = Image.frombytes("RGB", (_STATE.W, _STATE.H), buf)
            if time.time() - last_log > 10:
                LOG.info("  rendering… %d%% (%d/%d frames)", 100 * fi // n, fi, n)
                last_log = time.time()
        if pool:
            pool.close()
            pool.join()
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        err = proc.stderr.read().decode(errors="replace")
        rc = proc.wait()
    if rc != 0:
        raise RenderError(f"FFmpeg encoding failed (exit {rc}): {err.strip()[-800:]}")
    stats["seconds"] = round(time.time() - t_start, 1)
    stats["snapshots"] = snaps
    LOG.info("  rendered %d frames in %.1fs (%s workers)", n, stats["seconds"], workers if use_pool else 1)
    return stats
