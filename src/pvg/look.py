"""The visual treatment: normalisation, colour grade, backdrops, finishing.

Every value comes from the template's `look:` section so the whole studio
shares one consistent image style.
"""
from __future__ import annotations

import colorsys

import numpy as np
from PIL import Image, ImageFilter


def luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


# ----------------------------------------------------------------------------- normalisation
def normalize_photo(rgb: np.ndarray, mask: np.ndarray | None, ref_lum: float | None,
                    look: dict) -> np.ndarray:
    """White-balance from the (neutral) background and match product exposure."""
    n = look.get("normalize", {})
    lin = srgb_to_linear(rgb)
    if mask is not None:
        bg_w = (mask < 0.1)
        fg_w = (mask > 0.7)
    else:
        bg_w = fg_w = np.ones(rgb.shape[:2], bool)

    wb = float(n.get("white_balance", 0))
    if wb > 0 and mask is not None and bg_w.mean() > 0.05:
        ref = lin[bg_w]
        # Only trust a near-neutral, mid/high background (wall, sweep, table).
        # A coloured "background" is usually the product's own material
        # (close-ups) and must never be neutralised.
        mean = ref.mean(axis=0) + 1e-6
        if mean.mean() > 0.05 and (mean.max() - mean.min()) / mean.max() < 0.20:
            gains = mean.mean() / mean
            gains = 1 + (gains - 1) * wb
            lin = lin * gains

    em = float(n.get("exposure_match", 0))
    if em > 0 and ref_lum is not None and fg_w.mean() > 0.01:
        cur = float(np.median(luminance(lin)[fg_w]))
        if cur > 1e-4:
            ev = np.log2(ref_lum / cur) * em
            ev = float(np.clip(ev, -n.get("max_ev", 0.6), n.get("max_ev", 0.6)))
            lin = lin * (2 ** ev)
    return np.clip(linear_to_srgb(lin), 0, 1).astype(np.float32)


def product_luminance(rgb: np.ndarray, mask: np.ndarray | None) -> float:
    lin = srgb_to_linear(rgb)
    sel = (mask > 0.7) if mask is not None else np.ones(rgb.shape[:2], bool)
    if sel.mean() < 0.01:
        sel = np.ones(rgb.shape[:2], bool)
    return float(np.median(luminance(lin)[sel]))


# ----------------------------------------------------------------------------- grade
def _tone_curve(g: dict) -> np.ndarray:
    x = np.linspace(0, 1, 1024, dtype=np.float64)
    c, p = g.get("contrast", 1.0), g.get("pivot", 0.42)
    # contrast around pivot in a log-ish space, smooth with a sigmoid blend
    y = p * (x / p) ** c
    hi = x > p
    y[hi] = 1 - (1 - p) * ((1 - x[hi]) / (1 - p)) ** c
    roll = g.get("highlight_rolloff", 1.0)
    if roll < 1.0:
        # gentle shoulder: keeps whites white but compresses the top stop
        k = 0.70
        over = y > k
        u = (y[over] - k) / (1 - k)
        y[over] = k + (1 - k) * (u * (1 - (1 - roll) * u) / roll)
    lift = g.get("black_lift", 0.0)
    y = lift + (1 - lift) * y
    return np.clip(y, 0, 1)


def grade(rgb: np.ndarray, look: dict) -> np.ndarray:
    g = look.get("grade", {})
    curve = _tone_curve(g)
    idx = np.clip((rgb * 1023).astype(np.int32), 0, 1023)
    out = curve[idx].astype(np.float32)
    sat = g.get("saturation", 1.0)
    if sat != 1.0:
        lum = luminance(out)[..., None]
        out = lum + (out - lum) * sat
    warm = g.get("warmth", 0.0)
    if warm:
        lum = luminance(out)[..., None]
        w = (lum - 0.45) * 2 * warm  # + in highlights, - in shadows
        out = out + np.concatenate([w, w * 0.25, -w], axis=-1)
    return np.clip(out, 0, 1).astype(np.float32)


# ----------------------------------------------------------------------------- backdrop
def hex_to_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def choose_backdrop_mode(look: dict, product_lum: float) -> str:
    mode = look.get("backdrop", {}).get("mode", "auto")
    if mode in ("dark", "light"):
        return mode
    # Contrast rule (how outerwear is shot for e-commerce): dark and mid-tone
    # products go on a light seamless sweep so the silhouette reads; only
    # genuinely light products get the dark studio.
    return "light" if product_lum < float(look.get("backdrop", {}).get("light_below", 0.18)) else "dark"


def mode_look(look: dict, mode: str) -> dict:
    """The look with the per-backdrop overrides (look.modes.<mode>) merged in."""
    def merge(a, b):
        out = dict(a)
        for k, v in b.items():
            out[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
        return out
    return merge(look, (look.get("modes") or {}).get(mode, {}) or {})


def backdrop_tone(backdrop: np.ndarray) -> np.ndarray:
    """Representative paper colour (centre of the sweep), shape (3,)."""
    h, w = backdrop.shape[:2]
    return backdrop[int(h * 0.40):int(h * 0.55), int(w * 0.4):int(w * 0.6)].reshape(-1, 3).mean(0)


def product_hue(rgb: np.ndarray, mask: np.ndarray | None) -> tuple[float, float]:
    sel = (mask > 0.7) if mask is not None else np.ones(rgb.shape[:2], bool)
    px = rgb[sel] if sel.mean() > 0.01 else rgb.reshape(-1, 3)
    m = np.median(px, axis=0)
    h, l, s = colorsys.rgb_to_hls(*m)
    return h, s


def make_backdrop(w: int, h: int, mode: str, look: dict, hue_sat: tuple[float, float],
                  spot_xy: tuple[float, float], override_hex: str | None = None) -> np.ndarray:
    """Seamless studio sweep: radial falloff + soft key light behind the product."""
    b = look.get("backdrop", {})
    p = b.get(mode, {})
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xx - w * 0.5) / (w * 0.5), (yy - h * 0.46) / (h * 0.5)
    r = np.sqrt(nx ** 2 * 0.9 + ny ** 2 * 0.55)
    base = p["edge"] + (p["center"] - p["edge"]) * np.clip(1 - r ** 1.6 / 1.6, 0, 1)
    sx, sy = spot_xy
    sr = np.sqrt(((xx - sx) / (w * 0.42)) ** 2 + ((yy - sy) / (h * 0.30)) ** 2)
    base = base + p.get("spot", 0) * np.exp(-sr ** 2 * 1.6)
    # subtle floor gradient: slightly brighter low centre, like a lit sweep
    base = base + (p["center"] - p["edge"]) * 0.10 * np.clip((yy / h - 0.65) / 0.35, 0, 1) * np.exp(-nx ** 2 * 2)

    if override_hex:
        tint_rgb = np.array(hex_to_rgb(override_hex), np.float32)
        tint_rgb = tint_rgb / max(luminance(tint_rgb[None])[0], 1e-3)
        col = base[..., None] * tint_rgb[None, None, :]
    elif p.get("color"):
        # a fixed paper colour (e.g. warm off-white), independent of the product
        tint_rgb = np.array(hex_to_rgb(p["color"]), np.float32)
        tint_rgb = tint_rgb / max(float(luminance(tint_rgb[None])[0]), 1e-3)
        col = base[..., None] * tint_rgb[None, None, :]
    else:
        hue, sat = hue_sat
        t = float(b.get("tint", 0.2)) * min(1.0, sat * 2.5)
        tr, tg, tb = colorsys.hls_to_rgb(hue, 0.5, 1.0)
        tint = np.array([tr, tg, tb], np.float32)
        tint = tint / max(float(luminance(tint[None])[0]), 1e-3)
        mix = (1 - t) + t * tint
        # keep the studio essentially neutral: cap the tint's chroma so a
        # saturated product never produces a coloured (cheap-looking) backdrop
        max_chroma = float(b.get("max_chroma", 0.10))
        dev = mix - mix.mean()
        span = float(np.abs(dev).max())
        if span > max_chroma:
            mix = mix.mean() + dev * (max_chroma / span)
        col = base[..., None] * mix[None, None, :]
    return np.clip(col, 0, 1).astype(np.float32)


# ----------------------------------------------------------------------------- finishing
def make_vignette(w: int, h: int, strength: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
    r = np.sqrt(nx ** 2 * 0.8 + ny ** 2 * 0.6)
    v = 1 - strength * np.clip(r - 0.35, 0, None) ** 1.8
    return np.clip(v, 0, 1).astype(np.float32)[..., None]


def make_grain_bank(w: int, h: int, n: int, seed: int) -> list[np.ndarray]:
    """Pre-computed fine film grain (slightly soft, luminance only)."""
    rng = np.random.default_rng(seed)
    bank = []
    for _ in range(n):
        g = rng.standard_normal((h // 2, w // 2)).astype(np.float32)
        gi = Image.fromarray(np.clip(g * 40 + 128, 0, 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        a = (np.asarray(gi, np.float32) - 128) / 40
        bank.append(a[..., None])
    return bank


def blur(rgb: np.ndarray, radius: float) -> np.ndarray:
    """Fast soft blur via reduced resolution (fine for defocus effects)."""
    if radius < 0.5:
        return rgb
    h, w = rgb.shape[:2]
    f = 4 if radius > 6 else 2
    im = Image.fromarray(np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8))
    sm = im.resize((w // f, h // f), Image.BILINEAR).filter(ImageFilter.GaussianBlur(radius / f))
    return np.asarray(sm.resize((w, h), Image.BICUBIC), np.float32) / 255.0


def finish_frame(rgb: np.ndarray, vignette: np.ndarray, grain: np.ndarray, grain_amt: float,
                 dither: np.ndarray) -> np.ndarray:
    """Vignette, grain, dither and quantise to 8-bit."""
    out = rgb * vignette
    if grain_amt > 0:
        lum = luminance(out)[..., None]
        wgt = 0.35 + 0.65 * np.sqrt(np.clip(lum * (1 - lum) * 4, 0, 1))  # mid-tones
        out = out + grain * (grain_amt * wgt)
    out = out * 255.0 + dither
    return np.clip(out, 0, 255).astype(np.uint8)
