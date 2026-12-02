"""Product isolation (alpha mattes).

Primary engine: rembg (ISNet / U2Net ONNX models, run locally, free).
Fallback: a classical backdrop-colour key that works on plain studio walls.
Photos that already have transparency (PNG/WebP cut-outs) use their own alpha.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from .logs import LOG

_SESSIONS: dict = {}


def rembg_available() -> bool:
    try:
        import rembg  # noqa: F401
        return True
    except Exception:
        return False


def _rembg_mask(img: Image.Image, model: str) -> Image.Image:
    from rembg import new_session, remove
    if model not in _SESSIONS:
        LOG.info("Loading segmentation model '%s' (first use downloads it once)", model)
        _SESSIONS[model] = new_session(model)
    return remove(img, session=_SESSIONS[model], only_mask=True).convert("L")


def _classic_mask(img: Image.Image) -> Image.Image:
    """Key out a plain backdrop using the colour of the image border."""
    small = img.copy()
    small.thumbnail((768, 768))
    a = np.asarray(small, np.float32) / 255.0
    h, w, _ = a.shape
    b = max(4, int(min(h, w) * 0.03))
    border = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3),
                             a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    spread = np.percentile(np.linalg.norm(border - bg, axis=1), 90) + 1e-3
    d = np.linalg.norm(a - bg, axis=2)
    m = np.clip((d - spread * 1.2) / (spread * 1.5 + 0.04), 0, 1)
    mi = Image.fromarray((m * 255).astype(np.uint8))
    mi = mi.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))  # close holes
    mi = mi.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))  # remove specks
    mi = mi.filter(ImageFilter.GaussianBlur(1.2))
    return mi.resize(img.size, Image.BILINEAR)


def compute_mask(img: Image.Image, engine: str, model: str,
                 own_alpha: Image.Image | None = None) -> tuple[Image.Image | None, str]:
    """Return (mask, source). mask is None when segmentation is disabled/failed."""
    if own_alpha is not None:
        ext = own_alpha.getextrema()
        if ext[0] < 250:  # has real transparency
            return own_alpha, "embedded-alpha"
    if engine == "none":
        return None, "none"
    if engine in ("auto", "rembg"):
        if rembg_available():
            try:
                return _rembg_mask(img, model), f"rembg:{model}"
            except Exception as e:  # model download / runtime failure
                LOG.warning("rembg failed (%s); falling back to classic keying", e)
                if engine == "rembg":
                    return None, "failed"
        elif engine == "rembg":
            LOG.warning("rembg is not installed; cannot segment")
            return None, "failed"
    return _classic_mask(img), "classic"


def mask_quality(mask: np.ndarray) -> dict:
    """Simple diagnostics for a float mask in [0, 1]."""
    cov = float(mask.mean())
    solid = float((mask > 0.5).mean())
    soft = float(((mask > 0.08) & (mask < 0.92)).mean())
    return {"coverage": cov, "solid": solid,
            "softness": soft / max(solid, 1e-6)}


def refine_alpha(rgb: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Choke the matte slightly and decontaminate edge colours.

    Removes the light/dark fringe left by the original background so the
    product sits cleanly on the generated studio backdrop.
    """
    a = np.clip((alpha - 0.06) / 0.90, 0, 1) ** 1.15
    # Punch out background seen *through* the product (gaps between arm and
    # body, handles, straps) that the matte kept: pixels matching the backdrop
    # colour. Only when product and backdrop colours are clearly different.
    bg_sel = alpha < 0.05
    fg_sel = alpha > 0.95
    if bg_sel.mean() > 0.05 and fg_sel.mean() > 0.02:
        bg_col = np.median(rgb[bg_sel][::7], axis=0)
        fg_col = np.median(rgb[fg_sel][::7], axis=0)
        if np.linalg.norm(fg_col - bg_col) > 0.30:
            dist = np.linalg.norm(rgb - bg_col, axis=2)
            hole = np.clip((0.10 - dist) / 0.05, 0, 1)
            # keep only solid patches (real gaps); thin specular highlights on
            # glossy materials are removed by a morphological opening
            k = max(5, int(min(rgb.shape[:2]) * 0.006)) | 1
            hi = Image.fromarray((hole * 255).astype(np.uint8))
            hi = hi.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k))
            hole = np.minimum(hole, np.asarray(hi, np.float32) / 255.0)
            a = a * (1 - hole)
    solid = (a > 0.97).astype(np.float32)
    h, w = a.shape
    # Propagate interior colour outwards (normalised blur) at reduced resolution.
    scale = 4
    sw, sh = max(1, w // scale), max(1, h // scale)
    s_img = Image.fromarray((rgb * solid[..., None] * 255).astype(np.uint8)).resize((sw, sh), Image.BOX)
    s_msk = Image.fromarray((solid * 255).astype(np.uint8)).resize((sw, sh), Image.BOX)
    r = 3
    num = np.asarray(s_img.filter(ImageFilter.GaussianBlur(r)), np.float32)
    den = np.asarray(s_msk.filter(ImageFilter.GaussianBlur(r)), np.float32)[..., None]
    est = num / np.maximum(den, 1.0)
    est_full = np.asarray(Image.fromarray(np.clip(est, 0, 255).astype(np.uint8)).resize((w, h), Image.BILINEAR),
                          np.float32) / 255.0
    edge = np.clip(1.0 - a, 0, 1)[..., None] * (a[..., None] > 0.002)
    k = np.sqrt(edge) * (1.0 - solid[..., None])
    out = rgb * (1 - k) + est_full * k
    return out.astype(np.float32), a.astype(np.float32)
