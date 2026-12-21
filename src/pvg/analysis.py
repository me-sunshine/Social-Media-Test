"""Photo analysis: quality, product isolation, view type, hero score, details.

Works from the photographs alone; no descriptions or external APIs needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from . import look
from .config import Config
from .logs import LOG
from .segmentation import compute_mask, mask_quality, refine_alpha


class InsufficientPhotos(Exception):
    """Raised with a human-readable explanation when no good video is possible."""

    def __init__(self, reasons: list[str], advice: list[str]):
        self.reasons, self.advice = reasons, advice
        super().__init__("; ".join(reasons))


@dataclass
class Region:
    cx: float           # centre in source pixels
    cy: float
    size: float         # square window side in source pixels
    score: float


@dataclass
class PhotoInfo:
    path: str
    name: str
    width: int
    height: int
    usable: bool = True
    issues: list = field(default_factory=list)
    sharpness: float = 0.0
    brightness: float = 0.0
    clipped: float = 0.0
    dhash: str = ""
    mask_source: str = "none"
    mask_ok: bool = False
    coverage: float = 0.0
    bbox: tuple = (0, 0, 0, 0)          # x0, y0, x1, y1 (source px)
    borders: list = field(default_factory=list)
    kind: str = "full"                   # full | detail
    symmetry: float = 0.0
    detail_density: float = 0.0
    hero_score: float = 0.0
    detail_score: float = 0.0            # ranking among close-up photos
    focus_score: float = 0.0             # strength of the most interesting feature
    regions: list = field(default_factory=list)
    focus: tuple = (0.5, 0.5)            # salient point (fractions) for full-bleed framing
    product_lum: float = 0.0
    hue_sat: tuple = (0.0, 0.0)

    def summary(self) -> dict:
        d = asdict(self)
        d["regions"] = [asdict(r) if isinstance(r, Region) else r for r in self.regions]
        return d


@dataclass
class Prepared:
    """Runtime pixels for a photo (not serialised)."""
    info: PhotoInfo
    rgb: np.ndarray                  # graded float32 [0,1] HxWx3
    alpha: np.ndarray | None         # refined float32 [0,1] HxW


def list_photos(folder: Path, formats: list[str]) -> list[Path]:
    exts = {"." + f.lower().lstrip(".") for f in formats}
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in exts and not p.name.startswith("."))


def _load(path: Path) -> tuple[Image.Image, Image.Image | None]:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    alpha = None
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        alpha = im.getchannel("A")
        # composite onto neutral grey so transparent areas don't read as black
        bg = Image.new("RGB", im.size, (128, 128, 128))
        bg.paste(im, mask=alpha)
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")
    return im, alpha


def _small(a: np.ndarray, long_side: int = 768) -> np.ndarray:
    h, w = a.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return a
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    return np.asarray(im.resize((int(w * s), int(h * s)), Image.BOX), np.float32) / 255.0


def _laplacian_var(lum: np.ndarray, sel: np.ndarray | None) -> float:
    lap = (-4 * lum[1:-1, 1:-1] + lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:])
    lap = lap * 255
    if sel is not None:
        s = sel[1:-1, 1:-1]
        if s.mean() > 0.02:
            return float(lap[s].var())
    return float(lap.var())


def _dhash(lum: np.ndarray) -> str:
    im = Image.fromarray((lum * 255).astype(np.uint8)).resize((9, 8), Image.BILINEAR)
    a = np.asarray(im, np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return "%016x" % int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def _box_mean(a: np.ndarray, k: int) -> np.ndarray:
    """Mean over k x k windows (valid positions), via integral image."""
    ii = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    s = ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]
    return s / (k * k)


def _main_body_rows(body: np.ndarray, row_w: np.ndarray, gap: int) -> np.ndarray:
    """Rows of the largest contiguous run of 'wide' rows.

    A stand is pole (thin rows) + base (wide rows again); the base must not
    extend the product's box, so keep only the biggest run, bridging gaps of
    up to `gap` thin rows (seams, belts)."""
    idx = np.where(body)[0]
    if len(idx) == 0:
        return np.arange(len(body))
    runs, start = [], idx[0]
    for a, b in zip(idx, idx[1:]):
        if b - a > gap:
            runs.append((start, a))
            start = b
    runs.append((start, idx[-1]))
    best = max(runs, key=lambda r: row_w[r[0]:r[1] + 1].sum())
    return np.arange(best[0], best[1] + 1)


def _remove_stand(alpha: np.ndarray, bbox: tuple) -> np.ndarray:
    """Hide the display stand's pole below/inside the garment's hem (ghost-mannequin look).

    In the lower part of the product, and everywhere below it, any horizontal
    run of matte narrower than ~2.5% of the product width is a pole, not
    garment (cuffs and hems are far wider), so it is removed. Below the box
    (stand base) everything goes.
    """
    h, w = alpha.shape
    x0, y0, x1, y1 = (int(v) for v in bbox)
    if x1 <= x0 or y1 <= y0:
        return alpha
    min_run = max(4, int((x1 - x0) * 0.045))
    cx0, cx1 = x0 + (x1 - x0) * 0.30, x0 + (x1 - x0) * 0.70
    top = int(y0 + (y1 - y0) * 0.70)
    hard = alpha[top:] > 0.5
    keep = np.ones_like(hard)
    for r in range(hard.shape[0]):
        row = hard[r]
        if not row.any():
            continue
        d = np.diff(np.concatenate(([0], row.view(np.int8), [0])))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        for a, b in zip(starts, ends):
            if b - a < min_run and cx0 <= (a + b) / 2 <= cx1:
                keep[r, max(0, a - 2):b + 2] = False
    keep[max(0, y1 - top):] = False
    # soften the cut so no hard edge appears where the pole met the garment
    k = np.asarray(Image.fromarray((keep * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(3))
                   .filter(ImageFilter.GaussianBlur(1.5)), np.float32) / 255.0
    out = alpha.copy()
    out[top:] *= k
    return out


def _find_regions(rgb: np.ndarray, mask: np.ndarray, bbox_h: float, max_n: int = 4,
                  y_range: tuple | None = None) -> list[tuple]:
    """Interesting detail windows: edges + colour accents, on product material."""
    lum = look.luminance(rgb)
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, 1:-1] = lum[:, 2:] - lum[:, :-2]
    gy[1:-1] = lum[2:] - lum[:-2]
    grad = np.sqrt(gx ** 2 + gy ** 2)
    solid = mask > 0.6
    if solid.mean() < 0.01:
        return []
    med = np.median(rgb[solid], axis=0)
    cdist = np.linalg.norm(rgb - med, axis=2)
    material = (cdist < 0.16).astype(np.float32) * solid
    g = grad / (np.percentile(grad[solid], 98) + 1e-6)
    c = np.clip(cdist / 0.35, 0, 1)
    energy = (np.clip(g, 0, 1.5) + 0.9 * c) * solid
    k = int(np.clip(bbox_h * 0.24, 24, min(rgb.shape[:2]) * 0.6))
    if k >= min(rgb.shape[:2]) - 2:
        return []
    e = _box_mean(energy, k)
    m = _box_mean(solid.astype(np.float32), k)
    mat = _box_mean(material, k)
    valid = (m > 0.85) & (mat > 0.40)
    if y_range is not None:
        # mild preference for the middle of the product (pockets, logos, closures)
        # over its extremities (hems, cuffs)
        cy = np.arange(e.shape[0])[:, None] + k / 2
        ny = (cy - y_range[0]) / max(1, y_range[1] - y_range[0])
        e = e * (1 - 0.35 * np.clip(np.abs(ny - 0.5) * 2, 0, 1))
    score = np.where(valid, e, -1)
    out = []
    for _ in range(max_n):
        idx = int(np.argmax(score))
        y, x = divmod(idx, score.shape[1])
        if score[y, x] <= 0:
            break
        out.append((x + k / 2, y + k / 2, float(k), float(score[y, x])))
        y0, y1 = max(0, int(y - k * 0.9)), int(y + k * 0.9)
        x0, x1 = max(0, int(x - k * 0.9)), int(x + k * 0.9)
        score[y0:y1, x0:x1] = -1
    return out


def analyse_photo(path: Path, cfg: Config) -> tuple[PhotoInfo, Image.Image, np.ndarray | None]:
    a_cfg = cfg.get("analysis")
    img, own_alpha = _load(path)
    w, h = img.size
    info = PhotoInfo(path=str(path), name=path.name, width=w, height=h)

    if min(w, h) < a_cfg["min_short_side"]:
        info.usable = False
        info.issues.append(f"resolution {w}x{h} is below the minimum short side "
                           f"of {a_cfg['min_short_side']}px")

    mask_img, src = compute_mask(img, a_cfg["segmentation"], a_cfg["rembg_model"], own_alpha)
    info.mask_source = src
    mask = None if mask_img is None else np.asarray(mask_img, np.float32) / 255.0

    rgb_full = np.asarray(img, np.float32) / 255.0
    small = _small(rgb_full)
    sh, sw = small.shape[:2]
    msmall = None
    if mask is not None:
        msmall = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((sw, sh), Image.BILINEAR),
                            np.float32) / 255.0
    lum = look.luminance(small)
    sel = (msmall > 0.6) if msmall is not None else None
    info.sharpness = round(_laplacian_var(lum, sel), 2)
    info.brightness = round(float(lum.mean()), 3)
    info.clipped = round(float(((small > 0.995).all(axis=2)).mean()), 4)
    info.dhash = _dhash(lum)
    if info.sharpness < a_cfg["min_sharpness"]:
        info.usable = False
        info.issues.append(f"too blurry (sharpness {info.sharpness:.1f} < {a_cfg['min_sharpness']})")
    if info.brightness < 0.04 or info.brightness > 0.97:
        info.usable = False
        info.issues.append("badly exposed (almost entirely black or white)")

    # --- product isolation & view type
    if msmall is not None:
        q = mask_quality(msmall)
        info.coverage = round(q["coverage"], 3)
        hard = msmall > 0.5
        ys, xs = np.where(hard)
        if len(xs) > 50:
            # Ignore thin supports (stands, poles, strings) when measuring the
            # product: keep rows that are a meaningful fraction of the widest row.
            row_w = hard.sum(axis=1)
            body = row_w > max(row_w.max() * 0.12, 3)
            rows = _main_body_rows(body, row_w, gap=max(2, int(sh * 0.012)))
            ys_b = rows
            xs_b = np.where(hard[rows].any(axis=0))[0]
            sx, sy = w / sw, h / sh
            info.bbox = (int(xs_b.min() * sx), int(ys_b.min() * sy),
                         int((xs_b.max() + 1) * sx), int((ys_b.max() + 1) * sy))
            edges = {"top": hard[0, :].mean(), "bottom": hard[-1, :].mean(),
                     "left": hard[:, 0].mean(), "right": hard[:, -1].mean()}
            info.borders = [k for k, v in edges.items() if v > 0.12]
            info.mask_ok = 0.03 < q["coverage"] < 0.85 and q["softness"] < 0.25
            bw, bh = info.bbox[2] - info.bbox[0], info.bbox[3] - info.bbox[1]
            is_detail = (len(info.borders) >= 2 or q["coverage"] > 0.62 or not info.mask_ok
                         or (bh > 0.985 * h and bw > 0.9 * w))
            info.kind = "detail" if is_detail else "full"
            # symmetry of silhouette (front/back views are symmetric)
            x0, y0 = int(xs_b.min()), int(ys_b.min())
            crop = hard[y0:ys_b.max() + 1, x0:xs_b.max() + 1].astype(np.uint8) * 255
            c = np.asarray(Image.fromarray(crop).resize((96, 96), Image.BILINEAR)) > 127
            inter = (c & c[:, ::-1]).sum()
            union = (c | c[:, ::-1]).sum() + 1
            info.symmetry = round(float(inter / union), 3)
            # interesting regions (in source pixels)
            if info.kind == "full":
                regs = _find_regions(small, msmall, (ys_b.max() - ys_b.min()),
                                     y_range=(ys_b.min(), ys_b.max()))
                info.regions = [Region(cx * sx, cy * sy, k * sx, s) for cx, cy, k, s in regs]
        else:
            info.mask_ok = False
            info.kind = "detail"
    else:
        info.kind = "detail" if info.coverage > 0.62 else "full"

    if info.kind == "detail" or not info.regions:
        # salient focus point for full-bleed framing: edge/colour energy centroid
        regs = _find_regions(small, np.ones_like(lum), min(sh, sw) * 0.75, max_n=1)
        if regs:
            info.focus = (regs[0][0] / sw, regs[0][1] / sh)
            info.focus_score = round(regs[0][3], 4)

    # detail density (texture/feature richness) on the product
    gy, gx = np.gradient(lum)
    gm = np.sqrt(gx ** 2 + gy ** 2)
    info.detail_density = round(float(gm[sel].mean() if sel is not None and sel.mean() > 0.01 else gm.mean()) * 100, 3)

    hs = look.product_hue(small, msmall)
    info.hue_sat = (round(hs[0], 4), round(hs[1], 4))
    info.product_lum = round(look.product_luminance(small, msmall), 4)
    return info, img, mask


def _detail_scores(infos: list[PhotoInfo]) -> None:
    """Rank close-up photos: sharp, feature-rich, with one strong focal feature."""
    det = [i for i in infos if i.usable and i.kind == "detail"]
    if not det:
        return
    smax = max(i.sharpness for i in det) or 1
    dmax = max(i.detail_density for i in det) or 1
    fmax = max(i.focus_score for i in det) or 1
    for i in det:
        i.detail_score = round(0.35 * min(1, i.sharpness / smax) + 0.35 * (i.detail_density / dmax)
                               + 0.30 * (i.focus_score / fmax), 4)


def _hero_scores(infos: list[PhotoInfo]) -> None:
    _detail_scores(infos)
    full = [i for i in infos if i.usable and i.kind == "full"]
    if not full:
        return
    smax = max(i.sharpness for i in full) or 1
    dmax = max(i.detail_density for i in full) or 1
    for i in full:
        x0, y0, x1, y1 = i.bbox
        bh = (y1 - y0) / i.height
        cx = ((x0 + x1) / 2) / i.width
        framing = max(0.0, 1 - abs(cx - 0.5) * 2.5) * min(1.0, bh / 0.6)
        clean = 0.0 if i.borders else 1.0
        i.hero_score = round(0.22 * min(1, i.sharpness / smax) + 0.28 * i.symmetry
                             + 0.25 * (i.detail_density / dmax) + 0.15 * framing + 0.10 * clean, 4)


def analyse_folder(folder: Path, cfg: Config) -> tuple[list[PhotoInfo], list[Prepared]]:
    a_cfg = cfg.get("analysis")
    photos = list_photos(folder, a_cfg["formats"])
    if not photos:
        raise InsufficientPhotos(
            [f"No photos found in {folder.name}/ (supported: {', '.join(a_cfg['formats'])})"],
            ["Add product photographs (JPG, JPEG, PNG or WEBP) to the folder."])

    infos, raw = [], {}
    for p in photos:
        try:
            info, img, mask = analyse_photo(p, cfg)
        except Exception as e:
            LOG.warning("  %s: could not be read (%s)", p.name, e)
            info = PhotoInfo(path=str(p), name=p.name, width=0, height=0, usable=False,
                             issues=[f"unreadable image file ({e})"])
            img = mask = None
        infos.append(info)
        raw[info.name] = (img, mask)
        LOG.info("  %-28s %-6s sharp=%-7.1f sym=%.2f detail=%.2f mask=%s%s",
                 info.name, info.kind, info.sharpness, info.symmetry, info.detail_density,
                 info.mask_source, "" if info.usable else "  REJECTED: " + "; ".join(info.issues))

    # duplicates: keep the sharper of near-identical photos
    usable = sorted([i for i in infos if i.usable], key=lambda i: -i.sharpness)
    kept: list[PhotoInfo] = []
    for i in usable:
        dup = next((k for k in kept if hamming(i.dhash, k.dhash) <= a_cfg["duplicate_distance"]), None)
        if dup:
            i.usable = False
            i.issues.append(f"near-duplicate of {dup.name}")
            LOG.info("  %s skipped: near-duplicate of %s", i.name, dup.name)
        else:
            kept.append(i)

    # A "full view" whose product is far smaller than in the other full views
    # is really a close-up of one part (a button, buckle or label isolated
    # against the product's own material). Treat it as a detail, framed on
    # that part.
    fulls = [i for i in kept if i.kind == "full"]
    if len(fulls) >= 3:
        for i in fulls:
            others = sorted(o.coverage for o in fulls if o is not i)
            ref = others[len(others) // 2]
            if ref > 0 and i.coverage < 0.25 * ref:
                x0, y0, x1, y1 = i.bbox
                i.kind = "detail"
                i.regions = []
                i.focus = (((x0 + x1) / 2) / i.width, ((y0 + y1) / 2) / i.height)
                i.focus_score = max(i.focus_score, 1.0)
                LOG.info("  %s reclassified as detail (isolated part is %.0f%% of a typical full view)",
                         i.name, 100 * i.coverage / ref)

    if kept and not any(i.mask_ok for i in kept):
        # No reliable product isolation at all (busy backgrounds, segmentation
        # disabled): fall back to full-bleed "photo mode" and classify views
        # from framing alone.
        LOG.info("  product isolation unreliable for every photo; using photo mode")
        for i in kept:
            i.kind = "detail" if (len(i.borders) >= 2 or i.coverage > 0.62) else "full"
            if not i.bbox[2]:
                i.bbox = (0, 0, i.width, i.height)

    _hero_scores(infos)
    usable = [i for i in infos if i.usable]
    if len(usable) > a_cfg["max_images"]:
        usable.sort(key=lambda i: -(i.hero_score or i.sharpness / 1000))
        for i in usable[a_cfg["max_images"]:]:
            i.usable = False
            i.issues.append("more photos than max_images; lower ranked")
        usable = usable[:a_cfg["max_images"]]

    _check_sufficiency(infos, usable, cfg)

    # --- prepare pixels: normalise to a common look
    tl = cfg.tpl.get("look")
    full = [i for i in usable if i.kind == "full"]
    hero = max(full, key=lambda i: i.hero_score) if full else usable[0]
    ref_lum = hero.product_lum if hero.product_lum > 0 else None
    prepared = []
    for i in usable:
        img, mask = raw[i.name]
        rgb = np.asarray(img, np.float32) / 255.0
        # A small matte (just a button/label) is not "product vs background":
        # the whole frame is product, so measure it as a whole.
        norm_mask = mask if (mask is not None and i.coverage >= 0.2) else None
        rgb = look.normalize_photo(rgb, norm_mask, ref_lum, tl)
        rgb = look.grade(rgb, tl)
        alpha = None
        if mask is not None and i.mask_ok:
            rgb, alpha = refine_alpha(rgb, mask)
            if i.kind == "full" and tl.get("remove_stand", True):
                alpha = _remove_stand(alpha, i.bbox)
        elif mask is not None:
            alpha = mask.astype(np.float32)
        prepared.append(Prepared(info=i, rgb=rgb, alpha=alpha))
    return infos, prepared


def _check_sufficiency(infos: list[PhotoInfo], usable: list[PhotoInfo], cfg: Config) -> None:
    a_cfg = cfg.get("analysis")
    reasons, advice = [], []
    if len(usable) < a_cfg["min_images"]:
        reasons.append(f"Only {len(usable)} usable photo(s); at least {a_cfg['min_images']} are needed "
                       f"for a {cfg.get('video.duration'):.0f}-second video without repeating shots.")
        for i in infos:
            if not i.usable:
                reasons.append(f"{i.name}: " + "; ".join(i.issues))
        advice.append("Add more photos from different angles (front, side, back) plus close-ups of details.")
    if a_cfg.get("require_full_view") and usable and not any(i.kind == "full" for i in usable):
        reasons.append("No photo shows the complete product: all usable photos are close-ups or the "
                       "product is cut off by the frame edges. The opening reveal and final hero shot "
                       "need at least one full-product photo.")
        advice.append("Add a photo with the whole product visible and some space around it.")
    if any("blurry" in " ".join(i.issues) for i in infos):
        advice.append("Re-shoot blurry photos: use more light, a tripod, or tap to focus on the product.")
    if any("resolution" in " ".join(i.issues) for i in infos):
        advice.append(f"Use original camera files (short side at least {a_cfg['min_short_side']}px), "
                      "not screenshots or messaging-app copies.")
    if reasons:
        raise InsufficientPhotos(reasons, advice)
