"""Branding layer. Everything is driven by the `branding:` block in settings.yaml.

Disabled by default. When enabled it can add:
  * an end card (logo, website, social handles) fading in over the last seconds
  * intro / outro clips joined around the film
  * a forced backdrop colour (branding.colors.backdrop)
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .config import Config
from .logs import LOG
from .look import hex_to_rgb


def _font(cfg: Config, size: int) -> ImageFont.ImageFont:
    p = cfg.path("branding.fonts.primary")
    if p and p.exists():
        try:
            return ImageFont.truetype(str(p), size)
        except Exception as e:
            LOG.warning("branding font %s could not be loaded (%s); using default", p.name, e)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def end_card(cfg: Config, backdrop_mode: str = "dark") -> Image.Image | None:
    if not cfg.get("branding.enabled") or not cfg.get("branding.outro.end_card.enabled"):
        return None
    W, H = cfg.get("video.width"), cfg.get("video.height")
    ec = cfg.get("branding.outro.end_card")
    card = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(card)
    y = H * 0.42
    logo_path = cfg.path("branding.logo")
    if ec.get("show_logo", True) and logo_path:
        if logo_path.exists():
            logo = Image.open(logo_path).convert("RGBA")
            max_w, max_h = W * 0.46, H * 0.12
            s = min(max_w / logo.width, max_h / logo.height)
            logo = logo.resize((max(1, int(logo.width * s)), max(1, int(logo.height * s))), Image.LANCZOS)
            card.alpha_composite(logo, (int((W - logo.width) / 2), int(y - logo.height / 2)))
            y += logo.height / 2 + H * 0.04
        else:
            LOG.warning("branding.logo %s not found; end card without logo", logo_path)
    # text colour: explicit, else contrasting with the studio (dark ink on the light set)
    default_col = "#1D1D1F" if backdrop_mode == "light" else "#F5F5F7"
    col = tuple(int(c * 255) for c in hex_to_rgb(str(ec.get("text_color") or default_col)))
    lines = []
    if ec.get("show_website", True) and cfg.get("branding.website"):
        lines.append((str(cfg.get("branding.website")), 44))
    if ec.get("show_handles", True):
        handles = [h for h in (cfg.get("branding.social_handles") or {}).values() if h]
        if handles:
            lines.append(("   ".join(dict.fromkeys(handles)), 34))
    for text, size in lines:
        f = _font(cfg, max(8, round(size * W / 1080)))
        box = draw.textbbox((0, 0), text, font=f)
        while box[2] - box[0] > W * 0.86 and size > 10:   # never overflow the frame
            size -= 2
            f = _font(cfg, max(8, round(size * W / 1080)))
            box = draw.textbbox((0, 0), text, font=f)
        box = draw.textbbox((0, 0), text, font=f)
        tw = box[2] - box[0]
        draw.text(((W - tw) / 2, y), text, font=f, fill=col + (235,))
        y += (box[3] - box[1]) + H * 0.018
    if card.getbbox() is None:
        return None
    return card


def clip(cfg: Config, which: str) -> Path | None:
    if not cfg.get("branding.enabled"):
        return None
    p = cfg.path(f"branding.{which}.clip")
    if p is None:
        return None
    if not p.exists():
        LOG.warning("branding %s clip %s not found; skipping", which, p)
        return None
    return p
