"""Storyboard planner: turns analysed photos + the template into a timed shot list.

Structure (from the template):
    opening  : reveal of the hero photo from darkness
    main     : full-product angles alternating with detail close-ups
    closing  : hero shot, slow settle, clean fade
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

from .analysis import Prepared, PhotoInfo
from .config import Config
from .logs import LOG


@dataclass
class Shot:
    index: int
    role: str                 # reveal | wide | macro | detail | hero
    photo: str
    cut_in: float             # editorial cut points (transition midpoints)
    cut_out: float
    start: float = 0.0        # first visible time (incl. incoming transition)
    end: float = 0.0          # last visible time (incl. outgoing transition)
    mode: str = "studio"      # studio (isolated product on backdrop) | bleed (full photo)
    scale: float = 1.0        # source px -> output px at zoom 1.0
    anchor_src: tuple = (0.0, 0.0)
    anchor_out: tuple = (0.0, 0.0)
    move: dict = field(default_factory=dict)
    trans_in: dict | None = None
    trans_out: dict | None = None
    effects: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Storyboard:
    shots: list
    duration: float
    mode: str
    hero: str
    backdrop: str
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"duration": self.duration, "mode": self.mode, "hero": self.hero,
                "backdrop": self.backdrop, "notes": self.notes,
                "shots": [s.to_dict() for s in self.shots]}


def _product_framing(info: PhotoInfo, W: int, H: int, fr: dict, height_frac: float):
    x0, y0, x1, y1 = info.bbox
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    top = H * fr["safe_top"]
    safe_h = H * (1 - fr["safe_top"] - fr["safe_bottom"])
    k = min(height_frac * safe_h / bh, fr["product_max_width"] * W / bw, fr["max_upscale"] / 1.1)
    return k, ((x0 + x1) / 2, (y0 + y1) / 2), (W / 2, top + safe_h / 2)


def _bleed_framing(info: PhotoInfo, W: int, H: int):
    k = max(W / info.width, H / info.height)
    return k, (info.focus[0] * info.width, info.focus[1] * info.height), (W / 2, H / 2)


def _macro_framing(info: PhotoInfo, region, W: int, H: int, fr: dict, zmax: float):
    k = min(fr["detail_fill"] * W / region.size, fr["max_upscale"] / zmax)
    return k, (region.cx, region.cy), (W / 2, H * 0.46)


def plan(prepared: list[Prepared], cfg: Config, seed: int, total: float | None = None) -> Storyboard:
    tpl = cfg.tpl
    W, H = cfg.get("video.width"), cfg.get("video.height")
    total = total or float(cfg.get("video.duration"))
    st, tr, cam, fr = tpl.get("structure"), tpl.get("transitions"), tpl.get("camera"), tpl.get("framing")
    infos = [p.info for p in prepared]
    notes: list[str] = []

    full = sorted([i for i in infos if i.kind == "full"], key=lambda i: -i.hero_score)
    details = sorted([i for i in infos if i.kind == "detail"], key=lambda i: -i.detail_score)
    if not full:  # require_full_view disabled and no full shot: best photo becomes hero
        full = [max(infos, key=lambda i: i.sharpness)]
        details = [i for i in details if i is not full[0]]
    hero = full[0]
    studio = all(i.mask_ok for i in full)
    mode = "studio" if studio else "bleed"
    if not studio:
        notes.append("Product isolation was not reliable for every angle; using full-photo mode.")

    zmax_close = max(max(m["zoom"]) for m in cam["close_moves"])

    def wide_framing(i: PhotoInfo, frac=None):
        if mode == "studio":
            return _product_framing(i, W, H, fr, frac or fr["product_height"])
        return _bleed_framing(i, W, H)

    def macro_for(i: PhotoInfo):
        if not i.regions:
            return None
        k_wide = wide_framing(i)[0]
        for r in i.regions[:2]:
            k, a_src, a_out = _macro_framing(i, r, W, H, fr, zmax_close)
            if k / k_wide >= fr["min_detail_gain"]:
                return r, k, a_src, a_out
        return None

    # ---- assemble main sequence
    #   order "alternate": [best close] + (wide, its close)*
    #   order "turn":      the other angles first, as a slow turn around the
    #                      product (front -> side -> back, the e-commerce
    #                      ghost-mannequin / 360 convention), then the details
    #                      with any remaining angles woven between them.
    seq: list[tuple] = []          # (role, info, extra)
    used_macros = set()
    order = st["main"].get("order", "alternate")
    others = full[1:]
    pending_details = list(details)
    if order == "turn":
        n_turn = int(st["main"].get("turn_views", 2))
        for w in others[:n_turn]:
            seq.append(("wide", w, None))
        others = others[n_turn:]
    if pending_details:
        seq.append(("detail", pending_details.pop(0), None))
    elif (m := macro_for(hero)):
        seq.append(("macro", hero, m))
        used_macros.add(hero.name)
    if order == "turn" and pending_details:
        # two close-ups in a row read as one continuous "closer look"
        seq.append(("detail", pending_details.pop(0), None))
    for w in others:
        seq.append(("wide", w, None))
        if pending_details:
            seq.append(("detail", pending_details.pop(0), None))
        elif w.name not in used_macros and (m := macro_for(w)):
            seq.append(("macro", w, m))
            used_macros.add(w.name)
    for d in pending_details:
        seq.append(("detail", d, None))
    if hero.name not in used_macros and (m := macro_for(hero)):
        seq.append(("macro", hero, m))
        used_macros.add(hero.name)

    o_dur, c_dur = st["opening"]["duration"], st["closing"]["duration"]
    main_dur = total - o_dur - c_dur
    ms = st["main"]
    wts = {"wide": ms["wide_weight"], "macro": ms["close_weight"], "detail": ms["close_weight"]}

    # trim if too many shots for the time available (lowest priority first)
    def avg_len(s):
        return main_dur / max(1, len(s))
    max_details = ms.get("max_details_total", 99)
    while len(seq) > 1 and (avg_len(seq) < ms["min_shot"]
                            or sum(1 for r in seq if r[0] != "wide") > max_details):
        # drop the last macro, then the last detail, then the last wide
        for role in ("macro", "detail", "wide"):
            idx = [n for n, r in enumerate(seq) if r[0] == role]
            if idx:
                seq.pop(idx[-1])
                break
    # pad if too few shots (shots would be too long): add second-region macros
    if avg_len(seq) > ms["max_shot"]:
        for i in full:
            if avg_len(seq) <= ms["max_shot"]:
                break
            if len(i.regions) > 1:
                k_wide = wide_framing(i)[0]
                for r in i.regions[1:3]:
                    k, a_src, a_out = _macro_framing(i, r, W, H, fr, zmax_close)
                    if k / k_wide >= fr["min_detail_gain"] and avg_len(seq) > ms["max_shot"]:
                        seq.append(("macro", i, (r, k, a_src, a_out)))
    if not seq:
        # Only one usable view: let the opening and closing breathe around a
        # single slow wide shot of the hero.
        seq.append(("wide", hero, None))
        notes.append("Only one angle available; presentation relies on camera movement.")
    if avg_len(seq) > ms["max_shot"]:
        notes.append(f"Few distinct shots available; main shots average {avg_len(seq):.1f}s.")

    # ---- timing: cut points
    weights = [wts[r[0]] for r in seq]
    unit = main_dur / sum(weights)
    cuts = [0.0, o_dur]
    for wgt in weights:
        cuts.append(cuts[-1] + wgt * unit)
    cuts[-1] = total - c_dur
    cuts.append(total)

    # ---- build shots
    roles = ["reveal"] + [r[0] for r in seq] + ["hero"]
    shots: list[Shot] = []
    wide_moves, close_moves = cam["wide_moves"], cam["close_moves"]
    wi, ci = seed % len(wide_moves), seed % len(close_moves)
    for n, role in enumerate(roles):
        if role == "reveal":
            info, extra = hero, None
            k, a_src, a_out = wide_framing(hero)
            move = dict(cam["reveal"])
        elif role == "hero":
            info, extra = hero, None
            k, a_src, a_out = wide_framing(hero, fr["hero_product_height"])
            move = dict(cam["hero"])
        else:
            _, info, extra = seq[n - 1]
            if role == "wide":
                k, a_src, a_out = wide_framing(info)
                move = dict(wide_moves[wi % len(wide_moves)])
                wi += 1
            elif role == "macro":
                _, k, a_src, a_out = extra
                move = dict(close_moves[ci % len(close_moves)])
                ci += 1
            else:  # detail photo, always full-bleed, framed a little tighter
                k, a_src, a_out = _bleed_framing(info, W, H)
                k = min(k * fr.get("detail_photo_zoom", 1.0), fr["max_upscale"] / zmax_close)
                move = dict(close_moves[ci % len(close_moves)])
                ci += 1
        shot_mode = "bleed" if (role == "detail" or mode == "bleed") else "studio"
        shots.append(Shot(index=n, role=role, photo=info.name, cut_in=round(cuts[n], 4),
                          cut_out=round(cuts[n + 1], 4), mode=shot_mode, scale=float(k),
                          anchor_src=tuple(map(float, a_src)), anchor_out=tuple(map(float, a_out)),
                          move=move))

    # ---- transitions between consecutive shots
    def close(r):
        return r in ("macro", "detail")
    for a, b in zip(shots, shots[1:]):
        if a.role == "reveal":
            t = dict(tr["into_main"])
        elif b.role == "hero":
            t = dict(tr["into_closing"])
        elif not close(a.role) and close(b.role):
            t = dict(tr["wide_to_close"])
        elif close(a.role) and not close(b.role):
            t = dict(tr["close_to_wide"])
        else:
            t = dict(tr["same_kind"])
        # a transition never takes more than 40% of either shot
        lim = 0.8 * min(a.cut_out - a.cut_in, b.cut_out - b.cut_in)
        t["duration"] = round(min(t["duration"], lim), 4)
        a.trans_out = b.trans_in = t
    for s in shots:
        s.start = max(0.0, s.cut_in - (s.trans_in["duration"] / 2 if s.trans_in else 0))
        s.end = min(total, s.cut_out + (s.trans_out["duration"] / 2 if s.trans_out else 0))

    lk = tpl.get("look")
    shots[0].effects = {"fade_in": tr["fade_in"], "rack_focus": lk["rack_focus"],
                        "sweep": lk["light_sweep"]["reveal"]}
    shots[-1].effects = {"fade_out": tr["fade_out"], "sweep": lk["light_sweep"]["hero"],
                         "hold": cam["hero"].get("hold", 0)}

    LOG.info("Storyboard (%s mode, hero=%s):", mode, hero.name)
    for s in shots:
        LOG.info("  %2d %-7s %-24s %5.2f-%5.2fs  %-12s %s", s.index, s.role, s.photo, s.cut_in, s.cut_out,
                 s.move.get("name", s.role), (s.trans_out or {}).get("type", "end"))
    return Storyboard(shots=shots, duration=total, mode=mode, hero=hero.name, backdrop="", notes=notes)
