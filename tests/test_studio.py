"""Fast tests using synthetic product photos (no model downloads needed)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from pvg.analysis import InsufficientPhotos, analyse_folder
from pvg.audio.music import choose_music, load_library
from pvg.config import ConfigError, load_config
from pvg.logs import setup_logging
from pvg.pipeline import fingerprint, process_product
from pvg.planner import plan
from pvg.watcher import needs_render

ROOT = Path(__file__).resolve().parents[1]


def _project(tmp: Path, **over) -> Path:
    """A throw-away copy of the project config/templates in tmp."""
    for d in ("config", "templates"):
        shutil.copytree(ROOT / d, tmp / d)
    (tmp / "assets" / "music").mkdir(parents=True)
    shutil.copy(ROOT / "assets/music/library.yaml", tmp / "assets/music/library.yaml")
    for d in ("input", "output", "logs"):
        (tmp / d).mkdir()
    return tmp


def _cfg(tmp: Path, **extra):
    over = {"analysis": {"segmentation": "classic", "min_short_side": 300},
            "video": {"width": 216, "height": 384, "duration": 16.0,
                      "encoder": {"preset": "ultrafast", "crf": 23}},
            "render": {"workers": 2}}
    for k, v in extra.items():
        over.setdefault(k, {}).update(v)
    cfg = load_config(tmp, overrides=over)
    setup_logging(cfg.logs_dir)
    return cfg


def _product_photo(path: Path, angle: int, size=(900, 1200), blur=0.0, detail=False):
    """A 'product' (rounded box with features) on a plain light backdrop."""
    w, h = size
    im = Image.new("RGB", size, (232, 230, 226))
    d = ImageDraw.Draw(im)
    if detail:
        d.rectangle([-50, -50, w + 50, h + 50], fill=(70, 80, 60))
        for k in range(12):
            d.line([0, 80 + k * 90, w, 120 + k * 90], fill=(130, 140, 110), width=6)
        d.ellipse([w * 0.3, h * 0.3, w * 0.6, h * 0.5], fill=(190, 190, 195))
    else:
        bw = int(w * (0.55 - 0.15 * (angle % 2)))
        x0, y0 = (w - bw) // 2, int(h * 0.12)
        d.rounded_rectangle([x0, y0, x0 + bw, int(h * 0.88)], radius=40, fill=(70, 80, 60))
        for k in range(5):
            y = y0 + 120 + k * 150
            d.line([x0 + 30, y, x0 + bw - 30, y + angle * 5], fill=(120, 130, 100), width=5)
        d.ellipse([x0 + bw * 0.3, y0 + 300, x0 + bw * 0.55, y0 + 420], fill=(200, 60, 50))
    rng = np.random.default_rng(angle)
    a = np.asarray(im, np.float32) + rng.normal(0, 3, (h, w, 3))
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    im.save(path, quality=92)


@pytest.fixture
def project(tmp_path):
    return _project(tmp_path)


def test_config_validation(project):
    cfg = _cfg(project)
    assert cfg.get("video.fps") == 30
    assert cfg.tpl.get("name")
    with pytest.raises(ConfigError):
        load_config(project, overrides={"music": {"mode": "spotify"}})
    with pytest.raises(ConfigError):
        load_config(project, overrides={"video": {"width": 1081}})


def test_insufficient_single_blurry_photo(project):
    cfg = _cfg(project)
    f = project / "input" / "p1"
    f.mkdir()
    _product_photo(f / "a.jpg", 0, blur=25)
    with pytest.raises(InsufficientPhotos) as e:
        analyse_folder(f, cfg)
    assert any("usable" in r for r in e.value.reasons)
    assert any("blurry" in r for r in e.value.reasons)


def test_no_photos(project):
    cfg = _cfg(project)
    f = project / "input" / "empty"
    f.mkdir()
    (f / "notes.txt").write_text("hi")
    with pytest.raises(InsufficientPhotos):
        analyse_folder(f, cfg)


def test_analysis_and_plan_timing(project):
    cfg = _cfg(project, video={"duration": 30.0})
    f = project / "input" / "p2"
    f.mkdir()
    for i in range(3):
        _product_photo(f / f"view{i}.jpg", i)
    _product_photo(f / "detail.png", 9, detail=True)
    infos, prepared = analyse_folder(f, cfg)
    kinds = {i.name: i.kind for i in infos}
    assert kinds["detail.png"] == "detail"
    assert sum(k == "full" for k in kinds.values()) == 3
    board = plan(prepared, cfg, seed=3)
    shots = board.shots
    assert shots[0].role == "reveal" and shots[-1].role == "hero"
    assert shots[0].photo == shots[-1].photo == board.hero
    assert shots[0].cut_in == 0 and abs(shots[-1].cut_out - 30.0) < 1e-6
    for a, b in zip(shots, shots[1:]):
        assert abs(a.cut_out - b.cut_in) < 1e-6           # contiguous edit
        assert a.trans_out["duration"] <= 0.8 * (a.cut_out - a.cut_in) + 1e-6
    assert abs(shots[1].cut_in - 5.0) < 1e-6              # opening ~0-5s
    assert abs(shots[-1].cut_in - 24.0) < 1e-6            # closing ~24-30s
    # deterministic
    again = plan(prepared, cfg, seed=3)
    assert [s.photo for s in again.shots] == [s.photo for s in shots]


def test_duplicates_are_skipped(project):
    cfg = _cfg(project)
    f = project / "input" / "dup"
    f.mkdir()
    _product_photo(f / "a.jpg", 0)
    shutil.copy(f / "a.jpg", f / "a_copy.jpg")
    _product_photo(f / "b.jpg", 1)
    infos, prepared = analyse_folder(f, cfg)
    assert len(prepared) == 2
    assert any("duplicate" in " ".join(i.issues) for i in infos)


def test_music_library_requires_licence(project):
    cfg = _cfg(project)
    lib = project / "assets/music"
    (lib / "song.wav").write_bytes(b"RIFF0000WAVE")
    (lib / "library.yaml").write_text(
        "tracks:\n  - file: song.wav\n    title: Song\n    commercial_use: false\n    license: x\n")
    tracks, warnings = load_library(cfg)
    assert tracks == []
    assert any("commercial_use" in w for w in warnings)
    choice = choose_music(cfg, seed=1, duration=30)
    assert choice.source == "generative"            # never the unlicensed file
    cfg2 = _cfg(project, music={"mode": "library"})
    assert choose_music(cfg2, 1, 30).source == "none"


def test_end_to_end_small(project):
    """Full pipeline at low resolution: render, music, mux, QC, publish."""
    cfg = _cfg(project)
    f = project / "input" / "demo"
    f.mkdir()
    for i in range(3):
        _product_photo(f / f"v{i}.jpg", i)
    res = process_product(f, cfg)
    assert res["status"] == "success", res
    out = project / "output" / "demo"
    assert (out / "demo.mp4").exists()
    assert (out / "poster.jpg").exists() and (out / "storyboard.jpg").exists()
    rep = json.loads((out / "report.json").read_text())
    assert all(c["ok"] for c in rep["qc"])
    assert rep["music"]["source"] == "generative"
    assert not needs_render(f, cfg, fingerprint(f, cfg))       # up to date now
    (f / "v3.jpg").write_bytes((f / "v0.jpg").read_bytes())
    assert needs_render(f, cfg, fingerprint(f, cfg))           # new photo -> re-render


def test_insufficient_writes_explanation(project):
    cfg = _cfg(project)
    f = project / "input" / "bad"
    f.mkdir()
    Image.new("RGB", (200, 200), "white").save(f / "tiny.jpg")
    res = process_product(f, cfg)
    assert res["status"] == "insufficient_photos"
    text = (project / "output" / "bad" / "FAILED.md").read_text()
    assert "resolution" in text and "How to fix" in text
    assert not (project / "output" / "bad" / "bad.mp4").exists()


def test_branding_end_card_and_intro(project):
    """Branding switched on from settings only: logo end card + intro clip."""
    import subprocess
    logo = project / "assets" / "branding"
    logo.mkdir(parents=True)
    Image.new("RGBA", (400, 120), (245, 245, 247, 255)).save(logo / "logo.png")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "color=c=gray:s=320x320:d=2:r=30", str(logo / "intro.mp4")], check=True)
    cfg = _cfg(project, video={"duration": 18.0}, branding={
        "enabled": True, "logo": "assets/branding/logo.png", "website": "example.com",
        "social_handles": {"instagram": "@brand"}, "intro": {"clip": "assets/branding/intro.mp4"},
        "outro": {"clip": None, "end_card": {"enabled": True, "duration": 2.5,
                                             "show_logo": True, "show_website": True,
                                             "show_handles": True, "text_color": "#F5F5F7"}}})
    f = project / "input" / "branded"
    f.mkdir()
    for i in range(3):
        _product_photo(f / f"v{i}.jpg", i)
    res = process_product(f, cfg)
    assert res["status"] == "success", res
    assert abs(res["storyboard"]["duration"] - 16.0) < 0.05     # 18s total - 2s intro
    qc = {c["check"]: c for c in res["qc"]}
    assert qc["duration"]["ok"] and qc["audio"]["ok"]


def test_contrast_backdrop_and_stand_removal():
    from pvg import look
    from pvg.analysis import _remove_stand
    tpl = load_config().tpl.get("look")
    assert look.choose_backdrop_mode(tpl, 0.04) == "light"     # olive / navy / black
    assert look.choose_backdrop_mode(tpl, 0.60) == "dark"      # white / cream
    assert look.mode_look(tpl, "light")["vignette"] < tpl["vignette"]
    # garment block with a thin central pole underneath
    a = np.zeros((400, 300), np.float32)
    a[40:300, 60:240] = 1
    a[300:400, 146:154] = 1
    out = _remove_stand(a, (60, 40, 240, 300))
    assert out[350:, 140:160].max() < 0.05
    assert out[100:250, 80:220].min() > 0.99
