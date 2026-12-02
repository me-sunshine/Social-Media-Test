"""Configuration loading: settings.yaml + the selected creative template."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml


class ConfigError(Exception):
    pass


def find_project_root(start: Path | None = None) -> Path:
    """Locate the project root (the folder that contains config/settings.yaml).

    Order: $PVG_HOME, then the current directory and its parents, then the
    folder this package was installed from.
    """
    env = os.environ.get("PVG_HOME")
    if env:
        p = Path(env).expanduser().resolve()
        if (p / "config" / "settings.yaml").exists():
            return p
        raise ConfigError(f"PVG_HOME={env} does not contain config/settings.yaml")
    here = (start or Path.cwd()).resolve()
    for p in [here, *here.parents]:
        if (p / "config" / "settings.yaml").exists():
            return p
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "config" / "settings.yaml").exists():
        return pkg_root
    raise ConfigError(
        "Could not find config/settings.yaml. Run commands from the project folder "
        "or set PVG_HOME to it."
    )


class Config:
    """Thin wrapper around nested dicts with dotted access: cfg.get('video.fps')."""

    def __init__(self, data: dict, root: Path):
        self.data = data
        self.root = root

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted: str) -> Any:
        v = self.get(dotted, _MISSING)
        if v is _MISSING:
            raise ConfigError(f"Missing required setting: {dotted}")
        return v

    def path(self, dotted: str) -> Path | None:
        v = self.get(dotted)
        if v in (None, ""):
            return None
        p = Path(str(v)).expanduser()
        return p if p.is_absolute() else (self.root / p)

    @property
    def tpl(self) -> "Config":
        return Config(self.data["template_data"], self.root)

    @property
    def input_dir(self) -> Path:
        return self.path("paths.input")

    @property
    def output_dir(self) -> Path:
        return self.path("paths.output")

    @property
    def logs_dir(self) -> Path:
        return self.path("paths.logs")


_MISSING = object()


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(root: Path | None = None, settings_file: Path | None = None,
                overrides: dict | None = None) -> Config:
    root = root or find_project_root()
    settings_file = settings_file or (root / "config" / "settings.yaml")
    try:
        data = yaml.safe_load(settings_file.read_text()) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"settings.yaml is not valid YAML: {e}") from e
    data = _deep_merge(data, overrides or {})

    tpl_name = data.get("template", "cinematic")
    tpl_dir = root / data.get("paths", {}).get("templates", "templates")
    tpl_file = tpl_dir / f"{tpl_name}.yaml"
    if not tpl_file.exists():
        raise ConfigError(f"Template '{tpl_name}' not found at {tpl_file}")
    try:
        data["template_data"] = yaml.safe_load(tpl_file.read_text()) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"{tpl_file.name} is not valid YAML: {e}") from e

    cfg = Config(data, root)
    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    w, h = cfg.require("video.width"), cfg.require("video.height")
    if w % 2 or h % 2:
        raise ConfigError("video.width and video.height must be even numbers")
    if cfg.require("video.fps") <= 0 or cfg.require("video.duration") <= 0:
        raise ConfigError("video.fps and video.duration must be positive")
    if cfg.get("music.mode") not in ("auto", "library", "generative", "none"):
        raise ConfigError("music.mode must be one of: auto, library, generative, none")
    if cfg.get("analysis.segmentation") not in ("auto", "rembg", "classic", "none"):
        raise ConfigError("analysis.segmentation must be one of: auto, rembg, classic, none")
    t = cfg.tpl
    o, c = t.require("structure.opening.duration"), t.require("structure.closing.duration")
    if o + c >= cfg.require("video.duration") - 4:
        raise ConfigError("Template opening + closing leave no time for the main section")
