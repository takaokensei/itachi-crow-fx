"""Starter repository smoke tests verifying config and package scaffolding."""

from __future__ import annotations

import tomllib
from pathlib import Path

import itachi_crow_fx


def test_package_version_defined() -> None:
    assert isinstance(itachi_crow_fx.__version__, str)
    assert len(itachi_crow_fx.__version__) > 0


def test_default_config_toml_is_valid(default_config_path: Path) -> None:
    assert default_config_path.is_file(), "config.toml must exist at repository root"
    data = tomllib.loads(default_config_path.read_text(encoding="utf-8"))
    for section in (
        "camera",
        "background",
        "perception",
        "gesture",
        "timeline",
        "swarm",
        "rendering",
        "vcam",
        "audio",
        "preview",
    ):
        assert section in data, f"Missing [{section}] section in config.toml"
    assert data["camera"]["width"] == 1280
    assert data["camera"]["height"] == 720
    assert data["timeline"]["vanish_total_s"] > 0
    assert data["swarm"]["crow_pool_size"] > 0
