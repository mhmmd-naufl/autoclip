"""Load dan akses konfigurasi."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict:
    """Muat config.yaml. Path relatif diresolve terhadap root proyek."""
    p = Path(path) if path else ROOT / "config.yaml"
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Config:
    def __init__(self, data: dict, root: Path = ROOT):
        self._data = data
        self.root = root

    def get(self, dotted: str, default: Any = None) -> Any:
        """Ambil nilai nested via dotted key, mis. 'whisper.model'."""
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, dotted: str, default: str = "") -> Path:
        """Resolve path relatif terhadap root proyek."""
        raw = self.get(dotted, default)
        if not raw:
            return self.root
        p = Path(raw)
        return p if p.is_absolute() else self.root / p

    @property
    def data(self) -> dict:
        return self._data


def ffmpeg_bin(cfg: Config) -> Path:
    """Cari ffmpeg.exe: dari config, lalu PATH sistem."""
    bin_dir = cfg.path("ffmpeg.bin_dir")
    for name in ("ffmpeg", "ffmpeg.exe"):
        candidate = bin_dir / name
        if candidate.exists():
            return candidate
    return Path("ffmpeg")
