"""Cek keberadaan FFmpeg untuk pipeline."""
from __future__ import annotations

import shutil
from pathlib import Path

from .config import Config, ffmpeg_bin


def ensure_ffmpeg(cfg: Config) -> Path:
    """Validasi bahwa FFmpeg tersedia. Kalau tidak, lempar error dengan panduan setup."""
    ff = ffmpeg_bin(cfg)
    if ff.exists() or shutil.which("ffmpeg"):
        return ff
    raise FileNotFoundError(
        f"FFmpeg tidak ditemukan di {ff}. "
        "Jalankan `python setup.py` untuk mengunduh otomatis, "
        "atau pasang FFmpeg di PATH sistem."
    )
