"""Generate preview frame dari source video di posisi t detik,
dengan crop region overlay digambar pakai FFmpeg drawbox.

Return: path ke file JPEG di folder tmp.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from pipeline.config import Config, ffmpeg_bin


def make_preview(
    source: Path,
    timestamp: float,
    crop: dict | None,
    out_dir: Path,
    cfg: Config,
) -> Path | None:
    """Ambil 1 frame dari source di `timestamp`, apply crop overlay kalau ada.

    crop: {"x": int, "y": int, "w": int, "h": int} atau None.
    Hasil: out_dir/preview_<ts>.jpg
    """
    ff = ffmpeg_bin(cfg)
    ts = max(0.0, timestamp)
    safe_name = f"preview_{int(ts)}.jpg"
    out_path = out_dir / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    vf = []
    if crop and crop.get("w"):
        x, y = int(crop["x"]), int(crop["y"])
        w, h = int(crop["w"]), int(crop["h"])
        # Overlay box merah 3px di area crop, warna hijau kalau tidak ada crop
        vf.append(f"drawbox=x={x}:y={y}:w={w}:h={h}:color=red@0.8:t=3")
        vf.append("scale=480:-1")
    else:
        vf.append("scale=480:-1")

    vf_str = ",".join(vf)
    cmd = [
        str(ff),
        "-ss", str(ts),
        "-i", str(source),
        "-frames:v", "1",
        "-vf", vf_str,
        "-q:v", "3",
        "-y",
        str(out_path),
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True, text=True)
    except subprocess.CalledProcessError as e:
        return None

    return out_path if out_path.exists() else None
