"""Stage 4: Potong source clip + crop gameplay & facecam via FFmpeg."""
from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

from .config import Config, ffmpeg_bin

log = logging.getLogger(__name__)


def _run_ff(cmd: list[str]) -> None:
    log.debug("FFmpeg: %s", " ".join(cmd))
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def crop_filter(x: int, y: int, w: int, h: int) -> str:
    """FFmpeg crop filter: crop=w:h:x:y."""
    return f"crop={w}:{h}:{x}:{y}"


def cut_source_clip(source: Path, clip: dict, out: Path, cfg: Config) -> Path:
    """Potong durasi clip dari source.mp4 ke out.

    Input di-seek dulu (cepat), lalu output di-seek ulang supaya frame
    pertama pas di `start`. Stream-copy sering meleset ke keyframe, jadi
    langsung transcode.
    """
    ff = str(ffmpeg_bin(cfg))
    s = clip["start"]
    e = clip["end"]
    dur = e - s
    cmd = [
        ff, "-y",
        "-ss", f"{s:.3f}", "-i", str(source),
        "-t", f"{dur:.3f}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(out),
    ]
    _run_ff(cmd)
    return out


def crop_from_clip(
    source_clip: Path,
    preset: dict,
    out: Path,
    cfg: Config,
) -> Path:
    """Crop satu area dari source clip ke out.

    preset = {"x":.., "y":.., "w":.., "h":..}
    Output dipadatkan ke 1080x1920 (9:16) kalau area bukan 9:16.
    """
    ff = str(ffmpeg_bin(cfg))
    area = preset
    vf = crop_filter(int(area["x"]), int(area["y"]), int(area["w"]), int(area["h"]))
    # Scale ke 9:16 dengan maintain aspect, pad kalau perlu
    vf += ",scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black"
    cmd = [
        ff, "-y", "-i", str(source_clip),
        "-vf", vf,
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-c:a", "copy",
        str(out),
    ]
    _run_ff(cmd)
    return out


def process_clips(
    source: Path,
    clips: list[dict],
    preset: dict,
    out_dir: Path,
    cfg: Config,
    export_mode: str = "both",
) -> list[dict]:
    """Potong semua clip, crop gameplay + facecam, generate SRT + sync.json.

    export_mode: "both" | "gameplay_only" | "facecam_only"
    Kembalikan list hasil: [{id, files: {...}, sync: {...}}]
    """
    results = []
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    for clip in clips:
        cid = f"clip_{clip['id']:02d}"
        cdir = clips_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)

        files: dict[str, str] = {}

        # 1. Potong source
        src_clip = cdir / "source.mp4"
        cut_source_clip(source, clip, src_clip, cfg)
        if cfg.get("export.keep_source", True):
            files["source"] = str(src_clip.relative_to(out_dir))

        # 2. Crop sesuai mode
        if export_mode in ("both", "gameplay_only"):
            gp = cdir / "gameplay.mp4"
            crop_from_clip(src_clip, preset["gameplay"], gp, cfg)
            files["gameplay"] = str(gp.relative_to(out_dir))

        if export_mode in ("both", "facecam_only"):
            fc = cdir / "facecam.mp4"
            crop_from_clip(src_clip, preset["facecam"], fc, cfg)
            files["facecam"] = str(fc.relative_to(out_dir))

        # 3. Caption SRT (dari transcript yang sudah dipotong di range clip)
        srt_path = cdir / f"{cid}.srt"
        # Dipanggil oleh run.py setelah transcribe tersedia
        files["caption"] = str(srt_path.relative_to(out_dir))

        # 4. sync.json
        sync = {
            "clip_id": cid,
            "source_start": clip["start"],
            "source_end": clip["end"],
            "clip_duration": clip["duration"],
            "heatmap_score": clip.get("heatmap_score"),
            "files": files,
            "capcut_instruction": (
                "Letakkan semua video mulai dari 00:00 di timeline. "
                "Jangan geser salah satu; caption mulai di 00:00 klip."
            ),
        }
        (cdir / "sync.json").write_text(json.dumps(sync, indent=2, ensure_ascii=False), encoding="utf-8")

        results.append({"id": cid, "files": files, "sync": sync})
        log.info("%s selesai: %s", cid, list(files.keys()))

    return results
