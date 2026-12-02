"""Stage 1: Download video + heatmap + chapters + metadata via yt-dlp."""
from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import yt_dlp

from .config import Config, ffmpeg_bin

log = logging.getLogger(__name__)


def probe_info(url: str, cfg: Config | None = None) -> dict:
    """Ambil metadata tanpa download (heatmap, chapters, duration, dll)."""
    opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    if cfg is not None:
        opts["ffmpeg_location"] = str(ffmpeg_bin(cfg))
        opts["ffmpeg_args"] = ["-y"]
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def download(
    url: str,
    cfg: Config,
    out_dir: Path,
    video_id: str,
    progress=None,
) -> Path:
    """Download video 1080p ke out_dir/source.mp4, kembalikan path file.

    progress: callable (percent_str, downloaded, total, rate) bila perlu.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "source.mp4"

    fmt = cfg.get("download.format", "bestvideo[height<=1080]+bestaudio/best[height<=1080]")
    opts = {
        "format": fmt,
        "outtmpl": str(out_dir / "source.%(ext)s"),
        "merge_output_format": cfg.get("download.merge_format", "mp4"),
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": 3,
        # Jangan download ulang kalau sudah ada
        "overwrites": False,
        "ffmpeg_location": str(ffmpeg_bin(cfg)),
        "ffmpeg_args": ["-y"],
    }

    def hook(d: dict):
        if progress is None:
            return
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes", 0)
            rate = d.get("speed") or 0
            pct = (done / total * 100) if total else 0.0
            progress(pct, done, total, rate)

    opts["progress_hooks"] = [hook]

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloads = info.get("requested_downloads") or []
        if downloads:
            filepath = downloads[0].get("filepath")
            raw = Path(filepath) if filepath else out_dir / f"source.{downloads[0].get('ext', 'mp4')}"
        else:
            raw = out_dir / f"source.{info.get('ext', 'mp4')}"
        if raw.exists() and raw.suffix.lower() != ".mp4":
            ff = str(ffmpeg_bin(cfg))
            log.debug("Remux %s -> source.mp4", raw.name)
            subprocess.run(
                [ff, "-y", "-i", str(raw), "-c", "copy", str(target)],
                check=True,
                capture_output=True,
            )
            raw.unlink(missing_ok=True)
        elif raw.exists():
            target = raw

    log.info("Download selesai: %s", target)
    return target


def extract_metadata(info: dict, out_dir: Path, video_id: str) -> Path:
    """Simpan heatmap, chapters, dan metadata ringkas ke out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "video_id": video_id,
        "title": info.get("title"),
        "duration": info.get("duration"),
        "upload_date": info.get("upload_date"),
        "uploader": info.get("uploader"),
        "channel": (info.get("channel") or ""),
        "view_count": info.get("view_count"),
        "like_count": info.get("like_count"),
        "description": (info.get("description") or "")[:500],
        "is_live": info.get("is_live"),
        "was_live": info.get("was_live"),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    heatmap = info.get("heatmap") or []
    (out_dir / "heatmap.json").write_text(json.dumps(heatmap, indent=2), encoding="utf-8")

    chapters = info.get("chapters") or []
    (out_dir / "chapters.json").write_text(json.dumps(chapters, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info(
        "Metadata: %s | heatmap=%d marker, chapters=%d",
        meta["title"], len(heatmap), len(chapters),
    )
    return out_dir
