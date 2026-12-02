"""Entry point TUI: jalankan pipeline penuh via rich console.

Usage:
  python -m pipeline.run <youtube_url> [--streamer windah_basudara] [--preset live_game]
                         [--mode both|gameplay_only|facecam_only]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import os
from pathlib import Path

# Windows legacy console: paksa UTF-8 supaya rich tidak crash saat nulis
# karakter non-ASCII (spinner, box-drawing).
if os.name == "nt":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, OSError):
            pass

from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from .config import Config, ffmpeg_bin, load_config
from . import download, transcribe, select_clips, cut_clips, captions, summary
from . import llm_hooks

log = logging.getLogger("autoclip")
console = Console()


def load_preset(cfg: Config, streamer: str, preset_name: str) -> dict:
    """Muat preset crop dari presets/{streamer}.yaml, fallback ke global."""
    import yaml

    preset_dir = cfg.path("presets.dir")
    order = [preset_dir / f"{streamer}.yaml", preset_dir / "global.yaml"]
    for f in order:
        if f.exists():
            data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            if preset_name in data:
                return data[preset_name]
    raise SystemExit(f"Preset '{preset_name}' tidak ditemukan di {preset_dir}")


def progress_stage(stage_name: str, total: float = 1.0):
    """Kembalikan progress bar rich untuk satu stage."""
    p = Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
    )
    task = p.add_task(stage_name, total=total)
    return p, task


def run(url: str, cfg: Config, streamer: str, preset_name: str, mode: str) -> None:
    from rich.status import Status

    # 0. Check ffmpeg
    ff = ffmpeg_bin(cfg)
    if not ff.exists():
        console.print(
            Panel(
                "[red]FFmpeg tidak ditemukan.[/]\n"
                f"Cari di: {cfg.path('ffmpeg.bin_dir')} atau PATH sistem.\n"
                "Jalankan: python setup.py",
                title="Setup",
            )
        )
        sys.exit(1)

    # 1. Probe metadata
    with Status("[bold]Ambil metadata & heatmap...[/bold]"):
        info = download.probe_info(url, cfg)
    vid = info.get("id") or "unknown"
    out_dir = cfg.path("download.output_dir") / vid
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "video_id": vid,
        "title": info.get("title"),
        "duration": info.get("duration"),
        "channel": info.get("channel") or info.get("uploader"),
    }
    console.print(
        Panel(
            f"[bold]{meta['title']}[/bold]\n"
            f"Channel: {meta['channel']} | Durasi: {meta['duration']}s | ID: {vid}",
            title="Source Video",
        )
    )

    # Simpan heatmap & chapters dari probe
    download.extract_metadata(info, out_dir, vid)
    heatmap = info.get("heatmap") or []
    if not heatmap:
        console.print("[yellow]Perhatian: heatmap kosong. Klip akan diambil dari jeda bicara saja.[/yellow]")

    # 2. Download video
    p_dl, t_dl = progress_stage("Download video")
    with p_dl:
        def on_dl(pct, done, total, rate):
            p_dl.update(t_dl, total=max(total, 1), completed=done,
                        description=f"Download {pct:.1f}% ({rate/1024/1024:.1f} MB/s)" if rate else f"Download {pct:.1f}%")
        source = download.download(url, cfg, out_dir, vid, progress=on_dl)
    console.print(f"[green]Video: {source.name}[/green]")

    # 3. Transcribe
    p_tr, t_tr = progress_stage("Transkripsi (Whisper)")
    with p_tr:
        def on_tr(pct, cur, total, _r):
            p_tr.update(t_tr, total=max(total, 1), completed=cur, description=f"Transkripsi {pct:.1f}%")
        transcript = transcribe.transcribe(source, out_dir, cfg, progress=on_tr)
    console.print(f"[green]Transkripsi: {len(transcript['words'])} kata[/green]")

    # 4. Pilih klip
    if not transcript.get("words"):
        console.print(
            "[yellow]Transkripsi kosong (VAD tidak deteksi suara).[/yellow]\n"
            "Melanjutkan dengan heatmap saja, tanpa snap ke jeda bicara."
        )
        with Status("[bold]Analisa heatmap...[/bold]"):
            clips = select_clips.select_clips(heatmap, {}, cfg)
    else:
        with Status("[bold]Analisa heatmap & jeda bicara...[/bold]"):
            clips = select_clips.select_clips(heatmap, transcript, cfg)
    select_clips.save_clips(clips, out_dir)
    if not clips:
        console.print("[red]Tidak ada klip yang lolos filter.[/red]")
        return

    tbl = Table(title=f"Klip terpilih ({len(clips)})")
    tbl.add_column("#", justify="right")
    tbl.add_column("Start")
    tbl.add_column("End")
    tbl.add_column("Durasi", justify="right")
    tbl.add_column("Skor", justify="right")
    def _hms(sec: float) -> str:
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        s = int(sec % 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    for c in clips:
        tbl.add_row(str(c["id"]), _hms(c["start"]), _hms(c["end"]), f"{c['duration']:.0f}s", f"{c['heatmap_score']:.2f}")
    console.print(tbl)

    # 5. Crop
    preset = load_preset(cfg, streamer, preset_name)
    if mode in ("both", "facecam_only") and not preset.get("facecam", {}).get("x"):
        console.print(
            Panel(
                "[yellow]Preset facecam belum di-set.[/]\n"
                f"Edit {cfg.path('presets.dir') / f'{streamer}.yaml'} lalu ulangi.",
                title="Preset",
            )
        )
        mode = "gameplay_only"
        console.print("Melanjutkan dengan [bold]gameplay_only[/bold].")

    p_cp, t_cp = progress_stage(f"Crop {len(clips)} klip")
    with p_cp:
        results = []
        for i, clip in enumerate(clips):
            p_cp.update(t_cp, total=len(clips), completed=i + 1, description=f"Proses clip {i+1}/{len(clips)}")
            cdir = out_dir / "clips" / f"clip_{clip['id']:02d}"
            cdir.mkdir(parents=True, exist_ok=True)

            src_clip = cdir / "source.mp4"
            cut_clips.cut_source_clip(source, clip, src_clip, cfg)

            files = {}
            if cfg.get("export.keep_source", True):
                files["source"] = str(src_clip.relative_to(out_dir))
            if mode in ("both", "gameplay_only"):
                gp = cdir / "gameplay.mp4"
                cut_clips.crop_from_clip(src_clip, preset["gameplay"], gp, cfg)
                files["gameplay"] = str(gp.relative_to(out_dir))
            if mode in ("both", "facecam_only"):
                fc = cdir / "facecam.mp4"
                cut_clips.crop_from_clip(src_clip, preset["facecam"], fc, cfg)
                files["facecam"] = str(fc.relative_to(out_dir))

            srt_path = cdir / f"clip_{clip['id']:02d}.srt"
            captions.write_srt(transcript, clip, srt_path)
            files["caption"] = str(srt_path.relative_to(out_dir))

            sync = {
                "clip_id": f"clip_{clip['id']:02d}",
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
            results.append({"id": f"clip_{clip['id']:02d}", "files": files, "sync": sync})

    # 5.5 LLM hook detection + viral scoring (optional, via config llm.provider)
    llm_meta = {}
    hooks = []
    llm_provider = cfg.get("llm.provider", "") or ""
    if llm_provider and transcript.get("words"):
        try:
            with Status("[bold]Analisa viral moment (LLM)...[/bold]"):
                hooks = llm_hooks.detect_hooks(transcript, heatmap, meta, clips, cfg)
            if hooks:
                llm_hooks.save_hooks(hooks, out_dir)
                console.print(f"[green]LLM: {len(hooks)} momen viral terdeteksi[/green]")
        except Exception as e:
            console.print(f"[yellow]LLM hook detection gagal ({e}). Lanjut tanpa viral score.[/yellow]")
            hooks = []

    # 5.6 LLM metadata (hashtag + thumbnail caption + alt hook)
    if llm_provider and clips:
        try:
            with Status("[bold]Generate metadata viral (LLM)...[/bold]"):
                llm_meta = llm_hooks.generate_meta(clips, meta, cfg, hooks)
            if llm_meta:
                llm_hooks.save_meta(llm_meta, out_dir)
                console.print(f"[green]LLM: {len(llm_meta)} clip metadata di-generate[/green]")
        except Exception as e:
            console.print(f"[yellow]LLM meta generation gagal ({e}). Lanjut tanpa metadata viral.[/yellow]")
            llm_meta = {}

    # 6. Summary
    sp = summary.write_summary(out_dir, meta, clips, results, llm_hooks=hooks, llm_meta=llm_meta)

    console.print(
        Panel(
            f"[bold green]Selesai.[/]\n"
            f"{len(results)} klip di {out_dir}\n"
            f"Ringkasan: {sp}\n"
            + (f"Viral hooks: {len(hooks)} | LLM meta: {len(llm_meta)} klip" if llm_provider else "LLM: skip (tidak di-set di config)"),
            title="Done",
        )
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Smart Auto-Clipper")
    ap.add_argument("url", help="URL YouTube")
    ap.add_argument("--streamer", default="windah_basudara", help="Nama streamer untuk preset")
    ap.add_argument("--preset", default="live_game", help="Nama preset (live_game, podcast, dll)")
    ap.add_argument("--mode", default="both", choices=["both", "gameplay_only", "facecam_only"],
                    help="Mode export crop")
    ap.add_argument("--whisper-model", default=None,
                    help="Override model Whisper (tiny/base/small/medium/large). Default dari config.yaml.")
    ap.add_argument("--provider", default=None,
                    choices=["local", "groq", "openai", "9router"],
                    help="Provider transkripsi: local (faster-whisper CPU) | groq | openai | 9router. Default dari config.yaml.")
    ap.add_argument("--llm", default=None, choices=["9router", "groq", "openai", ""],
                    help="Provider LLM untuk hook detection + meta (9router/groq/openai, atau '' untuk skip). Default dari config.")
    ap.add_argument("-v", "--verbose", action="store_true", help="Log detail")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    cfg = Config(load_config())
    if args.whisper_model:
        cfg.data.setdefault("whisper", {})["model"] = args.whisper_model
        log.info("Whisper model di-override ke '%s'", args.whisper_model)
    if args.provider:
        cfg.data.setdefault("transcribe", {})["provider"] = args.provider
        log.info("Transkripsi provider di-override ke '%s'", args.provider)
    if args.llm is not None:
        if args.llm == "":
            cfg.data.setdefault("llm", {})["provider"] = ""
        else:
            cfg.data.setdefault("llm", {})["provider"] = args.llm
        log.info("LLM provider di-override ke '%s'", args.llm)
    run(args.url, cfg, args.streamer, args.preset, args.mode)


if __name__ == "__main__":
    main()
