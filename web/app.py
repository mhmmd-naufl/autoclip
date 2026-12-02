"""Web UI: AutoCLip dashboard via Streamlit.

Jalankan:
    venv/Scripts/streamlit.exe run web/app.py

Arsitektur:
- Setiap stage dijalankan SATU stage per st.rerun()
- State disimpan di st.session_state (survive rerun)
- Resume otomatis: stage yang sudah selesai (file ada di disk) di-skip
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import streamlit as st
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("autoclip-web")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import download, transcribe, select_clips, cut_clips, captions, summary  # noqa: E402
from pipeline import llm_hooks as _llm_hooks  # noqa: E402
from pipeline.config import Config, load_config  # noqa: E402
from web.preview import make_preview  # noqa: E402


# ── Pipeline keys yang boleh di-write ke session_state ──────────────────────
PIPELINE_KEYS = frozenset({
    "url", "streamer", "preset_name", "whisper_model", "mode",
    "out_dir", "vid", "source", "meta", "heatmap", "transcript",
    "clips", "crop_results", "mode_fallback", "no_transcript",
    "llm_hooks", "llm_meta", "llm_enabled",
    "started_at", "finished_at", "preset",
})


def _list_presets(cfg: Config) -> list[tuple[str, str, str]]:
    preset_dir = cfg.path("presets.dir")
    out: list[tuple[str, str, str]] = []
    for f in sorted(preset_dir.glob("*.yaml")) + sorted(preset_dir.glob("*.yml")):
        data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        streamer = f.stem
        for preset_name in data:
            out.append((f"{streamer} / {preset_name}", streamer, preset_name))
    return out


def _hms(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _file_size_mb(p: Path) -> str:
    if not p.exists():
        return "—"
    return f"{p.stat().st_size / 1024 / 1024:.1f} MB"


def _elapsed_label(start: float) -> str:
    sec = time.time() - start
    m, s = divmod(int(sec), 60)
    h, mi = divmod(m, 60)
    if h:
        return f"{h:02d}:{mi:02d}:{s:02d}"
    return f"{mi:02d}:{s:02d}"


# ── State init ────────────────────────────────────────────────────────────────
DEFAULT_STATE: dict[str, Any] = {
    "url": "",
    "streamer": "windah_basudara",
    "preset_name": "live_game",
    "whisper_model": "small",
    "provider": "9router",
    "mode": "both",
    "out_dir": None,
    "vid": None,
    "source": None,
    "meta": {},
    "heatmap": [],
    "transcript": None,
    "clips": None,
    "crop_results": None,
    "mode_fallback": False,
    "no_transcript": False,
    "preset": {},
    "llm_hooks": None,
    "llm_meta": None,
    "llm_enabled": False,
    "started_at": 0.0,
    "finished_at": 0.0,
}

for k, v in DEFAULT_STATE.items():
    if k not in st.session_state:
        st.session_state[k] = v

for s in range(6):
    for field in ("status", "progress", "result", "extra"):
        key = f"stage_{s}_{field}"
        if key not in st.session_state:
            st.session_state[key] = "" if field == "status" else (0.0 if field == "progress" else None)


def _set_stage(stage: int, status: str, progress: float = 0.0, extra: str = "", result: dict | None = None):
    """Set stage state ke session_state (hanya kunci pipeline)."""
    st.session_state[f"stage_{stage}_status"] = status
    st.session_state[f"stage_{stage}_progress"] = progress
    if extra:
        st.session_state[f"stage_{stage}_extra"] = extra
    if result is not None:
        st.session_state[f"stage_{stage}_result"] = result


# ── Stage runners: satu stage per call ──────────────────────────────────────
def _run_probe(cfg: Config) -> bool:
    """Stage 0: probe metadata & heatmap. Return True kalau selesai."""
    url = st.session_state["url"]
    _set_stage(0, "running")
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
    st.session_state["meta"] = meta
    st.session_state["out_dir"] = str(out_dir)
    st.session_state["vid"] = vid

    download.extract_metadata(info, out_dir, vid)
    heatmap = info.get("heatmap") or []
    st.session_state["heatmap"] = heatmap

    _set_stage(0, "done", result={
        "title": meta["title"],
        "duration": meta["duration"],
        "heatmap_markers": len(heatmap),
    })
    return True


def _run_download(cfg: Config) -> bool:
    """Stage 1: download source."""
    out_dir = Path(st.session_state["out_dir"])
    source = out_dir / "source.mp4"
    if source.exists():
        st.session_state["source"] = str(source)
        _set_stage(1, "done", result={"path": str(source), "size_mb": source.stat().st_size / 1e6})
        return True

    _set_stage(1, "running")

    def on_dl(pct, done, total, rate):
        _set_stage(1, "running", min(1.0, pct / 100.0), f"{rate / 1024 / 1024:.1f} MB/s")

    source_path = download.download(st.session_state["url"], cfg, out_dir, st.session_state["vid"], progress=on_dl)
    st.session_state["source"] = str(source_path)
    _set_stage(1, "done", 1.0, result={"path": str(source_path), "size_mb": source_path.stat().st_size / 1e6})
    return True


def _run_transcribe(cfg: Config) -> bool:
    """Stage 2: transkripsi audio."""
    source = Path(st.session_state["source"])
    out_dir = Path(st.session_state["out_dir"])
    transcript_file = out_dir / "transcript.json"
    if transcript_file.exists():
        st.session_state["transcript"] = json.loads(transcript_file.read_text(encoding="utf-8"))
        _set_stage(2, "done", result={
            "words": len(st.session_state["transcript"].get("words", [])),
            "segments": len(st.session_state["transcript"].get("segments", [])),
            "model": st.session_state["transcript"].get("model", "unknown"),
        })
        return True

    _set_stage(2, "running")

    def on_tr(pct, cur, total, _r):
        _set_stage(2, "running", min(1.0, pct / 100.0), f"segmen {cur:.0f}s")

    transcript = transcribe.transcribe(source, out_dir, cfg, progress=on_tr)
    st.session_state["transcript"] = transcript
    _set_stage(2, "done", 1.0, result={
        "words": len(transcript.get("words", [])),
        "segments": len(transcript.get("segments", [])),
        "model": transcript.get("model", "unknown"),
    })
    return True


def _run_select_clips(cfg: Config) -> bool:
    """Stage 3: pilih klip."""
    out_dir = Path(st.session_state["out_dir"])
    clips_file = out_dir / "clips.json"
    if clips_file.exists():
        st.session_state["clips"] = json.loads(clips_file.read_text(encoding="utf-8"))
        _set_stage(3, "done", result={"count": len(st.session_state["clips"])})
        return True

    _set_stage(3, "running")
    heatmap = st.session_state.get("heatmap", [])
    transcript = st.session_state.get("transcript") or {}
    if not transcript.get("words"):
        clips = select_clips.select_clips(heatmap, {}, cfg)
        st.session_state["no_transcript"] = True
    else:
        clips = select_clips.select_clips(heatmap, transcript, cfg)
        st.session_state["no_transcript"] = False

    select_clips.save_clips(clips, out_dir)
    st.session_state["clips"] = clips
    _set_stage(3, "done", result={"count": len(clips)})
    return True


def _run_crop(cfg: Config) -> bool:
    """Stage 4: crop + caption per klip."""
    out_dir = Path(st.session_state["out_dir"])
    clips_dir = out_dir / "clips"
    clips = st.session_state["clips"]
    transcript = st.session_state["transcript"]
    source = Path(st.session_state["source"])
    preset = st.session_state.get("preset", {})
    mode = st.session_state.get("mode", "both")
    no_transcript = st.session_state.get("no_transcript", False)
    llm_provider = cfg.get("llm.provider", "") or ""
    llm_enabled = bool(llm_provider)

    # Resume: skip kalau semua klip sudah ada
    if clips and all(
        (clips_dir / f"clip_{c['id']:02d}" / "gameplay.mp4").exists()
        and (clips_dir / f"clip_{c['id']:02d}" / f"clip_{c['id']:02d}.srt").exists()
        for c in clips
    ):
        st.session_state["crop_results"] = []
        for c in clips:
            sync_file = clips_dir / f"clip_{c['id']:02d}" / "sync.json"
            if sync_file.exists():
                st.session_state["crop_results"].append(
                    json.loads(sync_file.read_text(encoding="utf-8"))
                )
        # Load LLM hooks/meta if exists (resume)
        hooks_file = out_dir / "hooks.json"
        if hooks_file.exists():
            st.session_state["llm_hooks"] = json.loads(hooks_file.read_text(encoding="utf-8"))
        meta_file = out_dir / "llm_meta.json"
        if meta_file.exists():
            st.session_state["llm_meta"] = json.loads(meta_file.read_text(encoding="utf-8"))
        _set_stage(4, "done", result={"clips": len(clips)})
        return True

    _set_stage(4, "running")
    result_files: list[dict] = []

    # Cek effective mode
    effective_mode = mode
    if mode in ("both", "facecam_only") and not preset.get("facecam", {}).get("x"):
        effective_mode = "gameplay_only"
        st.session_state["mode_fallback"] = True

    for i, clip in enumerate(clips, start=1):
        _set_stage(4, "running", (i - 1) / len(clips) * 100, f"proses {i}/{len(clips)}")
        cdir = clips_dir / f"clip_{clip['id']:02d}"
        cdir.mkdir(parents=True, exist_ok=True)

        src_clip = cdir / "source.mp4"
        cut_clips.cut_source_clip(source, clip, src_clip, cfg)

        files: dict[str, str] = {}
        if cfg.get("export.keep_source", True):
            files["source"] = str(src_clip.relative_to(out_dir))
        if effective_mode in ("both", "gameplay_only"):
            gp = cdir / "gameplay.mp4"
            cut_clips.crop_from_clip(src_clip, preset["gameplay"], gp, cfg)
            files["gameplay"] = str(gp.relative_to(out_dir))
        if effective_mode in ("both", "facecam_only"):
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
        result_files.append({"id": f"clip_{clip['id']:02d}", "files": files, "sync": sync})

    st.session_state["crop_results"] = result_files

    # ── Optional LLM hook detection (after all clips cropped) ─────────────────
    hooks = None
    meta_data = None
    if llm_enabled and not no_transcript and transcript is not None:
        with st.spinner("🧠 Analisa viral moment (LLM)..."):
            try:
                hooks = _llm_hooks.detect_hooks(
                    transcript, st.session_state.get("heatmap", []),
                    st.session_state.get("meta", {}), clips, cfg
                )
                _llm_hooks.save_hooks(hooks, out_dir)
                st.session_state["llm_hooks"] = hooks
            except Exception as e:
                log.warning("LLM hook gagal: %s", e)
                hooks = []

    if hooks:
        with st.spinner("📝 Generate metadata viral..."):
            try:
                meta_data = _llm_hooks.generate_meta(clips, st.session_state.get("meta", {}), cfg, hooks)
                _llm_hooks.save_meta(meta_data, out_dir)
                st.session_state["llm_meta"] = meta_data
            except Exception as e:
                log.warning("LLM meta gagal: %s", e)
                meta_data = {}

    st.session_state["llm_hooks"] = hooks
    st.session_state["llm_meta"] = meta_data

    desc_parts = [f"{len(result_files)} klip dicrop"]
    if hooks:
        desc_parts.append(f"{len(hooks)} hook")
    if meta_data:
        desc_parts.append(f"{len(meta_data)} meta")
    _set_stage(4, "done", 1.0, result={"clips": len(result_files)}, extra=", ".join(desc_parts))
    return True


def _run_summary(cfg: Config) -> bool:
    """Stage 5: tulis summary.md."""
    out_dir = Path(st.session_state["out_dir"])
    summary_file = out_dir / "summary.md"
    if summary_file.exists():
        _set_stage(5, "done", result={"path": str(summary_file)})
        return True

    _set_stage(5, "running")
    llm_hooks_data = st.session_state.get("llm_hooks") or None
    llm_meta_data = st.session_state.get("llm_meta") or None

    sp = summary.write_summary(
        out_dir,
        {
            "title": st.session_state.get("meta", {}).get("title"),
            "channel": st.session_state.get("meta", {}).get("channel"),
            "duration": st.session_state.get("meta", {}).get("duration"),
        },
        st.session_state["clips"],
        st.session_state.get("crop_results", []),
        llm_hooks=llm_hooks_data,
        llm_meta=llm_meta_data,
    )
    st.session_state["finished_at"] = time.time()
    _set_stage(5, "done", result={"path": str(sp)})
    return True


# ── Stage dispatch ────────────────────────────────────────────────────────────
def _dispatch_stage(stage: int, cfg: Config) -> bool:
    """Jalankan satu stage. Return True kalau berhasil selesai."""
    runners = [
        _run_probe,
        _run_download,
        _run_transcribe,
        _run_select_clips,
        _run_crop,
        _run_summary,
    ]
    try:
        runners[stage](cfg)
        return True
    except Exception as e:
        log.exception("Stage %d gagal", stage)
        _set_stage(stage, "error", extra=str(e))
        st.session_state["pipeline_error"] = str(e)
        return False


def _next_stage() -> int | None:
    """Return stage berikutnya yang belum selesai, atau None kalau semua selesai.
    
    Stage 0 selalu dianggap "butuh dispatch" sampai out_dir di-set,
    karena out_dir baru di-set oleh _run_probe.
    """
    for s in range(6):
        status = st.session_state.get(f"stage_{s}_status", "")
        if status != "done":
            # Stage 0: kalau out_dir belum ada, harus di-dispatch
            if s == 0 and not st.session_state.get("out_dir"):
                return 0
            return s
    return None


# ── UI ────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="AutoCLip Dashboard", page_icon="🎬", layout="wide")

st.markdown(
    """
    <style>
    .main { font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; }
    .stProgress > div > div > div[role="progressbar"] { background-color: #2563eb; }
    </style>
    """,
    unsafe_allow_html=True,
)

cfg = Config(load_config())
presets = _list_presets(cfg)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.caption(f"Config: `{ROOT / 'config.yaml'}`")

    whisper_models = ["tiny", "base", "small", "medium", "large-v3"]
    default_idx = whisper_models.index(cfg.get("whisper.model", "small"))
    selected_whisper = st.selectbox(
        "Whisper model",
        options=whisper_models,
        index=default_idx,
        help="tiny = tercepat, large-v3 = paling akurat.",
    )

    st.divider()
    st.markdown("### 📁 Library")
    out_root = cfg.path("download.output_dir")
    dirs = []
    if out_root.exists():
        dirs = sorted([d for d in out_root.iterdir() if d.is_dir()],
                      key=lambda d: d.stat().st_mtime, reverse=True)
    if not dirs:
        st.info("Belum ada video di `output/`.")
    for d in dirs[:5]:
        with st.expander(d.name):
            mf = d / "metadata.json"
            if mf.exists():
                m = json.loads(mf.read_text(encoding="utf-8"))
                st.text(f"**{m.get('title', '?')[:50]}**")
            sf = d / "summary.md"
            if sf.exists():
                st.caption(f"✅ finished — {_file_size_mb(sf)}")
            else:
                clips_dir = d / "clips"
                if clips_dir.exists():
                    n = len(list(clips_dir.iterdir()))
                    st.caption(f"🔄 {n} klip")
                else:
                    st.caption("⏳ belum diproses")


# ── Main ──────────────────────────────────────────────────────────────────────
st.title("🎬 AutoCLip Dashboard")
st.caption("Smart Auto-Clipper & Captioning — heatmap + Whisper + FFmpeg → CapCut-ready SRT")

st.markdown("---")
st.markdown("### 🚀 Jalankan Pipeline")

# ── URL input ─────────────────────────────────────────────────────────────────
url_input = st.text_input(
    "URL YouTube",
    value=st.session_state.get("url", ""),
    placeholder="https://www.youtube.com/watch?v=XXXX",
)

# ── Preset & mode (radio buttons horizontal, bukan dropdown) ──────────────
if presets:
    # Kelompokkan preset per streamer
    streamer_map: dict[str, list[str]] = {}
    for _, s, p in presets:
        streamer_map.setdefault(s, []).append(p)

    c_preset, c_mode = st.columns([2, 1])

    with c_preset:
        st.markdown("**Preset Crop**")
        # Streamer radio (horizontal)
        streamer_names = list(streamer_map.keys())
        default_streamer = st.session_state.get("streamer", streamer_names[0])
        chosen_streamer = st.radio(
            "Streamer",
            options=streamer_names,
            index=streamer_names.index(default_streamer) if default_streamer in streamer_names else 0,
            horizontal=True,
            key="streamer_radio",
        )
        st.session_state["streamer"] = chosen_streamer

        # Preset radio (horizontal)
        preset_names = streamer_map.get(chosen_streamer, [])
        if preset_names:
            default_preset = st.session_state.get("preset_name", preset_names[0])
            chosen_preset = st.radio(
                "Preset",
                options=preset_names,
                index=preset_names.index(default_preset) if default_preset in preset_names else 0,
                horizontal=True,
                key="preset_radio",
            )
            st.session_state["preset_name"] = chosen_preset
        else:
            chosen_preset = "live_game"
            st.caption(f"No preset untuk {chosen_streamer}. Using default.")

        # Custom crop inputs (muncul kalau preset == "custom")
        if chosen_preset == "custom":
            st.markdown("**Custom Crop (piksel)**")
            with st.expander("Gameplay", expanded=True):
                g_cols = st.columns(4)
                g_x = g_cols[0].number_input("X", value=0, min_value=0, step=1, key="custom_gx")
                g_y = g_cols[1].number_input("Y", value=0, min_value=0, step=1, key="custom_gy")
                g_w = g_cols[2].number_input("W", value=1920, min_value=100, step=1, key="custom_gw")
                g_h = g_cols[3].number_input("H", value=1080, min_value=100, step=1, key="custom_gh")
            with st.expander("Facecam", expanded=False):
                f_cols = st.columns(4)
                f_x = f_cols[0].number_input("X", value=1600, min_value=0, step=1, key="custom_fx")
                f_y = f_cols[1].number_input("Y", value=900, min_value=0, step=1, key="custom_fy")
                f_w = f_cols[2].number_input("W", value=320, min_value=100, step=1, key="custom_fw")
                f_h = f_cols[3].number_input("H", value=180, min_value=100, step=1, key="custom_fh")

    with c_mode:
        st.markdown("**Mode Crop**")
        mode_options = ["both", "gameplay_only", "facecam_only"]
        mode_labels = ["🎮+👤 Both", "🎮 Gameplay", "👤 Facecam"]
        default_mode = st.session_state.get("mode", "both")
        chosen_mode = st.radio(
            "Mode",
            options=mode_labels,
            index=mode_options.index(default_mode) if default_mode in mode_options else 0,
            horizontal=True,
            key="mode_radio",
        )
        mode_input = mode_options[mode_labels.index(chosen_mode)]
        st.session_state["mode"] = mode_input

    streamer_input = chosen_streamer
    preset_name_input = chosen_preset
else:
    st.warning("Tidak ada preset di `presets/`. Buat file YAML dulu.")
    streamer_input = "windah_basudara"
    preset_name_input = "live_game"
    mode_input = st.session_state.get("mode", "both")

# ── Whisper model (radio horizontal) ────────────────────────────────────────
st.markdown("**Whisper Model**")
whisper_models = ["tiny", "base", "small", "medium", "large-v3"]
whisper_labels = ["⚡ Tiny", "🚀 Base", "⚖️ Small", "🧠 Medium", "🏆 Large-v3"]
default_whisper = st.session_state.get("whisper_model", "small")
selected_whisper_label = st.radio(
    "Model",
    options=whisper_labels,
    index=whisper_models.index(default_whisper) if default_whisper in whisper_models else 2,
    horizontal=True,
    key="whisper_radio",
)
selected_whisper = whisper_models[whisper_labels.index(selected_whisper_label)]
st.session_state["whisper_model"] = selected_whisper

# ── Provider transkripsi (radio horizontal, bukan dropdown) ───────────────────
st.markdown("**Provider Transkripsi**")
provider_options = ["local", "groq", "openai", "9router"]
provider_labels = ["💻 Local (Whisper)", "☁️ Groq", "🔵 OpenAI", "🚀 9Router"]
default_provider = st.session_state.get("provider", "9router")
selected_provider_label = st.radio(
    "Provider",
    options=provider_labels,
    index=provider_options.index(default_provider) if default_provider in provider_options else 0,
    horizontal=True,
    key="provider_radio",
)
selected_provider = provider_options[provider_labels.index(selected_provider_label)]
st.session_state["provider"] = selected_provider

# ── Start button ──────────────────────────────────────────────────────────────
start_btn = st.button("▶️ Start Pipeline", type="primary", use_container_width=True)

if start_btn and url_input:
    # Reset state
    for k in DEFAULT_STATE:
        st.session_state[k] = DEFAULT_STATE[k]
    for s in range(6):
        for field in ("status", "progress", "result", "extra"):
            st.session_state[f"stage_{s}_{field}"] = "" if field == "status" else (0.0 if field == "progress" else None)

    st.session_state["url"] = url_input
    st.session_state["streamer"] = streamer_input
    st.session_state["preset_name"] = preset_name_input
    st.session_state["whisper_model"] = selected_whisper
    st.session_state["provider"] = selected_provider
    st.session_state["mode"] = mode_input
    st.session_state["started_at"] = time.time()

    # Muat preset
    try:
        preset_data = {}
        preset_files = [
            ROOT / "presets" / f"{streamer_input}.yaml",
            ROOT / "presets" / "global.yaml",
        ]
        for f in preset_files:
            if f.exists():
                preset_data.update(yaml.safe_load(f.read_text(encoding="utf-8")) or {})

        if preset_name_input == "custom":
            # Pakai custom crop dari input field
            preset = {
                "gameplay": {
                    "x": st.session_state.get("custom_gx", 0),
                    "y": st.session_state.get("custom_gy", 0),
                    "w": st.session_state.get("custom_gw", 1920),
                    "h": st.session_state.get("custom_gh", 1080),
                },
                "facecam": {
                    "x": st.session_state.get("custom_fx", 1600),
                    "y": st.session_state.get("custom_fy", 900),
                    "w": st.session_state.get("custom_fw", 320),
                    "h": st.session_state.get("custom_fh", 180),
                },
            }
            st.session_state["preset"] = preset
        else:
            st.session_state["preset"] = preset_data.get(preset_name_input, {})
            if not st.session_state["preset"].get("gameplay"):
                st.error(f"Preset '{preset_name_input}' tidak ditemukan. Edit `presets/{streamer_input}.yaml`.")
                st.stop()
    except Exception as e:
        st.error(f"Gagal muat preset: {e}")
        st.stop()

    # Override whisper model
    cfg.data.setdefault("whisper", {})["model"] = selected_whisper

    # Override provider transkripsi
    cfg.data.setdefault("transcribe", {})["provider"] = selected_provider

    # Jalankan stage 0
    _dispatch_stage(0, cfg)
    st.rerun()


# ── Progress: jalankan stage berikutnya ───────────────────────────────────────
ss = st.session_state
url = ss.get("url", "")
out_dir = ss.get("out_dir")

# Jalankan pipeline: dispatch stage berikutnya kalau ada
if url and out_dir:
    next_s = _next_stage()
    if next_s is not None:
        _dispatch_stage(next_s, cfg)
        st.rerun()
    # Kalau next_s is None → semua stage selesai, lanjut render hasil di bawah

# ── Stage detail display ──────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📊 Progress")

stage_labels = {
    0: ("🔍", "Metadata & Heatmap"),
    1: ("⬇️", "Download Video"),
    2: ("🗣️", "Transkripsi (Whisper)"),
    3: ("🎯", "Seleksi Klip"),
    4: ("✂️", "Crop & Caption"),
    5: ("📄", "Summary"),
}

if url and out_dir:
    for stage in range(6):
        status = ss.get(f"stage_{stage}_status", "pending")
        result = ss.get(f"stage_{stage}_result") or {}
        extra = ss.get(f"stage_{stage}_extra", "")
        prog = ss.get(f"stage_{stage}_progress", 0.0) or 0.0

        icon, label = stage_labels[stage]
        status_text = {
            "done": " ✅",
            "running": " ⏳",
            "error": " ❌",
        }.get(status, "  ⏸")
        color = {"done": "🟢", "running": "🟡", "error": "🔴"}.get(status, "⚪")

        col_info, col_prog = st.columns([4, 1])
        with col_info:
            st.markdown(f"**{icon} {label}** {color}{status_text}")
            if result:
                parts = []
                if "title" in result:
                    parts.append(f"Title: {result['title'][:50]}")
                if "duration" in result:
                    parts.append(f"Durasi: {_hms(result['duration'])}")
                if "heatmap_markers" in result:
                    parts.append(f"Heatmap: {result['heatmap_markers']} markers")
                if "path" in result:
                    parts.append(f"`{result['path']}` ({_file_size_mb(Path(result['path']))})")
                if "words" in result:
                    parts.append(f"{result['words']} kata")
                if "count" in result:
                    parts.append(f"{result['count']} klip")
                if "clips" in result:
                    parts.append(f"{result['clips']} klip dicrop")
                if parts:
                    st.caption(" | ".join(parts))
                if extra:
                    st.caption(extra)
        with col_prog:
            if status == "running":
                st.progress(prog, text=f"{prog * 100:.0f}%")
            elif status == "done":
                st.success("✓")
            elif status == "error":
                st.error("✗")

    # Error
    if ss.get("pipeline_error"):
        st.error(f"Pipeline error: {ss['pipeline_error']}")

    # ── Hasil + Preview ─────────────────────────────────────────────────────
    if ss.get("clips") and ss.get("crop_results"):
        st.markdown("---")
        st.markdown("### 🎉 Selesai!")

        if ss.get("mode_fallback"):
            st.warning("Preset facecam belum di-set → fallback ke **gameplay_only**.")

        st.caption(
            f"Total waktu: {_elapsed_label(ss.get('started_at', time.time()))}  •  "
            f"{len(ss['clips'])} klip di `{out_dir}`"
        )

        rows = []
        for c in ss["crop_results"]:
            rows.append({
                "Klip": c["id"],
                "Source": f"{_hms(c['sync']['source_start'])}–{_hms(c['sync']['source_end'])}",
                "Durasi": f"{c['sync']['clip_duration']:.0f}s",
                "Skor": f"{c['sync'].get('heatmap_score', 0):.2f}",
                "Files": ", ".join(c["files"].values()),
            })
        st.dataframe(rows, use_container_width=True, hide_index=True)

        # ── Live Preview Crop ──────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 👁️ Live Preview Crop")
        st.caption("Pilih klip, geser slider, lihat hasil crop di browser. Red box = area crop.")

        source_path = Path(ss.get("source", "")) if ss.get("source") else None
        preset = ss.get("preset", {})
        out_path = Path(out_dir)

        if source_path and source_path.exists():
            clip_count = len(ss["crop_results"])
            if clip_count > 1:
                selected_clip = st.radio(
                    "Klip untuk preview",
                    [c["id"] for c in ss["crop_results"]],
                    horizontal=True,
                )
                clip = next(c for c in ss["crop_results"] if c["id"] == selected_clip)
            else:
                clip = ss["crop_results"][0]
            clip_start = clip["sync"]["source_start"]

            slider_val = st.slider(
                "Waktu preview (detik)",
                min_value=0,
                max_value=int(clip["sync"]["clip_duration"]),
                value=int(clip["sync"]["clip_duration"] // 2),
                step=1,
            )
            timestamp = clip_start + slider_val

            crop_mode = st.radio("Lihat crop", options=["facecam", "gameplay"], horizontal=True)
            crop_cfg = preset.get(crop_mode) if crop_mode == "facecam" else preset.get("gameplay")

            if crop_cfg and crop_cfg.get("w"):
                preview_dir = out_path / "previews"
                preview_path = make_preview(
                    source=source_path,
                    timestamp=timestamp,
                    crop=crop_cfg,
                    out_dir=preview_dir,
                    cfg=cfg,
                )
                if preview_path:
                    st.image(
                        str(preview_path),
                        caption=f"{crop_mode} @ {slider_val}s (crop: {crop_cfg['w']}x{crop_cfg['h']} @ {crop_cfg['x']},{crop_cfg['y']})",
                    )
                else:
                    st.warning("Gagal generate preview. Cek FFmpeg.")
            else:
                st.info(f"Crop '{crop_mode}' tidak ada di preset.")

            st.markdown("**Hasil crop dari FFmpeg:**")
            cols = st.columns(2)
            for i, label in enumerate(["gameplay", "facecam"]):
                with cols[i]:
                    f = out_path / "clips" / clip["id"] / f"{label}.mp4"
                    if f.exists():
                        st.video(str(f), caption=f"{label}.mp4 ({_file_size_mb(f)})")
                    else:
                        st.caption(f"⚪ {label}.mp4 belum ada")
        else:
            st.info("Source belum di-download. Jalankan pipeline dulu.")

        # Download
        st.markdown("---")
        for c in ss["crop_results"]:
            with st.expander(f"📦 {c['id']}"):
                for label, rel_path in c["files"].items():
                    p = out_path / rel_path
                    if p.exists():
                        st.download_button(
                            f"⬇️ {label} ({_file_size_mb(p)})",
                            data=p.read_bytes(),
                            file_name=p.name,
                            key=f"dl_{c['id']}_{label}",
                        )
                sync_file = out_path / "clips" / c["id"] / "sync.json"
                if sync_file.exists():
                    st.json(json.loads(sync_file.read_text(encoding="utf-8")))

        # Reset
        st.markdown("---")
        if st.button("🗑️ Reset & Mulai Baru"):
            for k in DEFAULT_STATE:
                st.session_state[k] = DEFAULT_STATE[k]
            for s in range(6):
                for field in ("status", "progress", "result", "extra"):
                    st.session_state[f"stage_{s}_{field}"] = "" if field == "status" else (0.0 if field == "progress" else None)
            st.session_state.pop("pipeline_error", None)
            st.rerun()

else:
    st.info("Paste URL YouTube dan klik **Start Pipeline** di atas.")
