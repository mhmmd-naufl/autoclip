"""Stage 2 (cloud): transkripsi via Groq API atau OpenAI API.

Menggantikan faster-whisper lokal. Cocok buat laptop low-spec (i3) karena
kecepatannya bergantung server, bukan CPU lokal.

Output format sama persis dengan `transcribe.transcribe` lokal supaya
downstream (select_clips, captions) tidak perlu tahu dulu provider apa.
"""
from __future__ import annotations

import json
import logging
import mimetypes
import time
from pathlib import Path
from typing import Any

from .config import Config

log = logging.getLogger(__name__)

CLOUD_MODELS = {
    "groq": "whisper-large-v3-turbo",
    "openai": "whisper-1",
    "9router": "whisper-large-v3-turbo",   # passthrough ke Groq via 9router
}

BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openai": "https://api.openai.com/v1",
    "9router": "http://localhost:20128/v1",  # default 9router localhost
}


def _load_dotenv() -> None:
    """Muat .env dari root proyek ke os.environ (tanpa overwrite yang sudah ada)."""
    import os
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip())


def _api_key(cfg: Config, provider: str) -> str:
    _load_dotenv()
    section = cfg.data.get("transcribe", {}) or {}
    prov_cfg = section.get(provider, {}) or {}
    env_var = prov_cfg.get("api_key_env") or {
        "groq": "GROQ_API_KEY",
        "openai": "OPENAI_API_KEY",
        "9router": "ROUTER_API_KEY",
    }.get(provider, f"{provider.upper()}_API_KEY")
    import os

    key = os.environ.get(env_var, "") or ""
    if not key:
        raise RuntimeError(
            f"API key belum di-set. Buat environment variable `{env_var}` "
            f"(dari {provider} console) atau tambahkan ke file .env."
        )
    return key


def _transcribe_openai_compatible(
    video_path: Path,
    out_dir: Path,
    cfg: Config,
    provider: str,
    progress=None,
) -> dict:
    """Panggil Groq atau OpenAI via OpenAI-compatible client."""
    from openai import OpenAI

    section = cfg.data.get("transcribe", {}) or {}
    prov_cfg = section.get(provider, {}) or {}
    api_key = _api_key(cfg, provider)
    model = prov_cfg.get("model") or CLOUD_MODELS.get(provider, "whisper-1")
    base_url = prov_cfg.get("base_url") or BASE_URLS.get(provider, "https://api.openai.com/v1")
    language = cfg.get("whisper.language", "id")

    client = OpenAI(api_key=api_key, base_url=base_url)
    mime = mimetypes.guess_type(video_path.name)[0] or "video/mp4"

    log.info("%s: mulai model=%s file=%s", provider, model, video_path.name)
    t0 = time.time()
    with open(video_path, "rb") as f:
        resp = client.audio.transcriptions.create(
            model=model,
            file=(video_path.name, f, mime),
            language=language,
            response_format="verbose_json",
        )

    elapsed = time.time() - t0
    log.info("%s: selesai dalam %.1fs", provider, elapsed)

    # Response (OpenAI-compatible verbose_json):
    # {
    #   "language": "id",
    #   "duration": ...,
    #   "segments": [
    #     {"id": 0, "start": 0.0, "end": 3.2, "text": "...", "words": [{"start":.., "end":.., "word":..}]}
    #   ]
    # }
    raw_segments = resp.segments or []
    segments = []
    words = []
    last_end = 0.0
    for i, s in enumerate(raw_segments):
        start = round(float(s.get("start") or 0.0), 2)
        end = round(float(s.get("end") or 0.0), 2)
        text = (s.get("text") or "").strip()
        segments.append({"id": int(s.get("id") or i), "start": start, "end": end, "text": text})
        last_end = max(last_end, end)
        for w in s.get("words") or []:
            wt = w.get("word") or w.get("text") or ""
            if not wt:
                continue
            words.append(
                {
                    "text": wt,
                    "start": round(float(w.get("start") or 0.0), 2),
                    "end": round(float(w.get("end") or 0.0), 2),
                    "prob": None,
                }
            )

    duration = float(getattr(resp, "duration", None) or 0.0) or last_end
    if progress:
        progress(100.0, duration, duration, 0.0)

    result = {
        "segments": segments,
        "words": words,
        "language": getattr(resp, "language", None) or language,
        "model": model,
        "duration": duration,
        "provider": provider,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "transcript.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(
        "%s: transkripsi selesai — %d segmen, %d kata (durasi %ss, elapsed %.1fs)",
        provider, len(segments), len(words), duration, elapsed,
    )
    return result


def _fallback_local(
    video_path: Path,
    out_dir: Path,
    cfg: Config,
    progress=None,
    reason: str = "",
) -> dict:
    """Fallback ke faster-whisper lokal (model tiny / CPU int8) supaya pipeline tidak stuck.
    Dipanggil secara inline agar tidak circular dispatch ke transcribe_cloud()."""
    log.warning("Fallback ke transkripsi lokal: %s", reason)
    import time as _time

    from faster_whisper import WhisperModel

    model_name = "tiny"
    language = cfg.get("whisper.language", "id")

    log.info("Load fallback model %s (CPU int8)", model_name)
    t0 = _time.time()
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    log.info("Model siap dalam %.1fs", _time.time() - t0)

    t1 = _time.time()
    # Coba dengan VAD dulu; kalau hasilnya 0 segmen, coba tanpa VAD
    # (VAD bisa terlalu agresif untuk video musik / non-speech).
    segments_iter, info = model.transcribe(str(video_path), language=language, word_timestamps=True, vad_filter=True)
    vad_segments = []
    for seg in segments_iter:
        vad_segments.append(
            {"id": seg.id, "start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip(), "_words": seg.words}
        )
        if progress and (info.duration or 0) > 0:
            pct = min(100.0, seg.end / info.duration * 100.0)
            progress(pct, seg.end, info.duration, 0.0)

    if not vad_segments:
        log.info("VAD buang semua audio. Coba transkripsi ulang tanpa VAD...")
        segments_iter, info = model.transcribe(str(video_path), language=language, word_timestamps=True, vad_filter=False)
        vad_segments = []
        for seg in segments_iter:
            vad_segments.append(
                {"id": seg.id, "start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip(), "_words": seg.words}
            )
            if progress and (info.duration or 0) > 0:
                pct = min(100.0, seg.end / info.duration * 100.0)
                progress(pct, seg.end, info.duration, 0.0)

    segments = []
    words = []
    total_dur = info.duration or 0.0
    for v in vad_segments:
        segments.append({"id": v["id"], "start": v["start"], "end": v["end"], "text": v["text"]})
        if v.get("_words"):
            for w in v["_words"]:
                words.append(
                    {
                        "text": w.word,
                        "start": round(w.start, 2),
                        "end": round(w.end, 2),
                        "prob": None,
                    }
                )

    result = {
        "segments": segments,
        "words": words,
        "language": language,
        "model": f"tiny (fallback)",
        "detected_language": info.language,
        "duration": info.duration,
        "provider": "local-fallback",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "transcript.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Fallback selesai dalam %.1fs: %d segmen, %d kata", _time.time() - t1, len(segments), len(words))
    return result


def transcribe_cloud(
    video_path: Path,
    out_dir: Path,
    cfg: Config,
    progress=None,
    fallback: bool = True,
) -> dict:
    """Transkripsi video via provider cloud (groq/openai/9router).

    Kalau gagal (API key hilang, rate-limit, network) & fallback=True,
    otomatis lanjut ke faster-whisper lokal `tiny` supaya pipeline tidak stuck.
    """
    provider = cfg.get("transcribe.provider", "groq") or "groq"
    if provider not in ("groq", "openai", "9router"):
        raise ValueError(f"Provider '{provider}' tidak dikenal. Pilih: local, groq, openai, 9router.")

    try:
        return _transcribe_openai_compatible(video_path, out_dir, cfg, provider=provider, progress=progress)
    except Exception as e:
        if not fallback:
            raise
        log.warning("Cloud transkripsi (%s) gagal: %s", provider, e)
        return _fallback_local(video_path, out_dir, cfg, progress=progress, reason=str(e))
