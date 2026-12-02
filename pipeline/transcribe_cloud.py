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


def _api_key(cfg: Config, provider: str) -> str:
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


def transcribe_cloud(
    video_path: Path,
    out_dir: Path,
    cfg: Config,
    progress=None,
) -> dict:
    """Transkripsi video via provider cloud (groq/openai/9router)."""
    provider = cfg.get("transcribe.provider", "groq") or "groq"
    if provider in ("groq", "openai", "9router"):
        return _transcribe_openai_compatible(video_path, out_dir, cfg, provider=provider, progress=progress)
    raise ValueError(f"Provider '{provider}' tidak dikenal. Pilih: local, groq, openai, 9router.")
