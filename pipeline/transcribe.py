"""Stage 2: Transkripsi audio via faster-whisper (local) atau Groq/OpenAI (cloud)."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from .config import Config

log = logging.getLogger(__name__)


def transcribe(
    video_path: Path,
    out_dir: Path,
    cfg: Config,
    progress=None,
) -> dict:
    """Transkripsi video -> out_dir/transcript.json.

    Provider dari config (`transcribe.provider`): "local" (default, faster-whisper),
    "groq" atau "openai" (cloud, memakai OpenAI-compatible API).

    Output: {
      "segments": [{"id":0, "start":0.0, "end":3.2, "text":"..."}],
      "words":    [{"text":"...", "start":0.1, "end":0.4}, ...],
      "language": "id",
      "model": "small",
    }
    """
    provider = cfg.get("transcribe.provider", "local") or "local"
    if provider in ("groq", "openai", "9router"):
        from . import transcribe_cloud

        log.info("Pakai provider cloud transkripsi: %s (fallback ke local tiny kalau gagal)", provider)
        return transcribe_cloud.transcribe_cloud(video_path, out_dir, cfg, progress=progress, fallback=True)

    from faster_whisper import WhisperModel

    model_name = cfg.get("whisper.model", "small")
    device = cfg.get("whisper.device", "cpu")
    compute_type = cfg.get("whisper.compute_type", "int8")
    language = cfg.get("whisper.language", "id")

    log.info("Load model %s (%s/%s)", model_name, device, compute_type)
    t0 = time.time()
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    log.info("Model siap dalam %.1fs", time.time() - t0)

    t1 = time.time()
    # Coba VAD dulu; kalau hasil 0 segmen, ulang tanpa VAD
    # (VAD terlalu agresif untuk video musik / non-speech).
    segments_iter, info = model.transcribe(
        str(video_path),
        language=language,
        word_timestamps=True,
        vad_filter=True,
    )
    vad_results = []
    for seg in segments_iter:
        vad_results.append({"seg": seg, "words": list(seg.words) if seg.words else []})
        if progress and (info.duration or 0) > 0:
            pct = min(100.0, seg.end / info.duration * 100.0)
            progress(pct, seg.end, info.duration, 0.0)

    if not vad_results:
        log.info("VAD buang semua audio. Ulang tanpa VAD...")
        segments_iter, info = model.transcribe(
            str(video_path),
            language=language,
            word_timestamps=True,
            vad_filter=False,
        )
        vad_results = []
        for seg in segments_iter:
            vad_results.append({"seg": seg, "words": list(seg.words) if seg.words else []})
            if progress and (info.duration or 0) > 0:
                pct = min(100.0, seg.end / info.duration * 100.0)
                progress(pct, seg.end, info.duration, 0.0)

    segments = []
    words = []
    total_dur = info.duration or 0.0
    for vr in vad_results:
        seg = vr["seg"]
        segments.append(
            {"id": seg.id, "start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip()}
        )
        for w in vr["words"]:
            words.append(
                {
                    "text": w.word,
                    "start": round(w.start, 2),
                    "end": round(w.end, 2),
                    "prob": round(w.probability, 3) if w.probability is not None else None,
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "segments": segments,
        "words": words,
        "language": language,
        "model": model_name,
        "detected_language": info.language,
        "duration": info.duration,
    }
    (out_dir / "transcript.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Transkripsi selesai dalam %.1fs: %d segmen, %d kata", time.time() - t1, len(segments), len(words))
    return result
