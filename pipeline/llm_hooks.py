"""LLM hook detection & viral scoring via OpenAI-compatible endpoint.

Dipanggil 2x per video:
  1. detect_hooks()   — deteksi momen viral dari transkripsi + heatmap
  2. generate_meta()  — hashtag + thumbnail caption + alternatif hook

Bisa route ke 9router (localhost:20128), Groq, atau OpenAI.
Output: JSON structured (via response_format) supaya bisa di-parse langsung.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from .config import Config

log = logging.getLogger(__name__)

# ── Prompt templates ──────────────────────────────────────────────────────────

HOOK_PROMPT = """\
Kamu adalah viral content strategist TikTok/Shorts. Dari transkripsi + heatmap berikut, deteksi 5 momen paling viral.

CATATAN PENTING:
- Transkripsi punya timestamp absolut dari video (bisa mulai dari 0 atau offset).
- Heatmap juga timestamp absolut (biasanya 0-akhir video).
- JANGAN menolak karena "mismatch". Asumsikan transkripsi = audio lengkap video,
  heatmap = replay zone. Ambil 5 momen terbaik dari KOMBINASI keduanya.
- Kalau transkripsi panjang >20 menit, fokus ke segmen paling padat & emosional.

Input:
- Transkripsi (word-level):
{transcript}

- Heatmap (zona yang paling banyak diputar ulang, top 30):
{heatmap}

- Video: {title} ({duration}s)
- Channel: {channel}

Kembalikan JSON array (tanpa markdown), 5 objek:
[
  {{
    "clip_id": 1,
    "start": 12.5,
    "end": 45.0,
    "hook_text": "KALIMAT HOOK UNTUK CAPTION PERTAMA",
    "viral_score": 0.87,
    "reason": "Momen ini viral karena: (max 15 kata)",
    "hashtags": ["#gaming", "#indonesia", "..."],
    "thumbnail_caption": "TEKS BESAR DI THUMBNAIL (max 6 kata)",
    "alt_hook": "ALTERNATIF HOOK LIATNYA (max 12 kata)"
  }}
]

Aturan:
- start/end: detik absolut dari video (0 = mulai, {duration} = akhir).
  Cocokan dengan timestamp di transkripsi & heatmap.
- viral_score: 0.0-1.0 (1.0 = sangat viral)
- hook_text: kalimat pertama yang bikin orang berhenti scroll
- thumbnail_caption: teks BESAR di thumbnail (max 6 kata, impactful)
- alt_hook: alternatif hook yang bisa di-A/B test
- hashtags: 3-5 hashtag mix (niche + trending + lokal Indonesia)
- Prioritaskan: rage/fail, hot take, celebration, funny reaction
- Kalau ada kata kunci viral (gila, nggk mungkin, anjay, BRO, BROK, dll) → boost score
"""

META_PROMPT = """\
Kamu adalah TikTok/Shorts copywriter profesional. Dari clip metadata berikut, generate:

Input:
{clip_meta}

Kembalikan JSON (tanpa markdown):
{{
  "clip_{clip_id}": {{
    "primary_hook": "HOOK UTAMA (max 12 kata)",
    "alt_hooks": ["alternatif 1", "alternatif 2", "alternatif 3"],
    "hashtags": ["#tag1", "#tag2", "#tag3", "#tag4", "#tag5"],
    "thumbnail_text": "TEKS DI THUMBNAIL (max 6 kata, BESAR & IMPACTFUL)",
    "caption_body": "Caption penuh untuk TikTok (max 150 karakter, pakai emoji, CTA di akhir)",
    "audio_trend_hint": "Saran audio/sound yang cocok (genre + mood, max 10 kata)"
  }}
}}

Aturan:
- Hook: bikin orang berhenti scroll dalam 1 detik
- Hashtag: mix niche + trending + lokal (Indonesia)
- Caption: emoji relevan, CTA ("Follow untuk part 2", "Save buat nonton full", dll.)
- audio_trend_hint: genre + mood (mis. "cinematic build-up → drop" atau "funny memed sound")
"""


# ── LLM client ────────────────────────────────────────────────────────────────

def _load_dotenv() -> None:
    """Muat .env dari root proyek ke os.environ (tanpa overwrite env yang sudah ada)."""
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


def _get_client(cfg: Config):
    """Buat OpenAI-compatible client dari config."""
    from openai import OpenAI

    _load_dotenv()

    section = cfg.data.get("llm", {}) or {}
    provider = section.get("provider") or "9router"
    model = section.get("model") or "agnes/agnes-3.0-flash"

    if provider == "9router":
        api_base = section.get("api_base") or "http://localhost:20128/v1"
        api_key_env = section.get("api_key_env") or "ROUTER_API_KEY"
    elif provider == "groq":
        api_base = "https://api.groq.com/openai/v1"
        api_key_env = "GROQ_API_KEY"
    elif provider == "openai":
        api_base = "https://api.openai.com/v1"
        api_key_env = "OPENAI_API_KEY"
    else:
        api_base = section.get("api_base") or "http://localhost:20128/v1"
        api_key_env = section.get("api_key_env") or "ROUTER_API_KEY"

    import os
    api_key = os.environ.get(api_key_env, "") or ""
    if not api_key:
        raise RuntimeError(
            f"LLM API key belum di-set. Set `{api_key_env}` (dari {provider}) "
            f"atau set llm.api_key di config.yaml."
        )
    # Allow direct api_key in config (for convenience)
    direct_key = section.get("api_key", "")
    if direct_key:
        api_key = direct_key

    client = OpenAI(api_key=api_key, base_url=api_base)
    return client, model, provider


# ── Public API ────────────────────────────────────────────────────────────────

def detect_hooks(
    transcript: dict,
    heatmap: list[dict],
    meta: dict,
    clips: list[dict],
    cfg: Config,
) -> list[dict]:
    """Deteksi 5 momen viral dari transkripsi + heatmap.

    Return: list of 5 dicts dengan keys:
      clip_id, start, end, hook_text, viral_score, reason, hashtags,
      thumbnail_caption, alt_hook
    """
    client, model, provider = _get_client(cfg)

    # Build compact transcript: sample merata ke 500 kata (bukan "last N")
    # supaya LLM dapat konteks penuh tanpa prompt terlalu besar.
    words = transcript.get("words", [])
    max_words = 500
    if len(words) > max_words:
        step = max(1, len(words) // max_words)
        words = words[::step]
    compact_transcript = "\n".join(
        f"  [{w['start']:.1f}-{w['end']:.1f}] {w['text']}"
        for w in words
    )

    compact_heatmap = "\n".join(
        f"  [{m['start_time']:.0f}-{m['end_time']:.0f}s] heat={m['value']:.2f}"
        for m in heatmap[:30]
    )

    prompt = HOOK_PROMPT.format(
        transcript=compact_transcript[:4000],
        heatmap=compact_heatmap,
        title=meta.get("title", "video"),
        duration=meta.get("duration", 0),
        channel=meta.get("channel", "unknown"),
    )

    log.info("LLM hook detection via %s (%s)", provider, model)
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Kamu adalah viral content strategist. Jawab dalam JSON murni, tanpa markdown."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=1500,
    )
    elapsed = time.time() - t0

    raw = resp.choices[0].message.content or "[]"
    # Strip markdown if any
    if raw.startswith("```"):
        raw = raw.strip("`").strip()
        if raw.startswith("json"):
            raw = raw[4:]

    # LLM kadang kirim: [a, b, c]  (JSON array)
    #           ATAU: a}\n{b}\n{c  (multiple JSON objects, kadang tanpa array)
    raw_clean = raw.strip()
    try:
        parsed = json.loads(raw_clean)
        if isinstance(parsed, list):
            hooks = parsed
        elif isinstance(parsed, dict):
            hooks = [parsed]
        else:
            hooks = []
    except json.JSONDecodeError:
        # Fallback: scan brace-balanced objects dari text mentah.
        hooks = []
        depth = 0
        start = -1
        for i, ch in enumerate(raw_clean):
            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start >= 0:
                        snippet = raw_clean[start:i+1]
                        try:
                            obj = json.loads(snippet)
                            if isinstance(obj, dict) and ("clip_id" in obj or "start" in obj):
                                hooks.append(obj)
                        except json.JSONDecodeError:
                            pass
                        start = -1

    # Clamp to 5
    hooks = hooks[:5]

    # Validate + normalize
    normalized = []
    for i, h in enumerate(hooks):
        if not isinstance(h, dict):
            continue
        normalized.append({
            "clip_id": int(h.get("clip_id", i + 1)),
            "start": float(h.get("start", 0)),
            "end": float(h.get("end", 0)),
            "hook_text": str(h.get("hook_text", "")),
            "viral_score": float(min(max(h.get("viral_score", 0.5), 0.0), 1.0)),
            "reason": str(h.get("reason", "")),
            "hashtags": h.get("hashtags", []),
            "thumbnail_caption": str(h.get("thumbnail_caption", "")),
            "alt_hook": str(h.get("alt_hook", "")),
        })

    log.info("Hook detection selesai dalam %.1fs: %d momen", elapsed, len(normalized))
    return normalized


def generate_meta(
    clips: list[dict],
    meta: dict,
    cfg: Config,
    hooks: list[dict] | None = None,
) -> dict:
    """Generate metadata LLM per clip (hashtag, caption, thumbnail).

    Return: dict {clip_id: {primary_hook, alt_hooks, hashtags, thumbnail_text, caption_body, audio_trend_hint}}
    """
    client, model, provider = _get_client(cfg)

    # Build clip metadata
    clip_metas = []
    for c in clips:
        cm = {
            "clip_id": c.get("id"),
            "source_start": c.get("start"),
            "source_end": c.get("end"),
            "duration": c.get("duration"),
            "heatmap_score": c.get("heatmap_score"),
        }
        # Attach hook if available
        if hooks:
            for h in hooks:
                if h.get("clip_id") == c.get("id"):
                    cm["hook"] = h.get("hook_text")
                    cm["viral_score"] = h.get("viral_score")
                    break
        clip_metas.append(cm)

    compact = json.dumps(clip_metas, indent=2, ensure_ascii=False)[:3000]
    prompt = META_PROMPT.replace("{clip_meta}", compact).replace("{clip_id}", str(len(clip_metas)))

    log.info("LLM meta generation via %s (%s)", provider, model)
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Kamu adalah TikTok/Shorts copywriter profesional. Jawab dalam JSON murni, tanpa markdown."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
        max_tokens=2000,
    )
    elapsed = time.time() - t0

    raw = resp.choices[0].message.content or "{}"
    if raw.startswith("```"):
        raw = raw.strip("`").strip()
        if raw.startswith("json"):
            raw = raw[4:]

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as e:
        log.warning("LLM meta return bukan JSON valid: %s", e)
        return {}

    if not isinstance(result, dict):
        return {}

    log.info("Meta generation selesai dalam %.1fs: %d clip", elapsed, len(result))
    return result


# ── Save/load helpers ─────────────────────────────────────────────────────────

def save_hooks(hooks: list[dict], out_dir: Path) -> Path:
    p = out_dir / "hooks.json"
    p.write_text(json.dumps(hooks, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def save_meta(meta: dict, out_dir: Path) -> Path:
    p = out_dir / "llm_meta.json"
    p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_hooks(out_dir: Path) -> list[dict]:
    p = out_dir / "hooks.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return []


def load_meta(out_dir: Path) -> dict:
    p = out_dir / "llm_meta.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}
