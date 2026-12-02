"""Stage 5: Generate caption .srt dari transcript, dipotong per klip.

Timestamp SRT dihitung ulang dari 00:00 klip, bukan timestamp video asli.
CapCut meletakkan .srt di awal klip, jadi offset source harus dibuang.
"""
from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


def _fmt_ts(sec: float) -> str:
    """Detik -> HH:MM:SS,mmm (format SRT)."""
    sec = max(0.0, sec)
    total_ms = int(round(sec * 1000))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def clip_srt(transcript: dict, start: float, end: float, max_words_per_line: int = 8) -> str:
    """Buat konten SRT untuk rentang [start, end] dari word-level transcript.

    Waktu di file dimulai dari 00:00 relatif terhadap `start` klip.
    """
    words = transcript.get("words", [])
    in_range = [w for w in words if w["end"] > start and w["start"] < end]
    if not in_range:
        return ""

    lines: list[list[dict]] = []
    current: list[dict] = []
    for w in in_range:
        current.append(w)
        if len(current) >= max_words_per_line:
            lines.append(current)
            current = []
    if current:
        lines.append(current)

    entries = []
    n = 1
    for ln in lines:
        t_start = max(ln[0]["start"], start) - start
        t_end = min(ln[-1]["end"], end) - start
        if t_end <= t_start:
            continue
        text = " ".join(w["text"].strip() for w in ln).strip()
        if not text:
            continue
        entries.append(f"{n}\n{_fmt_ts(t_start)} --> {_fmt_ts(t_end)}\n{text}\n")
        n += 1
    return "\n".join(entries)


def write_srt(transcript: dict, clip: dict, out_path: Path) -> Path:
    srt = clip_srt(transcript, clip["start"], clip["end"])
    out_path.write_text(srt, encoding="utf-8")
    return out_path


def srt_content_for_clip(transcript: dict, clip: dict) -> str:
    """Kembalikan konten SRT (untuk preview / debug)."""
    return clip_srt(transcript, clip["start"], clip["end"])
