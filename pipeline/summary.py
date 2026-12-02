"""Stage 6: Buat summary.md per video (ringkasan semua klip + instruksi CapCut)."""
from __future__ import annotations

from pathlib import Path


def _fmt_mmss(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def write_summary(
    out_dir: Path,
    meta: dict,
    clips: list[dict],
    results: list[dict],
    llm_hooks: list[dict] | None = None,
    llm_meta: dict | None = None,
) -> Path:
    """Hasil: out_dir/summary.md"""
    p = out_dir / "summary.md"
    dur = meta.get("duration") or 0

    # Index hooks by clip_id
    hooks_by_id: dict[int, dict] = {}
    if llm_hooks:
        for h in llm_hooks:
            hooks_by_id[int(h.get("clip_id", 0))] = h

    lines = [
        "# Auto-Clip Summary",
        "",
        f"**Video**: {meta.get('title')}",
        f"**Channel**: {meta.get('channel') or meta.get('uploader')}",
        f"**Durasi**: {_fmt_mmss(dur)}",
        f"**Total klip**: {len(clips)}",
        "",
        "---",
        "",
    ]

    # Viral hooks section (if any)
    if llm_hooks:
        lines.append("## 🎯 Viral Hooks (LLM)")
        lines.append("")
        for h in llm_hooks:
            lines.append(f"### Clip {h['clip_id']:02d} — viral score {h['viral_score']:.2f}")
            lines.append(f"- **Hook**: {h['hook_text']}")
            lines.append(f"- **Alasan**: {h['reason']}")
            lines.append(f"- **Hashtag**: {', '.join(h['hashtags'])}")
            lines.append(f"- **Thumbnail**: {h['thumbnail_caption']}")
            lines.append(f"- **Alt hook**: {h['alt_hook']}")
            lines.append("")

    for r in results:
        cid = r["id"]
        sync = r["sync"]
        clip_num = int(cid.split("_")[1]) if "_" in cid else 0
        clip = next((c for c in clips if f"clip_{c['id']:02d}" == cid), None)
        lines.append(f"## {cid}")
        lines.append("")
        lines.append(f"- Waktu di video asli: {_fmt_mmss(sync['source_start'])} - {_fmt_mmss(sync['source_end'])}")
        lines.append(f"- Durasi klip: {sync['clip_duration']:.1f} dtk")
        lines.append(f"- Skor heatmap: {sync.get('heatmap_score')}")

        # LLM hook for this clip
        hook = hooks_by_id.get(clip_num)
        if hook:
            lines.append(f"- **Viral score**: {hook['viral_score']:.2f}")
            lines.append(f"- **Hook**: {hook['hook_text']}")
            lines.append(f"- **Hashtag**: {', '.join(hook['hashtags'])}")
            lines.append(f"- **Thumbnail text**: {hook['thumbnail_caption']}")

        # LLM meta for this clip
        if llm_meta:
            mkey = f"clip_{clip_num:02d}"
            m = llm_meta.get(mkey) or llm_meta.get(str(clip_num))
            if m:
                lines.append(f"- **Alt hooks**: {', '.join(m.get('alt_hooks', []))}")
                lines.append(f"- **Caption body**: {m.get('caption_body', '')}")
                lines.append(f"- **Audio trend hint**: {m.get('audio_trend_hint', '')}")

        lines.append("")
        lines.append("**File:**")
        for k, v in r["files"].items():
            lines.append(f"- {k}: `{v}`")
        lines.append("")
        lines.append("**Instruksi CapCut:**")
        lines.append(f"> {sync['capcut_instruction']}")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("Semua klip sudah dipotong & crop dari source yang sama, jadi timestamp-nya sinkron.")
    lines.append("Di CapCut: letakkan gameplay + facecam di track yang sama mulai 00:00, caption dari file .srt.")
    if llm_hooks:
        lines.append("")
        lines.append("Hasil LLM di atas adalah **saran** — edit & sesuaikan sebelum upload.")

    p.write_text("\n".join(lines), encoding="utf-8")
    return p
