"""Stage 3: Pilih segmen klip dari heatmap + jeda bicara.

Marker heatmap di atas ambang digabung jadi zona panas. Tiap zona dipotong
jadi klip 20-120 dtk. Skor = mean heatmap zona * sqrt(durasi zona), lalu
klip diurutkan skor dan dibuang yang overlap.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

log = logging.getLogger(__name__)


def _merge_clusters(heatmap: list[dict], max_gap: float = 10.0, threshold: float = 0.4) -> list[dict]:
    """Pilih marker yang >= threshold, lalu gabung yang berurutan jadi cluster.

    Threshold memecah aliran marker kontinu jadi zona panas terpisah.
    Kalau tidak ada yang lolos, ambil 30% nilai tertinggi.
    """
    hot = [m for m in heatmap if m["value"] >= threshold]
    if not hot:
        vals = sorted((m["value"] for m in heatmap), reverse=True)
        if vals:
            threshold = vals[max(0, len(vals) // 3 - 1)]
            hot = [m for m in heatmap if m["value"] >= threshold]
        if not hot:
            return []

    clusters = []
    current = {
        "start": hot[0]["start_time"],
        "end": hot[0]["end_time"],
        "values": [hot[0]["value"]],
    }
    for m in hot[1:]:
        gap = m["start_time"] - current["end"]
        if gap <= max_gap:
            current["end"] = m["end_time"]
            current["values"].append(m["value"])
        else:
            clusters.append(current)
            current = {"start": m["start_time"], "end": m["end_time"], "values": [m["value"]]}
    clusters.append(current)
    for c in clusters:
        c["duration"] = c["end"] - c["start"]
        c["mean"] = sum(c["values"]) / len(c["values"])
        c["peak"] = max(c["values"])
        c.pop("values")
    return clusters


def _snap_to_pause(start: float, end: float, words: list[dict], min_pause: float = 0.3) -> tuple[float, float]:
    """Geser start/end ke jeda antar kata terdekat (>= min_pause detik).

    Start mundur ke jeda sebelumnya, end maju ke jeda sesudahnya, supaya
    potongan tidak memotong kata. Maksimal geser 5 detik.
    """
    if not words:
        return start, end

    def nearest_pause_before(t: float) -> float:
        best = t
        for i in range(len(words) - 1, 0, -1):
            gap_start = words[i - 1]["end"]
            gap_end = words[i]["start"]
            if gap_end <= t and (gap_end - gap_start) >= min_pause:
                best = (gap_start + gap_end) / 2.0
                break
        return best

    def nearest_pause_after(t: float) -> float:
        best = t
        for i in range(len(words) - 1):
            gap_start = words[i]["end"]
            gap_end = words[i + 1]["start"]
            if gap_start >= t and (gap_end - gap_start) >= min_pause:
                best = (gap_start + gap_end) / 2.0
                break
        return best

    new_start = nearest_pause_before(start)
    new_end = nearest_pause_after(end)
    if abs(new_start - start) > 5.0:
        new_start = start
    if abs(new_end - end) > 5.0:
        new_end = end
    if new_end <= new_start:
        return start, end
    return new_start, new_end


def _slice_cluster(cluster: dict, default_dur: float, min_dur: float, max_dur: float) -> list[dict]:
    """Potong cluster jadi klip berdurasi default (atau beberapa jika cluster panjang).

    Zona yang lebih pendek dari min_dur diexpand jadi min_dur dari titik tengah,
    lalu di-clamp ke durasi video.
    """
    clips = []
    cdur = cluster["duration"]
    if cdur <= max_dur:
        target = min(max_dur, max(min_dur, cdur))
        mid = (cluster["start"] + cluster["end"]) / 2.0
        start = mid - target / 2.0
        # Clamp ke durasi video
        dur = cluster.get("video_duration")
        if dur:
            start = max(0.0, start)
            end = min(start + target, dur)
            start = max(0.0, end - target) if end - start < target else start
        clips.append({"start": start, "end": start + target})
        return clips

    n = max(1, int(cdur // default_dur))
    step = cdur / n
    for i in range(n):
        start = cluster["start"] + i * step
        end = min(start + default_dur, cluster["end"])
        if end - start >= min_dur * 0.5:
            clips.append({"start": start, "end": end})
    return clips


def select_clips(
    heatmap: list[dict],
    transcript: dict,
    cfg,
    max_clips: int | None = None,
) -> list[dict]:
    """Kembalikan daftar klip terpilih, diurutkan skor lalu waktu.

    Setiap klip: {id, start, end, duration, heatmap_score, peak, cluster_id}
    """
    max_clips = max_clips or int(cfg.get("clips.max_clips", 15))
    default_dur = float(cfg.get("clips.default_duration", 30))
    min_dur = float(cfg.get("clips.min_duration", 20))
    max_dur = float(cfg.get("clips.max_duration", 120))
    merge_gap = float(cfg.get("clips.merge_gap", 10))
    threshold = float(cfg.get("clips.heatmap_threshold", 0.4))
    snap = bool(cfg.get("clips.snap_to_pause", True))
    min_pause = float(cfg.get("clips.min_pause", 0.3))

    clusters = _merge_clusters(heatmap, merge_gap, threshold=threshold)
    if not clusters:
        log.warning("Heatmap kosong, tidak ada klip")
        return []
    # Simpan durasi video dari heatmap (marker terakhir end_time) untuk clamp
    video_duration = heatmap[-1]["end_time"] if heatmap else None
    for c in clusters:
        c["video_duration"] = video_duration

    words = transcript.get("words", [])
    candidates: list[dict] = []
    for ci, c in enumerate(clusters):
        # Zona panjang dan panas menang dari puncak singkat yang sama nilainya.
        zone_score = c["mean"] * math.sqrt(max(c["duration"], 1.0))
        for sl in _slice_cluster(c, default_dur, min_dur, max_dur):
            s, e = sl["start"], sl["end"]
            if snap and words:
                s, e = _snap_to_pause(s, e, words, min_pause)
            dur = e - s
            if dur < min_dur * 0.5 or dur > max_dur + 5.0:
                continue
            candidates.append(
                {
                    "id": len(candidates) + 1,
                    "start": round(s, 2),
                    "end": round(e, 2),
                    "duration": round(dur, 2),
                    "heatmap_score": round(zone_score, 4),
                    "peak": round(c["peak"], 4),
                    "cluster_id": ci,
                }
            )

    candidates.sort(key=lambda x: x["heatmap_score"], reverse=True)
    # Satu zona panas tidak boleh menelan seluruh kuota. Sisa slot diisi
    # putaran berikutnya, jadi zona lain tetap kebagian.
    per_zone = max(1, max_clips // max(len(clusters), 1))
    accepted: list[dict] = []
    zone_count: dict[int, int] = {}

    def _overlaps(c: dict) -> bool:
        for a in accepted:
            os_ = max(c["start"], a["start"])
            oe = min(c["end"], a["end"])
            inter = max(0.0, oe - os_)
            if inter > 0.5 * min(c["duration"], a["duration"]):
                return True
        return False

    for c in candidates:
        if zone_count.get(c["cluster_id"], 0) >= per_zone:
            continue
        if _overlaps(c):
            continue
        accepted.append(c)
        zone_count[c["cluster_id"]] = zone_count.get(c["cluster_id"], 0) + 1
        if len(accepted) >= max_clips:
            break
    if len(accepted) < max_clips:
        for c in candidates:
            if _overlaps(c):
                continue
            accepted.append(c)
            if len(accepted) >= max_clips:
                break

    accepted.sort(key=lambda x: x["start"])
    for i, c in enumerate(accepted, start=1):
        c["id"] = i
        c.pop("video_duration", None)
    log.info("Pilih %d klip dari %d kandidat", len(accepted), len(candidates))
    return accepted


def save_clips(clips: list[dict], out_dir: Path) -> Path:
    p = out_dir / "clips.json"
    p.write_text(json.dumps(clips, indent=2, ensure_ascii=False), encoding="utf-8")
    return p
