# AutoCLip

Pipeline Python + Web UI yang memotong klip terbaik dari video YouTube panjang (live >2 jam, VOD, podcast) memakai **heatmap YouTube + jeda bicara**, crop **gameplay & facecam**, dan generate **caption .srt siap pakai di CapCut**.

## Fitur

- **Heatmap-based clip selection**: ambil zona paling banyak diputar ulang penonton, bukan asal potong.
- **Speech-pause snapping**: setiap potongan di-snap ke jeda kata (dari transkripsi Whisper) supaya tidak memotong kalimat di tengah.
- **Dual crop**: setiap klip diekspor sebagai 2 video (gameplay + facecam) dalam rasio 9:16, siap di-stack di timeline CapCut.
- **Word-level captions (.srt)**: timestamp SRT dihitung ulang dari 00:00 klip, jadi langsung bisa diimpor ke CapCut tanpa offset manual.
- **Sync metadata (sync.json)**: tiap klip punya file `sync.json` berisi source range, heatmap score, daftar file, dan instruksi CapCut.
- **Per-streamer presets**: edit `presets/{nama}.yaml` sekali, dipakai di semua video streamer itu.
- **Web UI (Streamlit)**: dashboard di browser — paste URL, pilih preset, klik Start, progress per stage, download hasil.

## Persyaratan

- Python 3.10+
- FFmpeg 7.x+ (Windows x64). Bisa di-unduh otomatis via `python setup.py`, atau pasang manual lalu atur `config.yaml`.

## Install

```bash
# 1. Clone repo
git clone https://github.com/<username>/autoclip
cd autoclip

# 2. Buat venv + install deps
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
pip install -r requirements.txt

# 3. Download FFmpeg (skippable kalau sudah ada di PATH)
python setup.py

# 4. (Opsional) Test pipeline CLI
python -m pipeline.run "https://www.youtube.com/watch?v=XXXX" --streamer windah_basudara --preset live_game -v
```

## ☁️ Cloud Transcription (9router / Groq / OpenAI)

Pipeline bisa pakai **9router** (smart router OpenAI-compatible, gratis + auto-fallback), **Groq API** (gratis, ~50x realtime), atau **OpenAI API** (berbayar, ~1x realtime) untuk transkripsi, bukan hanya `faster-whisper` lokal. Ini sangat membantu kalau laptop low-spec (i3, 8-16GB RAM, no GPU) karena transkripsi video 4 jam selesai dalam **~5-10 menit** (bukan 1-8 jam di CPU).

### Setup 9Router (Recommended)

9router adalah smart proxy yang ngematin 60+ provider di satu endpoint OpenAI-compatible dengan auto-fallback 3-tier.

```bash
# 1. Install 9router
npm install -g 9router
9router

# 2. Dashboard buka otomatis di localhost:20128
#    → Connect providers (Groq, OpenAI, DeepSeek, agnes, dll.)
#    → Copy API key

# 3. Set env var (atau bikin file .env di root proyek)
# PowerShell:
$env:ROUTER_API_KEY = "sk-your-9router-key"
# atau salin .env.example → .env lalu isi:
cp .env.example .env

# 4. config.yaml sudah default ke 9router
transcribe:
  provider: "9router"
  9router:
    api_key_env: "ROUTER_API_KEY"
    model: "whisper-large-v3-turbo"   # STT (butuh credential Groq/OpenAI di 9router)
    base_url: "http://localhost:20128/v1"
llm:
  provider: "9router"
  model: "agnes/agnes-3.0-flash"      # LLM chat (hook detection + meta)
```

> **Catatan:** 9router hanya route STT (Whisper) ke provider yang sudah connect (Groq/OpenAI).
> Kalau Groq/OpenAI belum ada credential di dashboard 9router, STT otomatis fallback ke `local`
> (faster-whisper CPU). LLM hook detection tetap jalan via model chat yang tersedia (agnes, claude, gpt, dll.).

**Keunggulan 9router:**
- Auto-fallback 3-tier: Groq → OpenAI → DeepSeek → free tier
- Quota tracking real-time
- Bisa pakai subscription yang sudah ada (Claude Code, Gemini CLI, dll.)
- **$0/bulan** kalau semua tier free (Gemini CLI, iFlow, Qwen, Kiro)

### Setup Groq (Alternatif)

1. Buat akun di [console.groq.com](https://console.groq.com) (gratis).
2. Buat API key di **API Keys**.
3. Set environment variable:
   ```bash
   $env:GROQ_API_KEY = "gsk_..."  # PowerShell
   ```
4. config.yaml:
   ```yaml
   transcribe:
     provider: "groq"
   ```

### Setup OpenAI

1. Buat API key di [platform.openai.com](https://platform.openai.com).
2. Set `OPENAI_API_KEY`.
3. config.yaml:
   ```yaml
   transcribe:
     provider: "openai"
   ```

### Perbandingan Provider

| Provider | Kecepatan (video 4 jam) | Akurasi | Biaya |
|---|---|---|---|
| `local` (faster-whisper `tiny`) | ~1-1.5 jam | Sedang | Gratis |
| `9router` (default) | **~5-10 menit** | Tinggi | **$0** (tier free) atau ~$0.006/menit |
| `groq` (`whisper-large-v3-turbo`) | ~5-10 menit | Tinggi | Gratis (rate limit) |
| `openai` (`whisper-1`) | ~1x realtime (upload) | Tinggi | $0.006/menit |

### CLI Override

```bash
python -m pipeline.run "URL" --provider 9router   # default
python -m pipeline.run "URL" --provider groq
python -m pipeline.run "URL" --provider openai
python -m pipeline.run "URL" --provider local
```

### Web UI

Di dashboard Streamlit, pilih provider lewat radio button **Provider Transkripsi** di bawah **Whisper Model**.

## Cara Pakai

### Opsi A: Web UI (direkomendasikan)

```bash
# Jalankan server
venv\Scripts\streamlit.exe run web/app.py
# atau:
python -m streamlit run web/app.py
```

Buka browser di `http://localhost:8501`. Paste URL YouTube, pilih preset + Whisper model, klik **Start Pipeline**. Progress per stage + hasil (download button) muncul di halaman yang sama.

### Opsi B: CLI

```bash
python -m pipeline.run "https://www.youtube.com/watch?v=XXXX" \
    --streamer windah_basudara \
    --preset live_game \
    --whisper-model tiny \
    -v
```

Flag:
- `--streamer` nama folder preset (default `windah_basudara`)
- `--preset` nama preset di YAML (default `live_game`)
- `--mode both|gameplay_only|facecam_only` (default `both`)
- `--whisper-model` override model Whisper (`tiny`/`base`/`small`/`medium`/`large-v3`)
- `--provider` provider transkripsi (`local`/`groq`/`openai`/`9router`, default dari config.yaml)
- `-v` log detail

## Struktur Output

```
output/{video_id}/
  metadata.json
  heatmap.json
  chapters.json
  source.mp4
  transcript.json
  clips.json
  clips/clip_01/
    source.mp4
    gameplay.mp4
    facecam.mp4
    clip_01.srt
    sync.json
  summary.md
```

`summary.md` merangkum semua klip + instruksi sinkronisasi untuk CapCut.

## Konfigurasi

Semua parameter ada di `config.yaml`:
- `clips.max_clips`, `clips.default_duration`, `clips.min_duration`, `clips.max_duration`
- `clips.heatmap_threshold` (nilai 0-1, marker di atas nilai ini dianggap zona panas)
- `clips.snap_to_pause`, `clips.min_pause`
- `whisper.model`, `whisper.language`, `whisper.device`, `whisper.compute_type`
- `transcribe.provider`, `transcribe.groq.model`, `transcribe.openai.model`, `transcribe.9router.*`
- `llm.provider`, `llm.model`, `llm.api_base`, `llm.api_key_env` (hook detection + meta)
- `export.mode`, `export.keep_source`
- `ffmpeg.bin_dir`
- `presets.dir`

## Preset Crop

`presets/{streamer}.yaml` menyimpan koordinat crop per streamer. `presets/global.yaml` jadi fallback.

```yaml
live_game:
  gameplay: {x: 0, y: 0, w: 1920, h: 1080}
  facecam:  {x: 1600, y: 900, w: 320, h: 180}
```

Nilai `x`, `y`, `w`, `h` dalam piksel pada resolusi source (asumsi 1920x1080). Kalau `facecam` di-set null / `x: null`, pipeline otomatis jatuh ke `gameplay_only` dan minta edit preset.

## Integrasi CapCut

1. Impor `gameplay.mp4` dan `facecam.mp4` dari satu klip ke timeline CapCut, letakkan di track terpisah, sama-sama mulai di 00:00.
2. Impor `clip_NN.srt` ke track caption. Karena SRT sudah relatif ke 00:00 klip, caption akan sinkron tanpa offset.
3. Lihat `sync.json` per klip untuk cek source range (start/end detik di video asli) dan heatmap score-nya.
4. `summary.md` di root output merangkum semua klip sekaligus.

## Pipeline Stages

| Stage | Modul | Fungsi |
|---|---|---|
| 1 | `download.py` | probe metadata + heatmap, download 1080p source |
| 2 | `transcribe.py` | faster-whisper (default `id`, model `small`) → `transcript.json` (word-level). Provider: `local` (CPU) / `groq` (cloud) / `openai` (cloud) / `9router` (smart router). |
| 3 | `select_clips.py` | zona panas dari heatmap → potong jadi klip → snap ke jeda bicara → dedup overlap → `clips.json` |
| 4 | `cut_clips.py` | potong source per klip, crop gameplay & facecam ke 9:16 |
| 5 | `captions.py` | buat `.srt` per klip (timestamp relatif) |
| 5.5 | `llm_hooks.py` | **LLM** deteksi momen viral (hook score, hashtag, thumbnail caption, alt hook) via 9router/Groq/OpenAI. Output: `hooks.json` + `llm_meta.json`. |
| 6 | `summary.py` | tulis `summary.md` + `sync.json` (termasuk viral score + hashtag kalau LLM aktif) |
| 7 | `run.py` | entry point TUI (rich), orkestrasi semua stage |
| 8 | `web/app.py` | entry point Web (Streamlit), orkestrasi + progress UI |

## Spek Laptop yang Disarankan

| Level | CPU | RAM | GPU | Estimasi (Whisper `small`, video 4 jam) |
|---|---|---|---|---|
| Minimum | i3 dual-core | 8 GB | — | 40-60 menit |
| Nyaman (rekomendasi) | 6-core i5/i7 | 16 GB | NVIDIA 6 GB+ | 8-15 menit |
| Pro | 8-core i7/M2+ | 32 GB | NVIDIA 12 GB+ | 5-10 menit (bisa `large-v3`) |

GPU NVIDIA bikin Whisper 5-10x lebih cepat (faster-whisper mendukung offload ke GPU via CTranslate2).

## Catatan

- **Heatmap kosong**: kalau video tidak punya heatmap (mis. video baru / privasi), pipeline lanjut tanpa skor heatmap. Klip tetap dipilih via jeda bicara dan durasi default.
- **Whisper CPU**: model `small` di CPU int8 bisa memakan waktu beberapa menit untuk video 2 jam. Ubah ke `whisper.model: tiny` kalau ingin cepat, atau `medium`/`large-v3` untuk akurasi lebih baik. Untuk laptop low-spec (i3, no GPU), pakai `transcribe.provider: groq` — video 4 jam selesai dalam ~5-10 menit dengan akurasi tinggi. Lihat bagian **Cloud Transcription** di atas.
- **LLM hook detection + viral scoring**: konfigurasi `llm.provider: 9router` (default) → deteksi momen viral dari transkripsi + heatmap (hook score, hashtag, thumbnail caption, alt hook). Dijalankan sekali per video (~2-5 detik via 9router free tier). Lihat `output/{video_id}/llm_meta.json` untuk hasil lengkap. — Sebelumnya MVP, sekarang diimplementasikan penuh.
- **Source 4.8 GB per live 4 jam**: siapkan disk headroom ~15-20 GB per video yang diproses.
