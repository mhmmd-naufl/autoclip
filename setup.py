"""Setup script: unduh FFmpeg essentials ke tools/ffmpeg/bin."""
from __future__ import annotations

import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOOL_DIR = ROOT / "tools" / "ffmpeg"
BIN_DIR = TOOL_DIR / "bin"
URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
ARCHIVE = TOOL_DIR / "ffmpeg-release-essentials.zip"


def _find_ffmpeg() -> Path | None:
    """Cari ffmpeg yang sudah terpasang."""
    for name in ("ffmpeg", "ffmpeg.exe"):
        p = BIN_DIR / name
        if p.exists():
            return p
    return None


def main() -> None:
    found = _find_ffmpeg()
    if found:
        print(f"FFmpeg sudah ada di {found}")
        return

    TOOL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Mengunduh FFmpeg essentials dari {URL}")
    print("Ini ~110 MB, harap tunggu...")

    with urllib.request.urlopen(URL, timeout=120) as resp, open(ARCHIVE, "wb") as out:
        shutil.copyfileobj(resp, out)
    print(f"Selesai unduh: {ARCHIVE.stat().st_size / 1024 / 1024:.1f} MB")

    print("Mengekstrak...")
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as z:
        for name in z.namelist():
            base = Path(name).name
            if base in ("ffmpeg", "ffprobe", "ffmpeg.exe", "ffprobe.exe") and not name.endswith("/"):
                z.extract(name, TOOL_DIR)
        # Struktur dalam zip: ffmpeg-x.x/bin/ffmpeg.exe
        for d in TOOL_DIR.iterdir():
            if d.is_dir() and (d / "bin").is_dir():
                for f in (d / "bin").iterdir():
                    if f.name in ("ffmpeg", "ffprobe", "ffmpeg.exe", "ffprobe.exe"):
                        shutil.move(str(f), str(BIN_DIR / f.name))
                (d / "bin").rmdir() if not any((d / "bin").iterdir()) else None
                break

    if not _find_ffmpeg():
        print(f"Gagal mengekstrak ffmpeg. Cek manual di {TOOL_DIR}")
        sys.exit(1)

    ARCHIVE.unlink(missing_ok=True)
    print(f"FFmpeg siap di {BIN_DIR}")
    print("Jalankan pipeline dengan: python -m pipeline.run <url>")


if __name__ == "__main__":
    main()
