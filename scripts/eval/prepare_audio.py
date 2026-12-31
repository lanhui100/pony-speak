#!/usr/bin/env python3
"""Prepare clean and realistic 16 kHz mono PCM evaluation audio via ffmpeg.

Converts raw WAVs in /tmp/pony-eval/audio/raw/ into:
  - /tmp/pony-eval/audio/clean/<id>.wav (16 kHz mono PCM s16le)
  - /tmp/pony-eval/audio/realistic/<id>.wav (1.15x tempo + bandpass + mild noise)
Writes /tmp/pony-eval/audio/manifest.jsonl.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_AUDIO_ROOT = Path("/tmp/pony-eval/audio")


def run_ffmpeg(args: list[str]) -> None:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({res.returncode}): {res.stderr.strip()}")


def prepare_one(src: Path, clean_dst: Path, realistic_dst: Path) -> None:
    # Clean: 16 kHz mono signed 16-bit PCM
    run_ffmpeg(["-i", str(src), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(clean_dst)])

    # Realistic: 1.15x tempo + mild speech bandpass (120-6800 Hz) + subtle low-level noise
    run_ffmpeg(
        [
            "-i",
            str(src),
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=color=pink:amplitude=0.008:sample_rate=16000",
            "-filter_complex",
            "[0:a]aresample=16000,aformat=channel_layouts=mono,atempo=1.15,"
            "highpass=f=120,lowpass=f=6800[sig];"
            "[sig][1:a]amix=inputs=2:duration=first:dropout_transition=0[out]",
            "-map",
            "[out]",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(realistic_dst),
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare clean & realistic eval WAVs.")
    parser.add_argument("--audio-root", type=Path, default=DEFAULT_AUDIO_ROOT)
    args = parser.parse_args()

    raw_dir = args.audio_root / "raw"
    clean_dir = args.audio_root / "clean"
    realistic_dir = args.audio_root / "realistic"
    manifest_path = args.audio_root / "manifest.jsonl"

    clean_dir.mkdir(parents=True, exist_ok=True)
    realistic_dir.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(raw_dir.glob("*.wav")) if raw_dir.exists() else []
    entries: list[dict] = []
    for src in raw_files:
        cid = src.stem
        clean_dst = clean_dir / f"{cid}.wav"
        realistic_dst = realistic_dir / f"{cid}.wav"
        prepare_one(src, clean_dst, realistic_dst)
        entries.append(
            {
                "id": cid,
                "raw": str(src),
                "clean": str(clean_dst),
                "realistic": str(realistic_dst),
                "sample_rate": 16000,
                "channels": 1,
                "realistic_tempo": 1.15,
            }
        )

    manifest_path.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + ("\n" if entries else ""),
        encoding="utf-8",
    )
    print(json.dumps({"raw_count": len(raw_files), "manifest": str(manifest_path)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
