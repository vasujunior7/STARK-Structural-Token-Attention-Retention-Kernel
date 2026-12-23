#!/usr/bin/env bash
# Usage: ./build.sh <python> <kokoro_model_dir> <media_dir>     (needs manim, kokoro-onnx, soundfile, ffmpeg, LaTeX)
set -euo pipefail
PY=$1; MODELS=$2; MEDIA=$3; cd "$(dirname "$0")"
"$PY" tts.py "$MODELS"
for p in part1 part2; do "$PY" -m manim -r 1920,1080 --fps 30 --media_dir "$MEDIA" $p.py -a; done
"$PY" assemble.py "$MEDIA"
