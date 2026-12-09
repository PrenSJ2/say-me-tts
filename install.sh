#!/usr/bin/env bash
# One-step setup for say-me on a Mac (Apple Silicon recommended).
#
#     ./install.sh            # the default voice (ZONOS3-Mini, ~1.1 GB of weights)
#     ./install.sh --voxcpm   # also the original VoxCPM2 voice (4.6 GB more)
#
# Safe to re-run: every step is skipped if it's already done.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
VOXCPM_COMMIT=300e426   # the VoxCPM version this voice was trained and tested with
ZONOS_COMMIT=9fd14e514cdc2723495a39d65c940b01685c6e9b     # ZONOS3 runtime the voice was tested with
ZONOS_REVISION=727302c1cb61bee229a649d859ebb3e517da1a41   # Zyphra/ZONOS3-Mini weights, same
WITH_VOXCPM=0
LINK=1
for a in "$@"; do
  case "$a" in
    --voxcpm) WITH_VOXCPM=1 ;;
    --no-link) LINK=0 ;;   # for a repo that wraps this one and installs its own command
    *) echo "Unknown option: $a (options: --voxcpm, --no-link)" >&2; exit 2 ;;
  esac
done
# An existing VoxCPM install keeps being updated.
[ -f models/VoxCPM2/model.safetensors ] && WITH_VOXCPM=1

say()  { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
fail() { printf '\n\033[31mError:\033[0m %s\n' "$*" >&2; exit 1; }

[ "$(uname)" = "Darwin" ] || fail "This installer is for macOS."

# --- prerequisites -------------------------------------------------------------
PY=""
for c in python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(not (3,10) <= sys.version_info[:2] < (3,13))'; then
    PY="$c"; break
  fi
done
export PATH="$HOME/.local/bin:$PATH"   # where uv's own installer puts it
if [ -z "$PY" ] || ! command -v ffmpeg >/dev/null || ! command -v uv >/dev/null; then
  command -v brew >/dev/null || fail "Needs Python 3.10-3.12, ffmpeg and uv. Install Homebrew (https://brew.sh) and re-run."
  [ -z "$PY" ] && { say "Installing Python 3.11"; brew install python@3.11; PY="$(brew --prefix)/opt/python@3.11/bin/python3.11"; }
  command -v ffmpeg >/dev/null || { say "Installing ffmpeg"; brew install ffmpeg; }
  command -v uv >/dev/null || { say "Installing uv"; brew install uv; }
fi
echo "Python: $("$PY" --version)   ffmpeg: $(command -v ffmpeg)   uv: $(command -v uv)"

# --- ZONOS3 (the default voice engine) -----------------------------------------
if [ ! -d ZONOS3/.git ]; then
  say "Downloading ZONOS3"
  git clone --quiet https://github.com/Zyphra/ZONOS3.git ZONOS3
fi
git -C ZONOS3 checkout --quiet "$ZONOS_COMMIT"
git -C ZONOS3 submodule --quiet update --init third_party/fusealign-multilingual third_party/zyphra-textnorm
say "Installing ZONOS3's Python packages"
(cd ZONOS3 && uv sync --quiet --locked --package zonos3-mlx --group phonemize)

# --- VoxCPM (optional, the original voice) --------------------------------------
if [ "$WITH_VOXCPM" = 1 ]; then
  if [ ! -d VoxCPM/.git ]; then
    say "Downloading VoxCPM"
    git clone --quiet https://github.com/OpenBMB/VoxCPM.git VoxCPM
  fi
  git -C VoxCPM checkout --quiet "$VOXCPM_COMMIT"
fi

# --- Python environment --------------------------------------------------------
if [ ! -x .venv/bin/python ]; then
  say "Creating Python environment"
  "$PY" -m venv .venv
fi
say "Installing Python packages (first run takes a few minutes)"
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt
[ "$WITH_VOXCPM" = 1 ] && .venv/bin/pip install --quiet -e ./VoxCPM

# --- model weights -------------------------------------------------------------
if [ ! -f models/zonos3/gguf/backbone-ptq.gguf ] || [ ! -f models/zonos3/gguf/zac-keep2.gguf ] \
   || [ ! -f models/zonos3/gguf/steer.gguf ]; then
  say "Downloading the ZONOS3-Mini weights (1.1 GB, one time)"
  # Only the backbone, its decoder and the steering bundle (200 KB, for the voice's
  # liveliness controls): a voice's reference is stored pre-encoded, so the 5.6 GB
  # reference encoder isn't needed.
  HF_XET_HIGH_PERFORMANCE=1 .venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Zyphra/ZONOS3-Mini', revision='$ZONOS_REVISION', local_dir='models/zonos3', allow_patterns=['gguf/backbone-ptq.gguf', 'gguf/zac-keep2.gguf', 'gguf/steer.gguf'], max_workers=8)"
fi
say "Downloading the word-timing model (one time)"
.venv/bin/python -c "from faster_whisper.utils import download_model; download_model('small.en')" >/dev/null

if [ "$WITH_VOXCPM" = 1 ] && [ ! -f models/VoxCPM2/model.safetensors ]; then
  say "Downloading the VoxCPM2 base model (4.6 GB, one time)"
  echo "If it's slow: Ctrl-C and re-run later (it resumes), or copy models/VoxCPM2 from a Mac"
  echo "that already has it into this folder's models/ and re-run (the download is then skipped)."
  # Parallel chunked downloads; much faster than the default on a good connection.
  HF_XET_HIGH_PERFORMANCE=1 .venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('openbmb/VoxCPM2', local_dir='models/VoxCPM2', max_workers=16)"
fi

# --- the say-me command -------------------------------------------------------
[ "$LINK" = 1 ] || { say "Done."; exit 0; }
mkdir -p "$HOME/.local/bin"
ln -sf "$ROOT/bin/say-me" "$HOME/.local/bin/say-me"

say "Done."
case ":$PATH:" in
  *":$HOME/.local/bin:"*) echo "Next: make your voice (README, 'Make your voice'), then:  say-me \"Hello, this is my voice.\"" ;;
  *) echo "Add this line to ~/.zshrc, then open a new terminal:"
     echo '    export PATH="$HOME/.local/bin:$PATH"'
     echo "Or run it directly:  $ROOT/bin/say-me \"Hello, this is my voice.\"" ;;
esac
