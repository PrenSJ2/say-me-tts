#!/usr/bin/env bash
# Remove things say-me no longer needs. Shows what it will delete and asks first.
#
#     ./cleanup.sh                 # the old VoxCPM2 engine: its model (4.6 GB), source, and
#                                  # PyTorch etc. in .venv (rebuilt without them)
#     ./cleanup.sh --checkpoints   # also old training runs (checkpoints/, eval/)
#     ./cleanup.sh --all           # uninstall say-me completely (everything install.sh made)
#     ./cleanup.sh --dry-run       # only show what would go
#     ./cleanup.sh --yes           # don't ask
#
# Never deletes your recordings (data/) or your voice (voices/).
# Changed your mind? ./install.sh --voxcpm puts the old engine back.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

CHECKPOINTS=0; ALL=0; DRY=0; YES=0
for a in "$@"; do
  case "$a" in
    --checkpoints) CHECKPOINTS=1 ;;
    --all) ALL=1; CHECKPOINTS=1 ;;
    --dry-run) DRY=1 ;;
    --yes|-y) YES=1 ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $a (see ./cleanup.sh --help)" >&2; exit 2 ;;
  esac
done

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
size() { du -sh "$1" 2>/dev/null | cut -f1; }

REMOVE=()   # paths to delete
REBUILD_VENV=0
add() { [ -e "$1" ] || [ -L "$1" ] && REMOVE+=("$1") || true; }

# The old engine.
add VoxCPM
[ "$ALL" = 1 ] || add models/VoxCPM2   # --all removes models/ as a whole
add "$HOME/.cache/huggingface/hub/models--openbmb--VoxCPM2"
if [ "$ALL" = 0 ] && [ -x .venv/bin/python ] && .venv/bin/python -c 'import voxcpm' 2>/dev/null; then
  REBUILD_VENV=1
fi

if [ "$CHECKPOINTS" = 1 ]; then
  add checkpoints
  add eval
fi

LINK="$HOME/.local/bin/say-me"
if [ "$ALL" = 1 ]; then
  add ZONOS3
  add models
  add .venv
  add .cache
  # Only the command link if it points at this checkout.
  if [ -L "$LINK" ] && [ "$(readlink "$LINK")" = "$ROOT/bin/say-me" ]; then add "$LINK"; fi
fi

if [ "${#REMOVE[@]}" = 0 ] && [ "$REBUILD_VENV" = 0 ]; then
  echo "Nothing to clean up."
  exit 0
fi

echo "This will remove:"
for p in ${REMOVE[@]+"${REMOVE[@]}"}; do printf '  %-8s %s\n' "$(size "$p")" "$p"; done
[ "$REBUILD_VENV" = 1 ] && printf '  %-8s %s\n' "~2G" ".venv packages for VoxCPM (PyTorch etc.); .venv is rebuilt with only what say-me needs"
echo "Kept: data/ (your recordings) and voices/ (your voice)."
[ "$ALL" = 1 ] && echo "After this, ./install.sh sets say-me up again."

[ "$DRY" = 1 ] && { echo "(dry run, nothing removed)"; exit 0; }
if [ "$YES" = 0 ]; then
  read -r -p "Go ahead? [y/N] " ok
  case "$ok" in y|Y|yes|YES) ;; *) echo "Nothing removed."; exit 0 ;; esac
fi

# A running voice server holds files open in ZONOS3/ and models/.
[ "$ALL" = 1 ] && pkill -f 'zonos3_mlx' 2>/dev/null || true

if [ "$REBUILD_VENV" = 1 ]; then
  PY="$(.venv/bin/python -c 'import sys; print(sys._base_executable)')"
fi
for p in ${REMOVE[@]+"${REMOVE[@]}"}; do
  say "Removing $p"
  rm -rf "$p"
done

if [ "$REBUILD_VENV" = 1 ]; then
  say "Rebuilding .venv without VoxCPM"
  rm -rf .venv
  "$PY" -m venv .venv
  .venv/bin/pip install --quiet --upgrade pip
  .venv/bin/pip install --quiet -r requirements.txt
fi

say "Done."
