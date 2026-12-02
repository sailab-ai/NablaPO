#!/usr/bin/env bash
# Patched MuJoCo Warp (patches/mujoco_warp/README.md): etaoxing/mujoco_warp at the head of its pull request #1
# (4af093f, on top of 357a75d), then patches 0001-0004 of this repository, the source-tree check, and an editable install
# into the active Python environment (nablapo.cli.setup_warp, also the nablapo-setup-warp entry point).
#
#   bash scripts/setup_mujoco_warp.sh [DEST] [--no-install]      # DEST default third_party/mujoco_warp
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/third_party/mujoco_warp"
ARGS=()
for a in "$@"; do
  case "$a" in
    --no-install) ARGS+=("$a") ;;
    *) DEST="$a" ;;
  esac
done
# the same code as the nablapo-setup-warp entry point of an installed nablapo (nablapo.cli.setup_warp)
PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "${PYTHON:-python}" -m nablapo.cli.setup_warp "$DEST" ${ARGS[@]+"${ARGS[@]}"}
