#!/usr/bin/env bash
# The clips of the dexhand demos (configs/demos/dexhand_*.toml) from the Hugging Face dataset retarget/retarget_full
# (the retargeted hand-object dataset of SPIDER) at a pinned revision: the files listed in scripts/dexhand.sha256 (the
# kinematic trajectories, their scenes and the meshes the scenes load, 20 MB), checked against it and placed under DIR
# with the dataset's own layout (the dexhand family reads them from $DEXHAND_DIR or task.data_dir). Needs the Hugging
# Face CLI (huggingface_hub).
#
# The dataset card declares the Apache License 2.0 and states that the upstream datasets and the third-party robot and
# object assets keep their own terms, which the release does not relicense; it names no terms for the sources of
# these clips. Check that your use is covered. The data is never part of this repository.
#
#   bash scripts/download_dexhand.sh [DIR]     # DIR default $DEXHAND_DIR, else data/dexhand
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${1:-${DEXHAND_DIR:-$ROOT/data/dexhand}}"
REPO=retarget/retarget_full
REV=1bb88b0c32b33eb868def58333a516ad2f2aba30
LIST="$ROOT/scripts/dexhand.sha256"
mapfile -t files < <(grep -v '^#' "$LIST" | awk '{print $2}')
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
if command -v hf >/dev/null; then
  hf download "$REPO" "${files[@]}" --repo-type dataset --revision "$REV" --local-dir "$tmp" >/dev/null
else
  huggingface-cli download "$REPO" "${files[@]}" --repo-type dataset --revision "$REV" --local-dir "$tmp" >/dev/null
fi
(cd "$tmp" && grep -v '^#' "$LIST" | sha256sum -c --quiet -)
mkdir -p "$DIR"
cp -R "$tmp/processed" "$DIR"/
(cd "$DIR" && grep -v '^#' "$LIST" | sha256sum -c --quiet -)
echo "dexhand demo clips: ${#files[@]} files in $DIR match scripts/dexhand.sha256 (dataset card: Apache-2.0;" \
     "upstream data and assets keep their own terms)"
[[ "$DIR" -ef "${DEXHAND_DIR:-$ROOT/data/dexhand}" ]] ||
  echo "training and evaluation read \$DEXHAND_DIR: export DEXHAND_DIR=$DIR"
