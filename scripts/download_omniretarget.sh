#!/usr/bin/env bash
# The robot-object clips of the Hugging Face dataset omniretarget/OmniRetarget_Dataset (robot-object.zip, MIT licence;
# the motions are retargeted from OMOMO) at a pinned revision, checked against its sha256, unpacked into DIR (one
# *.npz per clip; the hoi family reads them from $OMNIRETARGET_DIR or task.data_dir). Needs the Hugging Face CLI
# (huggingface_hub) and unzip. The data is never part of this repository.
#
#   bash scripts/download_omniretarget.sh [DIR]     # DIR default $OMNIRETARGET_DIR, else data/omniretarget
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${1:-${OMNIRETARGET_DIR:-$ROOT/data/omniretarget}}"
REPO=omniretarget/OmniRetarget_Dataset
REV=135259130158f1cb1799e4ab9b6566c938285fc9
SHA=93001f298aec587cd2b0a79aa5553d264cf2148e5397d4aa4bb767a9d58041b3
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
if command -v hf >/dev/null; then
  hf download "$REPO" robot-object.zip --repo-type dataset --revision "$REV" --local-dir "$tmp" >/dev/null
else
  huggingface-cli download "$REPO" robot-object.zip --repo-type dataset --revision "$REV" --local-dir "$tmp" >/dev/null
fi
echo "$SHA  $tmp/robot-object.zip" | sha256sum -c --quiet -
mkdir -p "$DIR"
unzip -q -j -o "$tmp/robot-object.zip" '*.npz' -d "$DIR"
echo "OmniRetarget robot-object: $(find "$DIR" -maxdepth 1 -name '*.npz' | wc -l) clips in $DIR (licence: MIT)"
[[ "$DIR" -ef "${OMNIRETARGET_DIR:-$ROOT/data/omniretarget}" ]] ||
  echo "training and evaluation read \$OMNIRETARGET_DIR: export OMNIRETARGET_DIR=$DIR"
