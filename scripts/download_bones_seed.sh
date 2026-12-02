#!/usr/bin/env bash
# BONES-SEED for the tracking task (task.dataset = "bones_seed"): the G1 retargets (g1.tar.gz, 23.5 GB) and the metadata
# of the gated Hugging Face dataset bones-studio/seed at a pinned revision, checked against scripts/bones_seed.sha256,
# then converted to the compact library DATA_DIR/bones_seed_raw_compact.npz (13.7 GB) by nablapo.tasks.tracking.bones_seed
# (the CSVs are read straight from the tarball; nothing is extracted).
#
# Access must be granted to your Hugging Face account (accept the dataset terms, then `hf auth login`). The dataset is
# licensed for academic, non-commercial use and must not be redistributed: keep DATA_DIR, the library and per-motion
# results out of any public place. The conversion runs on the CPU with WORKERS processes (default: all cores), about
# 4 h on 48 cores, with about 30 GB of memory for the converted clips plus a few hundred MB per worker. Disk: 23.5 GB
# for the tarball and 13.7 GB for the library. The conversion fails unless the library's clip count, frame count and
# hashes are the ones of the reported library. Train with task.data_dir = DATA_DIR or $BONES_SEED_DIR = DATA_DIR.
#
#   bash scripts/download_bones_seed.sh DATA_DIR [WORKERS]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
D="${1:?usage: download_bones_seed.sh DATA_DIR [WORKERS]}"
WORKERS="${2:-0}"
PY="${PYTHON:-python}"
REV=2f59b2077b9da34dd4e43618e705c7cb962c9a66
mkdir -p "$D"
files=(g1.tar.gz README.md LICENSE.md metadata/seed_metadata_v004.csv)
if command -v hf >/dev/null; then
  hf download bones-studio/seed "${files[@]}" --repo-type dataset --revision "$REV" --local-dir "$D"
else
  huggingface-cli download bones-studio/seed "${files[@]}" --repo-type dataset --revision "$REV" --local-dir "$D"
fi
(cd "$D" && grep -v '^#' "$ROOT/scripts/bones_seed.sha256" | sha256sum -c --quiet -)
"$PY" -m nablapo.tasks.tracking.bones_seed convert --src "$D/g1.tar.gz" --out "$D" --workers "$WORKERS"
echo "BONES-SEED library: $D/bones_seed_raw_compact.npz (train with task.data_dir = \"$D\" or BONES_SEED_DIR=$D)"
echo "$D/g1.tar.gz (23.5 GB) is no longer needed and can be deleted"
