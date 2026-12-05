#!/usr/bin/env bash
# Make an already-run Kaggle kernel public WITHOUT re-running it: re-push the exact folder it was pushed from,
# with "is_private": false, as a Quick Save (--no-run). No GPU quota is used.
# Usage: bash scripts/kaggle_make_public.sh <config dir> <pushed folder>
set -euo pipefail
CFG="$1"; SRC="$2"
T=$(mktemp -d); cp -r "$SRC"/. "$T/"
python3 - "$T/kernel-metadata.json" <<'EOF'
import json, sys
p = sys.argv[1]; m = json.load(open(p)); m["is_private"] = False; json.dump(m, open(p, "w"), indent=1)
print("public:", m["id"])
EOF
source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate kag
export KAGGLE_CONFIG_DIR="$CFG"
kaggle kernels push -p "$T" --no-run 2>&1 | tail -1
rm -rf "$T"
