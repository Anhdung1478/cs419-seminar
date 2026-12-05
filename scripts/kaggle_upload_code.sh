#!/usr/bin/env bash
# Upload our scripts/, src/, patches/ (flat) as the private Kaggle dataset anhdung147/rlt-code
# (input of kaggle/rlt/rlt_job.py). Re-run after code changes to publish a new version.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
U="$REPO/work/kaggle_upload/rlt-code"; rm -rf "$U"; mkdir -p "$U"
cp "$REPO"/scripts/*.sh "$REPO"/src/*.py "$REPO"/patches/*.patch "$U/"
cat > "$U/dataset-metadata.json" <<'EOF'
{"title": "RLT seminar code", "id": "anhdung147/rlt-code", "licenses": [{"name": "other"}],
 "description": "Private. Scripts, patches and helpers for reproducing RLT4Reranking (cs419 seminar)."}
EOF
source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate kag
if kaggle datasets status anhdung147/rlt-code >/dev/null 2>&1; then
  kaggle datasets version -p "$U" -m "update code"
else
  kaggle datasets create -p "$U"
fi
