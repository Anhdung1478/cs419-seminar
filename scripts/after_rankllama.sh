#!/usr/bin/env bash
# Wait for RankLLaMA job B, fetch + check its runs, then push the final-stage kernel (rlt-train, GPU T4).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh >/dev/null
source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate kag
K=anhdung147/rlt-rankllama-b
while true; do
  s=$(kaggle kernels status $K 2>&1 | tail -1)
  case "$s" in *COMPLETE*) break;; *ERROR*|*CANCEL*) echo "B FAILED: $s"; exit 1;; esac
  sleep 120
done
O="$WORK/kaggle_out/rankllama-b"; rm -rf "$O"; mkdir -p "$O"
kaggle kernels output $K -p "$O" -o >/dev/null 2>&1
cp "$O"/*-rankllama-1000.txt "$WORK/$D/runs/"
conda activate rlt
for f in "$O"/*-rankllama-1000.txt; do
  s=$(basename "$f" | cut -c4-5)
  python "$REPO/src/eval_run.py" --run "$f" --qrels "$WORK/$D/qrels/dl-$s-passage.qrels.txt"
done
n=$(ls "$WORK/$D/runs/"*-rankllama-1000.txt | wc -l); echo "rankllama runs: $n/6"
[ "$n" = 6 ] || exit 1
conda activate kag
bash scripts/kaggle_upload_code.sh >/dev/null 2>&1 && until kaggle datasets status anhdung147/rlt-code | grep -q ready; do sleep 10; done
kaggle kernels push -p "$REPO/kaggle/rlt" --accelerator NvidiaTeslaT4 2>&1 | tail -1
