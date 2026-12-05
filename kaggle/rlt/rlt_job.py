"""Kaggle job (GPU T4, internet on): labels -> unsupervised + supervised RLT -> evaluation vs paper.

Rebuilds the repo layout in /kaggle/tmp/repo (our scripts/src/patches from dataset anhdung147/rlt-code,
upstream RLT4Reranking cloned at the pinned commit + patches) and the work/ data layout from:
  anhdung147/rlt-runs        first-stage runs + qrels
  kernel rlt-rankllama       6 RankLLaMA runs
  kernel rlt-monot5          6 MonoT5 runs
  kernel rlt-features        6 feature JSONs
then runs the repo's own scripts/06_labels.sh, 07_rlt.sh, 08_eval.sh unchanged.
Outputs: results/ (comparison tables), labels/, rlt_outputs.tar.gz (all k-files + checkpoints-free), logs.
"""
import glob
import os
import shutil
import subprocess

UPSTREAM_COMMIT = "df012641062f9b8afde6e5b8266667f87816b242"
REPO = "/kaggle/tmp/repo"
W = "/kaggle/working"
D = f"{REPO}/work/datasets/msmarco-v1-passage"
SEED = os.environ.get("SEED", "42")


def sh(cmd, log=None):
    print("+", cmd, flush=True)
    if log:
        with open(f"{W}/{log}", "w") as f:
            subprocess.run(cmd, shell=True, check=True, stdout=f, stderr=subprocess.STDOUT, executable="/bin/bash")
    else:
        subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")


def find(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert hits, f"missing input: {pattern}"
    return hits


# ---- repo layout
code = os.path.dirname(find("evaluate_all.py")[0])  # dataset rlt-code: flat copy of scripts/, src/, patches/
for sub in ("scripts", "src", "patches"):
    os.makedirs(f"{REPO}/{sub}", exist_ok=True)
for f in glob.glob(f"{code}/*"):
    name = os.path.basename(f)
    sub = "scripts" if name.endswith(".sh") else "patches" if name.endswith(".patch") else "src"
    shutil.copy(f, f"{REPO}/{sub}/{name}")
up = f"{REPO}/third_party/RLT4Reranking"
if not os.path.isdir(up):
    sh(f"git clone -q --filter=blob:none --no-checkout https://github.com/ChuanMeng/RLT4Reranking {up} && "
       f"git -C {up} sparse-checkout set --no-cone '/*' '!/results_in_papers/robust04/' && git -C {up} checkout -q {UPSTREAM_COMMIT}")
sh(f"bash {REPO}/scripts/apply_patches.sh")
sh('pip install -q pytrec-eval-terrier more-itertools attrs')

# ---- data layout
for sub in ("runs", "qrels", "features", "labels"):
    os.makedirs(f"{D}/{sub}", exist_ok=True)
for f in find("dl-*-passage.run-original-*-1000.txt"):          # first-stage runs
    shutil.copy(f, f"{D}/runs/")
for f in find("dl-*-passage.run-original-*-1000-*-1000.txt"):   # RankLLaMA + MonoT5 re-ranked runs
    shutil.copy(f, f"{D}/runs/")
for f in find("dl-*-passage.qrels.txt"):
    shutil.copy(f, f"{D}/qrels/")
for f in find("dl-*-passage.feature-original-*-1000.json"):
    shutil.copy(f, f"{D}/features/")
print(sorted(os.listdir(f"{D}/runs")), sorted(os.listdir(f"{D}/features")), flush=True)

# ---- pipeline (the repo's own scripts)
sh(f"bash {REPO}/scripts/06_labels.sh", log="06_labels.log")
sh(f"SEED={SEED} bash {REPO}/scripts/07_rlt.sh", log="07_rlt.log")
sh(f"SEED={SEED} bash {REPO}/scripts/08_eval.sh", log="08_eval.log")

# ---- outputs
shutil.copytree(f"{REPO}/results", f"{W}/results", dirs_exist_ok=True)
shutil.copytree(f"{D}/labels", f"{W}/labels", dirs_exist_ok=True)
sh(f"tar -czf {W}/rlt_outputs.tar.gz -C {REPO}/work output")
print(open(f"{W}/08_eval.log").read())
