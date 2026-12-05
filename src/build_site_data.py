"""Export the reproduction + extension results into report/site/data.json for the summary page.
Usage: python src/build_site_data.py <repo root>"""
import glob
import json
import os
import re
import sys

import pandas as pd

ROOT = sys.argv[1]
SHORT = {"original-bm25-1000": "BM25", "original-splade-pp-ed-pytorch-1000": "SPLADE++",
         "original-repllama-1000": "RepLLaMA"}
PIPE = {"table1_bm25_rankllama": "BM25 → RankLLaMA", "table2_splade_rankllama": "SPLADE++ → RankLLaMA",
        "table3_repllama_rankllma": "RepLLaMA → RankLLaMA", "table4_bm25_monot5": "BM25 → MonoT5"}

# Compare only the rows the paper prints (Tables 1-4): fixed-500 exists in the authors' released result
# files but not in the paper, so it is left out. fixed-1 is the paper's "w/o re-ranking" row.
NOT_IN_PAPER = {"fixed-500"}
rep = []
for path in sorted(glob.glob(f"{ROOT}/results/reproduction/table*.md")):
    table, year = os.path.basename(path)[:-3], None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\| `(.+?)` \|\s+([\d.]+) / ([\d.]+) \|\s+([\d.–]+) / ([\d.–]+) \|", line)
        if not m:
            continue
        name, k, nd, pk, pn = m.groups()
        if name == "fixed-1":
            year = "DL19" if year is None else "DL20"
        if pn == "–" or name in NOT_IN_PAPER:
            continue
        fam = "none" if name == "fixed-1" else re.match(r"[a-z]+", name).group(0)
        beta = re.search(r"beta(\d)", name)
        eta = re.search(r"alpha(0\.\d)", name)
        label = {"none": "w/o re-ranking", "fixed": name.replace("fixed-", "Fixed-k "), "greedy": "Greedy-k", "oracle": "Oracle",
                 "surprise": "Surprise", "bicut": "BiCut", "choppy": "Choppy", "attncut": "AttnCut",
                 "mmoecut": "MtCut"}[fam]
        if beta and fam != "fixed":
            label += f" β={beta.group(1)}"
        if eta:
            label += f" η={eta.group(1)}"
        rep.append(dict(p=PIPE[table], y=year, n=label, f=fam,
                        l=int(fam in ("bicut", "choppy", "attncut", "mmoecut")),
                        o=float(nd), po=float(pn), k=float(k), pk=float(pk)))

e1 = pd.read_csv(f"{ROOT}/results/ext/e1.csv")
e1_rows = [dict(r=SHORT[r.test_ret], y="DL" + r.test_ds[3:5], m=r.method, b=int(r.param[-1]), s=int(r.seed),
                n=round(r.ndcg10, 4), k=round(r.avg_k, 1)) for r in e1.itertuples()]
noise = 2 * e1.groupby(["test_ret", "test_ds", "method", "param"])["ndcg10"].std().mean()

e3 = pd.read_csv(f"{ROOT}/results/ext/e3.csv")
e3["tr"], e3["te"] = e3.train_ret.map(SHORT), e3.test_ret.map(SHORT)
e3["cfg"] = e3.method + " " + e3.param
ind = e3[e3.tr == e3.te].set_index(["variant", "test_ds", "cfg", "te"])["ndcg10"]
tr = e3[(e3.tr != e3.te) & (e3.te != "RepLLaMA")].copy()
tr["gap"] = [r.ndcg10 - ind[(r.variant, r.test_ds, r.cfg, r.te)] for r in tr.itertuples()]
g = tr.groupby(["tr", "te", "variant"]).agg(gap=("gap", "mean"), worst=("gap", "min"), k=("avg_k", "mean"))
e3_rows = [dict(tr=a, te=b, v=v, gap=round(x.gap, 4), worst=round(x.worst, 4), k=round(x.k, 1))
           for (a, b, v), x in g.iterrows()]

e4 = pd.read_csv(f"{ROOT}/results/ext/e4.csv")
key = ["test_ret", "test_ds", "method", "param"]
b = e4[e4.variant == "base"].set_index(key)
m = e4[e4.variant == "monot5"].set_index(key)
d = pd.DataFrame({"dn": m.ndcg10 - b.ndcg10, "dk": m.avg_k - b.avg_k}).reset_index()
e4_rows = [dict(r=SHORT[x.test_ret], y="DL" + x.test_ds[3:5], m=x.method, b=int(x.param[-1]),
                dn=round(x.dn, 4), dk=round(x.dk, 1)) for x in d.itertuples()]

os.makedirs(f"{ROOT}/report/site", exist_ok=True)
out = dict(rep=rep, e1=e1_rows, e3=e3_rows, e4=e4_rows, noise=round(noise, 4))
json.dump(out, open(f"{ROOT}/report/site/data.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print({k: len(v) if isinstance(v, list) else v for k, v in out.items()})
