"""Build the four report figures from committed results -> report/figures/*.png

  fig1_reproduction.png  ours vs paper nDCG@10 for every RLT row (4 tables x 2 years)
  fig2_e1_seeds.png      E1: nDCG@10 of 5 seeds per supervised config (small multiples)
  fig3_e3_transfer.png   E3: transfer gap and avg. k, raw vs z-scored retrieval scores
  fig4_e4_monot5.png     E4: change in avg. k vs change in nDCG@10 when adding the MonoT5 feature

Usage: python src/make_figures.py <repo root>
"""
import glob
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = sys.argv[1]
OUT = f"{ROOT}/report/figures"
os.makedirs(OUT, exist_ok=True)

# Reference palette (validated: light mode, 3 slots) + neutral inks.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
})
SHORT = {"original-bm25-1000": "BM25", "original-splade-pp-ed-pytorch-1000": "SPLADE++",
         "original-repllama-1000": "RepLLaMA"}


def save(fig, name):
    fig.savefig(f"{OUT}/{name}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- fig 1: reproduction
# Compare only the rows the paper prints (Tables 1-4): fixed-500 exists in the authors' released result
# files but not in the paper, so it is left out. fixed-1 is the paper's "w/o re-ranking" row.
NOT_IN_PAPER = {"fixed-500"}
rows = []
for path in sorted(glob.glob(f"{ROOT}/results/reproduction/table*.md")):
    table, year = os.path.basename(path)[:-3], None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\| `(.+?)` \|\s+([\d.]+) / ([\d.]+) \|\s+([\d.–]+) / ([\d.–]+) \|", line)
        if not m:
            continue
        name, k, nd, _, pn = m.groups()
        if name == "fixed-1":
            year = "DL19" if year is None else "DL20"
        if pn != "–" and name not in NOT_IN_PAPER:
            fam = re.match(r"[a-z]+", name).group(0)
            rows.append(dict(table=table, year=year, name=name, family=fam, k=float(k), ours=float(nd),
                             paper=float(pn)))
rep = pd.DataFrame(rows)
rep["learned"] = rep.family.isin(["bicut", "choppy", "attncut", "mmoecut"])
fig, ax = plt.subplots(figsize=(5.6, 5.2))
ax.plot([0.45, 0.83], [0.45, 0.83], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(0.575, 0.592, "ours = paper", color=INK2, fontsize=9, rotation=45, rotation_mode="anchor")
for learned, color, marker, label in ((False, BLUE, "o", "Non-learned (5 families, incl. w/o re-ranking)"),
                                      (True, ORANGE, "^", "Learned (BiCut, Choppy, AttnCut, MtCut)")):
    d = rep[rep.learned == learned]
    ax.scatter(d.paper, d.ours, s=42, color=color, marker=marker, edgecolor=SURFACE, linewidth=1.2,
               label=f"{label}  n={len(d)}", zorder=3)
for _, r in rep.reindex((rep.ours - rep.paper).abs().sort_values(ascending=False).index).head(2).iterrows():
    above = r.ours > r.paper  # above the diagonal: the paper's model collapsed; below: ours did
    who = "paper's model" if above else "our model"
    ax.annotate(f"Choppy β=2, SPLADE++ {r.year}:\n{who} cut at k=1 (no re-ranking)", (r.paper, r.ours),
                xytext=(0.52, 0.79) if above else (0.70, 0.60), fontsize=8.5, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set(xlim=(0.45, 0.83), ylim=(0.45, 0.83), xlabel="Paper nDCG@10", ylabel="Our nDCG@10",
       title="Reproduction: every result row of the paper's Tables 1–4")
ax.legend(loc="lower right", fontsize=8.5)
save(fig, "fig1_reproduction.png")

# ---------------------------------------------------------------- fig 2: E1 seeds
e1 = pd.read_csv(f"{ROOT}/results/ext/e1.csv")
e1["ret"] = e1.test_ret.map(SHORT)
e1["year"] = e1.test_ds.str.slice(3, 5).map({"19": "test DL19", "20": "test DL20"})
methods = [("choppy", "Choppy", BLUE, "o"), ("attncut", "AttnCut", ORANGE, "^"), ("mmoecut", "MtCut", AQUA, "s")]
fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey=True)
for i, ret in enumerate(["BM25", "SPLADE++"]):
    for j, year in enumerate(["test DL19", "test DL20"]):
        ax = axes[i, j]
        d = e1[(e1.ret == ret) & (e1.year == year)]
        x = 0
        ticks, labels = [], []
        for mi, (m, mname, color, marker) in enumerate(methods):
            for b in (0, 1, 2):
                s = d[(d.method == m) & (d.param == f"beta{b}")]["ndcg10"]
                ax.scatter([x] * len(s), s, s=30, color=color, marker=marker, alpha=0.85, edgecolor=SURFACE,
                           linewidth=0.8, zorder=3, label=mname if (i, j, b) == (0, 0, 0) else None)
                ax.plot([x - 0.3, x + 0.3], [s.mean()] * 2, color=INK, lw=2, zorder=4,
                        label="Mean of 5 seeds" if (i, j, mi, b) == (0, 0, 0, 0) else None)
                ticks.append(x)
                labels.append(f"β={b}")
                x += 1
            x += 0.6
        ax.set_xticks(ticks, labels, fontsize=8)
        for gi, (_, mname, _, _) in enumerate(methods):  # method name under each group of three
            ax.text(sum(ticks[gi * 3:gi * 3 + 3]) / 3, -0.16, mname, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=9, color=INK)
        ax.set_title(f"{ret} → RankLLaMA, {year}", fontsize=10)
        ax.grid(axis="x", visible=False)
        if j == 0:
            ax.set_ylabel("nDCG@10")
fig.suptitle("E1: the same method and β, trained with 5 different seeds", fontweight="bold", y=1.0)
h, l = axes[0, 0].get_legend_handles_labels()
order = [l.index(n) for n in ("Choppy", "AttnCut", "MtCut", "Mean of 5 seeds")]
fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.965))
fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=2.5)
save(fig, "fig2_e1_seeds.png")

# ---------------------------------------------------------------- fig 3: E3 transfer
e3 = pd.read_csv(f"{ROOT}/results/ext/e3.csv")
e3["tr"], e3["te"] = e3.train_ret.map(SHORT), e3.test_ret.map(SHORT)
e3["config"] = e3.method + " " + e3.param
ind = e3[e3.tr == e3.te].set_index(["variant", "test_ds", "config", "te"])["ndcg10"]
tr = e3[(e3.tr != e3.te) & (e3.te != "RepLLaMA")].copy()
tr["gap"] = [r.ndcg10 - ind[(r.variant, r.test_ds, r.config, r.te)] for r in tr.itertuples()]
g = tr.groupby(["tr", "te", "variant"]).agg(gap=("gap", "mean"), worst=("gap", "min"), k=("avg_k", "mean"))
pairs = [("BM25", "SPLADE++"), ("SPLADE++", "BM25")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
for vi, (v, color, label) in enumerate((("raw", BLUE, "Raw scores"), ("zscore", ORANGE, "Per-query z-scored scores"))):
    xs = [pi + (vi - 0.5) * 0.36 for pi in range(2)]
    gaps = [g.loc[(a, b, v), "gap"] for a, b in pairs]
    worst = [g.loc[(a, b, v), "worst"] for a, b in pairs]
    ks = [g.loc[(a, b, v), "k"] for a, b in pairs]
    a1.bar(xs, gaps, width=0.34, color=color, label=label, zorder=3)
    a1.scatter(xs, worst, marker="_", s=260, color=INK, linewidth=2, zorder=4,
               label="Worst config" if vi == 0 else None)
    a2.bar(xs, ks, width=0.34, color=color, label=label, zorder=3)
    for x, gv in zip(xs, gaps):
        a1.text(x, gv + (0.004 if gv >= 0 else -0.004), f"{gv:+.3f}", ha="center",
                va="bottom" if gv >= 0 else "top", fontsize=8.5, color=INK)
    for x, kv in zip(xs, ks):
        a2.text(x, kv + 8, f"{kv:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK)
for ax in (a1, a2):
    ax.set_xticks(range(2), [f"train {a}\n→ test {b}" for a, b in pairs])
    ax.grid(axis="x", visible=False)
a1.axhline(0, color=INK2, lw=1)
a1.set_ylim(top=0.015)
a1.set(ylabel="nDCG@10 gap vs model trained on test retriever", title="Transfer gap (higher is better)")
a2.set(ylabel="Mean avg. k on the test retriever", title="Re-ranking cost of the transferred model")
a1.legend(loc="lower left", fontsize=8.5)
fig.suptitle("E3: cutoff models trained on one retriever, applied to another", fontweight="bold")
fig.tight_layout()
save(fig, "fig3_e3_transfer.png")

# ---------------------------------------------------------------- fig 4: E4 MonoT5 feature
e4 = pd.read_csv(f"{ROOT}/results/ext/e4.csv")
e4["ret"] = e4.test_ret.map(SHORT)
p = e4.pivot_table(index=["ret", "test_ds", "method", "param"], columns="variant", values=["ndcg10", "avg_k"]).reset_index()
p["dn"] = p[("ndcg10", "monot5")] - p[("ndcg10", "base")]
p["dk"] = p[("avg_k", "monot5")] - p[("avg_k", "base")]
noise = 2 * e1.groupby(["test_ret", "test_ds", "method", "param"])["ndcg10"].std().mean()
fig, ax = plt.subplots(figsize=(7.4, 4.8))
ax.axhspan(-noise, noise, color=GRID, alpha=0.7, zorder=0, lw=0)
ax.text(-640, -noise + 0.002, f"E1 seed noise band (±2σ = ±{noise:.3f})", ha="left", va="bottom",
        fontsize=8.5, color=INK2)
ax.axvline(-124, color=INK2, lw=1.2, ls=(0, (4, 3)))
ax.text(-128, 0.052, "break-even: MonoT5 on 1000 items\n≈ RankLLaMA on 124 items", ha="right", va="top",
        fontsize=8.5, color=INK2)
ax.axhline(0, color=INK2, lw=0.8)
for ret, color, marker in (("BM25", BLUE, "o"), ("SPLADE++", ORANGE, "^"), ("RepLLaMA", AQUA, "s")):
    d = p[p.ret == ret]
    ax.scatter(d.dk, d.dn, s=46, color=color, marker=marker, edgecolor=SURFACE, linewidth=1, zorder=3,
               label=f"{ret} → RankLLaMA")
ax.set(xlabel="Change in avg. k (items re-ranked per query) when adding the MonoT5 feature",
       ylabel="Change in nDCG@10", xlim=(-650, 420), ylim=(-0.06, 0.06),
       title="E4: is the MonoT5 feature worth its cost?")
ax.text(-640, -0.056, "← cheaper overall", fontsize=8.5, color=INK2)
ax.legend(loc="lower right", fontsize=8.5)
save(fig, "fig4_e4_monot5.png")
