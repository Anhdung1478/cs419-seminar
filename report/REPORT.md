# Ranked List Truncation for LLM-based Re-Ranking: Reproduction and Extensions

**CS419 seminar report**

Paper: C. Meng, N. Arabzadeh, A. Askari, M. Aliannejadi, M. de Rijke. *Ranked List Truncation for Large Language
Model-based Re-Ranking.* SIGIR 2024. <https://dl.acm.org/doi/10.1145/3626772.3657864>
Code: <https://github.com/ChuanMeng/RLT4Reranking>. Ours: this repository (branches `reproduction`, `extensions`).

---

## Summary

LLM-based re-rankers are accurate but expensive per document. Re-ranking a fixed number of candidates per query
wastes compute on easy queries and can stop too early on hard ones. The paper studies **ranked list truncation
(RLT)** as a way to choose, *per query*, how many retrieved documents to re-rank. It is the first systematic study
of RLT in a retrieve-then-re-rank pipeline: 8 RLT methods, 3 first-stage retrievers (BM25, SPLADE++, RepLLaMA),
2 re-rankers (RankLLaMA-7B, MonoT5), on TREC DL19 and DL20.

**Reproduction.** We reproduced all 4 of the paper's result tables, with every RLT method except LeCut: 184 of
their 190 rows (Section 3.3).
- Retrieval, re-ranking and oracle numbers match the paper **exactly**, as do all non-learned rows (88/88).
- The learned methods are within **0.002–0.007 nDCG@10** of the paper on average.
- Our training labels turned out to be **identical** to the authors'. Their own per-query cutoffs, scored against our labels, give exactly their published numbers.

**Limitations of the paper.** We found two, and tested a fix for each:
- **E1, seed variance.** Retraining with 5 seeds moves nDCG@10 by 0.007 on average (up to 0.050), and the
  re-ranking cost by about 144 documents. A setting is one retriever × one test year × one β (2 × 2 × 3 = 12),
  and in 7 of the 12 the best of the three learned methods depends on the seed. Five more seeds are planned.
- **E4, no re-ranker signal.** The paper names this as future work. We added a cheap cross-encoder (MonoT5)
  score as a feature, and it **does not improve quality**: the mean change is about 0 nDCG@10. It saves more
  re-ranking than it costs only for RepLLaMA, in 9 of 18 settings (AttnCut and MtCut; listed in Section 4.2).

**Beyond the paper.** E3, cross-retriever transfer: the retrieval-score feature is used raw, so cut-off models
do not transfer across retrievers. The paper never claims they do, so this is about how the RLT feature is
defined rather than a limitation of the paper. Per-query z-scoring closes the BM25 → SPLADE++ gap
(−0.023 → +0.002) but not the reverse.

---

## 1. What does this paper do?

### 1.1 Context: retrieve-then-re-rank with LLMs

Modern search systems work in two stages:

1. A **first-stage retriever** cheaply scores the whole collection (8.8M passages for MS MARCO) and returns a
   ranked list of candidates, here the top 1,000. The retriever can be lexical (BM25), learned sparse (SPLADE++)
   or dense (RepLLaMA, a 7B LLM bi-encoder).
2. A **re-ranker** reads the query and each candidate *together* and produces a more accurate score. The paper
   uses two pointwise re-rankers:
   - **RankLLaMA**: a 7B Llama-2 cross-encoder fine-tuned on MS MARCO.
   - **MonoT5**: a 220M T5 cross-encoder that scores relevance as the probability of the token "true".

Re-ranking quality comes at a price. In our runs, RankLLaMA scored about **7 query–passage pairs per second** on
a T4 GPU, against about 58 for MonoT5. Re-ranking all 1,000 candidates for one query therefore costs about two
minutes of GPU time with RankLLaMA. Most systems instead re-rank a **fixed depth** k, such as the top 100, for
every query.

```mermaid
flowchart LR
  Q[Query] --> R["First-stage retriever<br/>BM25 / SPLADE++ / RepLLaMA"]
  R -->|top-1000 + scores| T["RLT method<br/>predicts cut-off k per query"]
  T -->|top-k| L["LLM re-ranker<br/>RankLLaMA / MonoT5"]
  T -->|ranks k+1..1000<br/>kept in retrieval order| M[Final ranking]
  L --> M
```

### 1.2 The paper in one paragraph

RLT is an older problem from retrieval: deciding where to *cut* a ranked list, for example how many results to
show a user. A family of RLT methods exists, both unsupervised and supervised. All of them were designed and
evaluated for truncating a *retrieval* result. The paper asks whether they are useful in a different role:
**deciding the re-ranking depth for each query**, so that an expensive LLM re-ranker spends its budget where it
helps. It reproduces 8 RLT methods in this new setting and examines three questions:

| | Research question | What varies |
|---|---|---|
| RQ1 | Do RLT methods give good effectiveness/efficiency trade-offs for LLM re-ranking on top of a lexical retriever? | 8 RLT methods, BM25 → RankLLaMA |
| RQ2 | How does the **type of first-stage retriever** affect RLT for re-ranking? | BM25 vs SPLADE++ (learned sparse) vs RepLLaMA (dense) |
| RQ3 | How does the **type of re-ranker** affect RLT for re-ranking? | RankLLaMA (7B LLM) vs MonoT5 (220M) |

The paper's main conclusions are below. Each is visible in the numbers we reproduced in Section 3.

1. **Findings from RLT for retrieval do not carry over cleanly to re-ranking.** The supervised methods, which beat
   simple baselines when truncating retrieval results, show **no clear advantage over a well-chosen fixed
   re-ranking depth**. For example, with BM25 → RankLLaMA on DL19, Choppy (β=1) reaches 0.733 at an average depth of
   141, while fixed-k=100 already gets 0.730 and fixed-k=200 gets 0.739.
2. **The retriever matters a lot.**
   - With a strong retriever, almost nothing needs re-ranking. For SPLADE++, re-ranking only the **top 20** gives
     nDCG@10 0.773/0.778, which is *better* than re-ranking all 1,000 (0.768/0.768).
   - The oracle (the best possible per-query cut-off) needs only 17–28 documents on average for SPLADE++,
     against 157–229 for BM25.
   - So RLT has the most room to help with a weak retriever.
3. **The gap between the best methods and the oracle is large.** For BM25 → RankLLaMA the oracle reaches
   0.785/0.804 at an average depth of 157/229. No method comes close: per-query re-ranking depth prediction
   remains an open problem.

---

## 2. What problem does the paper address, and how?

### 2.1 The problem: a fixed re-ranking depth is wasteful

With a fixed depth k, every query pays the same re-ranking cost, whether or not the re-ranker helps it. Queries
differ in two ways:
- **Easy queries:** the retriever already ranks the relevant documents at the top, so re-ranking deep in the list
  costs compute and gains nothing (it can even hurt).
- **Hard queries:** relevant documents sit deep in the list, so a shallow cut misses them.

The **oracle** cut-off shows how much is at stake: it picks, per query, the depth that maximises nDCG@10 after
re-ranking.

| Pipeline (DL19 / DL20) | No re-ranking | Re-rank all 1000 | Oracle per-query k | Oracle avg. depth |
|---|---|---|---|---|
| BM25 → RankLLaMA | .506 / .480 | .747 / .762 | **.785 / .804** | 157 / 229 |
| SPLADE++ → RankLLaMA | .731 / .720 | .768 / .768 | **.810 / .820** | 17 / 28 |
| RepLLaMA → RankLLaMA | .739 / .719 | .763 / .768 | **.794 / .799** | 23 / 42 |
| BM25 → MonoT5 | .506 / .480 | .730 / .713 | **.774 / .768** | 181 / 214 |

A perfect per-query cut-off would be both **better and 4–60× cheaper** than re-ranking everything. RLT tries to
predict that cut-off from information available *before* re-ranking.

### 2.2 Formulation

For a query q, the retriever returns a list of n = 1,000 documents d₁ … dₙ with scores. An RLT method predicts a
cut-off k ∈ {1, …, n}. The final ranking is:
- the top-k documents, re-ranked by the LLM;
- followed by documents k+1 … n in their original retrieval order.

k = 1 means "no re-ranking" and k = n means "re-rank everything". Every method is judged on two numbers, averaged
over queries:
- **Effectiveness:** nDCG@10 of the final ranking.
- **Efficiency:** the average cut-off **avg. k**, i.e. the number of documents sent to the re-ranker.

### 2.3 Training signal: the EET trade-off

To learn "the right k", every position k of every training query needs a target value. The paper uses an
**effectiveness–efficiency trade-off (EET)** label:

$$
\mathrm{EET}_{\alpha,\beta}(k) \;=\; \frac{(1+\beta^2)\, e^{\alpha k}\,\Delta(k)}{\beta^2\,\Delta(k) + e^{\alpha k}},
\qquad \Delta(k)=\max\big(0,\ \mathrm{nDCG@10}(k)-\mathrm{nDCG@10}(1)\big)
$$

- **Δ(k)** is the effectiveness gain from re-ranking the top k, compared with no re-ranking.
- **e^{αk}**, with α = −0.001, is an efficiency term. It decays as k grows, so re-ranking more costs more.
- **β** sets the balance, as in an F-measure:
  - **β = 0** gives pure effectiveness (EET = Δ). The best k is wherever quality peaks, often deep in the list.
  - **β = 1 and β = 2** put more weight on efficiency, so the best k moves towards the top.

The labels are computed by running the real re-ranker on all 1,000 candidates, then evaluating nDCG@10 for every
possible k. This gives 1,000 values per query, for each re-ranker and each retriever.

### 2.4 The RLT methods

**Non-learned methods** (no per-query features, or no training at all):

| Method | Idea |
|---|---|
| **Fixed-k** | The same depth for every query (k ∈ {10, 20, 100, 200, 500, 1000}). The standard practice. |
| **Greedy-k** | The single k that maximises the *average* EET label on the training queries, then applied to every test query. A tuned fixed depth. |
| **Surprise** | Unsupervised, score-distribution based (extreme value theory): fits a generalised Pareto distribution to the retrieval scores and cuts where scores stop being "surprisingly" high. |
| **Oracle** | The best k per query from the test labels. An upper bound, not a method. |

**Learned methods.** These read a sequence of per-document features (score, length, unique terms, and tf-idf and
doc2vec similarity to neighbouring documents) and output a per-query cut-off.

| Method | Architecture and training |
|---|---|
| **BiCut** (Lien et al., 2019) | Bi-LSTM that decides, per position, whether to continue or stop. Trained on relevance labels with a cost weight η (0.4/0.5/0.6) instead of EET. |
| **Choppy** (Bahri et al., 2020) | Transformer over the feature sequence, outputting a distribution over cut-offs. Trained to maximise the expected EET label. |
| **AttnCut** (Wu et al., 2021) | Bi-LSTM + transformer encoder. Trained with a softened (reward-augmented) target derived from the EET labels. |
| **MtCut** (Wang et al., 2022) | Multi-task mixture-of-experts: cut-off prediction plus document relevance classification plus re-ranking, sharing an encoder. |
| **LeCut** (Ma et al., 2022) | AttnCut-style model that also uses the retriever's document embeddings (RepLLaMA only). |

### 2.5 Experimental design of the paper

- **Data:** MS MARCO passage collection; TREC DL19 (43 judged queries) and DL20 (54) with graded relevance labels.
- **Pipelines:**
  - BM25 → RankLLaMA (RQ1)
  - SPLADE++ → RankLLaMA and RepLLaMA → RankLLaMA (RQ2)
  - BM25 → MonoT5 (RQ3)
  - Robust04 as an additional collection
- **Training:** learned methods and greedy-k are trained on one year and tested on the other (DL19 → DL20 and
  DL20 → DL19), so the training sets are only **43 or 54 queries**.
- **Reporting:** for each method and β, avg. k and nDCG@10, read as an effectiveness–efficiency trade-off.

---

## 3. Experiments: our reproduction

### 3.1 Scope and setup

| | Reproduced | Not reproduced |
|---|---|---|
| Pipelines | BM25 → RankLLaMA, SPLADE++ → RankLLaMA, RepLLaMA → RankLLaMA, BM25 → MonoT5 | Robust04: reported only in the authors' GitHub README, not in the paper (re-ranking 250 long documents × 1000 is several GPU-days on free hardware) |
| Methods | Fixed-k, Greedy-k, Surprise, Oracle, BiCut, Choppy, AttnCut, MtCut | LeCut (needs RepLLaMA document embeddings; another ~2–3 GPU-h) |
| Metrics | avg. k and nDCG@10 for every method, β and direction | Per-query latency |

**Compute.** We used a 16 GB-RAM PC (RTX 2060 SUPER 8 GB, under WSL2) for light steps, and free Kaggle sessions
for everything heavy:

| Step | Where | Time |
|---|---|---|
| BM25 / SPLADE++ retrieval, input preparation, labels, evaluation | PC | minutes each |
| Item features (tokenise 8.8M passages, tf-idf, doc2vec) | Kaggle CPU (30 GB RAM) | 5.0 h |
| MonoT5 re-ranking, 6 runs | Kaggle GPU T4×2 | ~45 min |
| RankLLaMA re-ranking, 6 runs = 291k pairs | Kaggle GPU T4×2 (two jobs in parallel) | ~3.8 h wall-clock |
| Choppy / AttnCut / MtCut training and inference | Kaggle GPU T4 | ~1.7 h |
| BiCut training and inference | Kaggle CPU | ~2.7 h |

All Kaggle jobs are public notebooks with their code, logs and outputs. They are listed in
[Appendix B](#appendix-b-kaggle-notebooks).

### 3.2 Deviations from the original setup

The original code no longer runs as published. These are problems with the released code and data, not
limitations of the paper's method. Every change below was needed to make it run at all, and none changes what
is computed. The full list is in `docs/reproduction-notes.md`.

| Problem | Fix |
|---|---|
| `pyserini==0.20` has no SPLADE++ index; `gensim==3.2` cannot be installed on Python ≥ 3.7; `pytrec-eval` needs a C compiler | pyserini 0.22.1, gensim 4.3, pytrec-eval-terrier (same module) |
| The RankLLaMA input builder loads Hugging Face dataset splits that have since been removed | `src/prepare_pairs.py`: same JSONL, read from the Tevatron files directly |
| `features.py` keeps all 8.8M passages in memory (45–60 GB peak) | `src/features_lowmem.py`: streams through disk, same preprocessing, hyperparameters and output format |
| `monot5.py` silently runs on CPU via pygaggle | `src/monot5_rerank.py`: same scoring (log P("true")), on GPU |
| Label script crashes on nDCG@10 (an `if` that should be `elif`) | Patch `0001` |
| The base model `meta-llama/Llama-2-7b-hf` is gated | Ungated mirror with the same weights |
| The fp16 7B model plus the KV cache does not fit a 15 GB T4 | `use_cache=false`. Each pair is a single forward pass, so scores are unchanged |
| The Kaggle image has Python 3.13 and numpy 2 | transformers 4.46 / peft 0.13 (the newest 4.x versions that keep the original APIs) |
| Supervised training saves 100 checkpoints per model (~54 GB in total), which crashed the Kaggle session | Keep and evaluate only epoch 100, which is the epoch the paper reports (patch `0003`) |

### 3.3 Results

**Check points.** Every pipeline matched the paper's reference values at each stage.

| Check | DL19 ours / paper | DL20 ours / paper |
|---|---|---|
| BM25, no re-ranking | .506 / .506 | .480 / .480 |
| SPLADE++, no re-ranking | .731 / .731 | .720 / .720 |
| RepLLaMA, no re-ranking | .738 / .739 | .719 / .719 |
| BM25 → RankLLaMA, re-rank all | .747 / .747 | .762 / .762 |
| SPLADE++ → RankLLaMA, re-rank all | .768 / .768 | .768 / .768 |
| RepLLaMA → RankLLaMA, re-rank all | .763 / .763 | .768 / .768 |
| BM25 → MonoT5, re-rank all | .730 / .730 | .713 / .713 |
| BM25 → RankLLaMA, oracle (avg. k) | .785 (156.9) / .785 (157) | .804 (228.6) / .804 (229) |

**All RLT results.** Figure 1 plots every reproduced row (4 pipelines × 2 years × all methods and β) against the
paper.

![Figure 1](figures/fig1_reproduction.png)

*Figure 1. Our nDCG@10 against the paper's for every row of its Tables 1–4 that we reproduced (184). Non-learned methods lie exactly on the
diagonal. Learned methods scatter tightly around it. The two outliers are the same configuration in opposite
directions: once our Choppy model, once the paper's, cut at k = 1 and skipped re-ranking.*

| Method family | Rows | Mean \|Δ nDCG@10\| | Max \|Δ\| | Identical to paper |
|---|---|---|---|---|
| W/o re-ranking | 8 | **0.000** | 0.000 | **100%** |
| Fixed-k | 40 | **0.000** | 0.000 | **100%** |
| Greedy-k | 24 | **0.000** | 0.000 | **100%** |
| Surprise | 8 | **0.000** | 0.000 | **100%** |
| Oracle | 8 | **0.000** | 0.000 | **100%** |
| AttnCut | 24 | 0.002 | 0.005 | 33% |
| BiCut | 24 | 0.003 | 0.013 | 42% |
| MtCut | 24 | 0.005 | 0.022 | 21% |
| Choppy | 24 | 0.007 | 0.044 | 25% |

**How results are counted.** We compare against the rows the paper prints. It has 4 result tables, one per
pipeline, each with 2 test years: 8 table–year pairs. Each pair has 23 rows:
- w/o re-ranking (1);
- fixed-k at k = 10, 20, 100, 200, 1000 (5);
- Surprise (1) and the oracle (1). They do not depend on β, so the paper lists each once per pair;
- greedy-k at β = 0, 1, 2 (3). When two values of β pick the same k, the paper still prints both rows;
- BiCut at η = 0.4, 0.5, 0.6 and Choppy, AttnCut, MtCut at β = 0, 1, 2 (12).

That gives 8 × 23 = 184 rows: 88 non-learned and 96 learned (`results/reproduction/summary.md`, built by
`src/repro_stats.py`). The authors' released result files also contain fixed-k 500, which the paper does not
print, so we leave it out. Not reproduced: the 6 LeCut rows of Table 3, the latency column of every table, and the
Robust04 results, which appear only in the authors' GitHub README, not in the paper.

An excerpt for BM25 → RankLLaMA (avg. k / nDCG@10, model trained on the other year):

| Method | DL19 ours | DL19 paper | DL20 ours | DL20 paper |
|---|---|---|---|---|
| Fixed-k 100 | 100 / .730 | 100 / .730 | 100 / .697 | 100 / .697 |
| Fixed-k 200 | 200 / .739 | 200 / .739 | 200 / .719 | 200 / .719 |
| Greedy-k β=1 | 242 / .737 | 242 / .737 | 140 / .703 | 140 / .703 |
| Surprise | 712 / .743 | 712 / .743 | 721 / .748 | 721 / .748 |
| BiCut η=0.5 | 238 / .733 | 184 / .729 | 419 / .729 | 362 / .716 |
| Choppy β=1 | 205 / .737 | 141 / .733 | 141 / .699 | 90 / .696 |
| AttnCut β=1 | 214 / .719 | 211 / .720 | 104 / .694 | 95 / .689 |
| MtCut β=1 | 150 / .708 | 138 / .714 | 105 / .674 | 131 / .696 |
| Oracle | 157 / .785 | 157 / .785 | 229 / .804 | 229 / .804 |

**What the reproduction tells us.**
- **The pipeline is faithful.** Retrieval, both re-rankers, the labels and the deterministic methods are
  bit-for-bit equal to the paper.
- **Our labels are identical to the authors'.** We scored the paper's own per-query cut-off files
  (`results_in_papers/`) against our labels and recovered exactly their published numbers. So every remaining
  difference comes from the *trained models*: random initialisation, GPU non-determinism, and doc2vec features
  that we re-trained ourselves (the original features were never released).
- **These remaining differences are often larger in avg. k than in nDCG@10.** For example, BM25 Choppy β=1 on DL19:
  205 vs 141 documents, but .737 vs .733 nDCG@10. A model can land on a quite different cut-off and still score
  about the same. Section 4.1 measures this directly.
- **The paper's conclusions hold in our numbers:**
  - Supervised methods do not clearly beat fixed-k 100–200 on BM25.
  - Fixed-k = 20 is the best trade-off on SPLADE++ (.773/.778 at k = 20 vs .768 at k = 1000).
  - The oracle gap is large (BM25: .785 vs .747 for re-ranking everything).

### 3.4 Lessons from running the experiments

| What went wrong | Why it matters |
|---|---|
| RankLLaMA ran out of memory at every batch size on a 15 GB T4 | The KV cache (on by default for Llama-2) holds ~1.6 GB of keys and values that a scoring pass never reads |
| The first RLT run lost 4 GPU-hours and all its output | The upstream trainer saves a checkpoint every epoch: 100 × ~7 MB per model, ~54 GB in total, which filled the disk |
| Label files went missing on Kaggle | Kaggle silently removes `@` from uploaded file names (`ndcg@10` → `ndcg10`) |
| A 500-pair smoke test before each long job | Caught two environment failures (a numpy/jax clash and the OOM) within minutes instead of hours |

---

## 4. Limitations of the paper, the improvements we tested, and one study beyond it

The paper has two limitations we could test (Sections 4.1 and 4.2). Section 4.3 is a further study that is not a
limitation of the paper. Each item follows the same four steps:
1. **Limitation:** what is wrong.
2. **How we found it:** the evidence, from three sources:
   - the **reproduction** itself;
   - **other data**: we did not test other collections, so models were applied to *other retrievers'* result
     lists as a controlled distribution shift;
   - **proof**: reading the code, or controlled runs.
3. **Proposed improvement.**
4. **Integration and result:** how the fix was built into the pipeline, and what it changed.

The experiments (E1, E3, E4) reuse the reproduction's labels and features, with the same setup for all three:
- Choppy, AttnCut and MtCut, each with β ∈ {0, 1, 2}, on the RankLLaMA pipelines, in both train → test directions.
- Evaluation at epoch 100.
- BiCut is left out: its loss is a Python loop that makes one model take ~16 min to train (against ~35 s for the
  others), and it does not use the EET labels.

### 4.1 E1: are the supervised results stable? (seed variance)

**Limitation.** The learned methods are trained on only 43 or 54 queries, and the paper reports **one training
run** per configuration. With so little data, the random seed alone might move the results by as much as the
differences between methods.

**How we found it.**
- **Reproduction:** our labels are identical to the authors', yet our learned results differ from theirs by up to
  0.044 nDCG@10.
- The two largest differences mirror each other: once our Choppy model collapses to k = 1, once the paper's does.
- That points to training randomness rather than an error. We confirmed it with the controlled experiment below.

**Proposed improvement.** Treat one training run as one sample:
- report mean ± std over seeds;
- judge differences against the seed noise.

**Integration.** Seed-specific output folders (`SEED=…` in `07_rlt.sh`), a multi-seed runner (`scripts/e1.sh`) and
a mean/std summary (`src/summarize_ext.py`).

**Experiment.** We retrained all 9 configurations (Choppy, AttnCut and MtCut, each at β = 0, 1, 2) with **5 seeds**
(42, 1, 2, 3, 4) on BM25 → RankLLaMA and SPLADE++ → RankLLaMA, in both directions:
3 × 3 × 2 × 2 × 5 = 180 runs.

![Figure 2](figures/fig2_e1_seeds.png)

*Figure 2. nDCG@10 of the same method and β trained with 5 different seeds; black bars are the means. On BM25 the
spread grows with β. On SPLADE++, Choppy at β ≥ 1 sometimes collapses to k = 1 (no re-ranking, 0.731 / 0.720).*

| Quantity | Value |
|---|---|
| Mean std of nDCG@10 across seeds | **0.007** |
| Largest max−min nDCG@10 across seeds | **0.050** (Choppy β=2, SPLADE++) |
| Mean std of avg. k across seeds | **144 documents** |
| Settings where the best method changes with the seed | **7 of 12** (see below) |

**What a "setting" is.** One retriever (BM25 or SPLADE++) × one test year (DL19 or DL20) × one β (0, 1 or 2) gives
2 × 2 × 3 = 12 settings. The three methods are *compared within* each setting, not counted as settings. For each
seed we take the method with the highest nDCG@10 in that setting; a setting "changes" when no single method is
best (or tied for best) under all 5 seeds. That is the case in 7 of the 12:

| Retriever, test year | β = 0 | β = 1 | β = 2 |
|---|---|---|---|
| BM25, DL19 | changes | Choppy always | Choppy always |
| BM25, DL20 | changes | changes | changes |
| SPLADE++, DL19 | AttnCut / MtCut always | changes | changes |
| SPLADE++, DL20 | changes | AttnCut always | AttnCut always |

The spread differs a lot by retriever and method:

| Spread across seeds (std) | Choppy | AttnCut | MtCut |
|---|---|---|---|
| BM25: nDCG@10 / avg. k | 0.007 / 60 | 0.005 / 26 | 0.010 / 40 |
| SPLADE++: nDCG@10 / avg. k | **0.016 / 228** | 0.002 / **329** | 0.002 / 180 |

**Findings.**
- **The seed spread (std 0.007) is as large as our reproduction gap** (0.002–0.007), and comparable to many of the
  differences between methods in the paper's tables. Single-run comparisons between supervised RLT methods are
  therefore not reliable. Results should be reported as mean ± std over seeds.
- **On SPLADE++, quality is stable but cost is not.** AttnCut's nDCG@10 barely moves (std 0.002) while its
  average depth swings by ±329 documents, because nDCG@10 is almost flat for any k above about 20. A seed can
  therefore multiply the re-ranking cost without anyone noticing in the effectiveness numbers.
- **Choppy is the least stable.** With β ≥ 1 it sometimes collapses to k = 1, i.e. never re-ranks. This explains
  the two largest differences in our reproduction (Figure 1).
- **The winner is not robust.** Only AttnCut on SPLADE++ is the best method for most seeds. On BM25 DL20 the best
  method at β = 1 is split 2/2/1 across the three methods.

**Planned: 5 more seeds (not run yet).** Five seeds are enough to show the spread, but they estimate it only
roughly. We will add seeds 5–9 with the same 36 configurations (3 methods × 3 β × 2 retrievers × 2 directions),
which is 180 more runs:
- Run `SEEDS="5 6 7 8 9" bash scripts/e1.sh`. It appends to `results/ext/e1.csv` and rebuilds
  `results/ext/e1_summary.md`. On Kaggle this takes about three T4 sessions, like `rlt-e1-gpu-a/b/c`.
- Then recompute, on 10 seeds: the seed std, the ±2σ noise band used in Sections 4.2 and 4.3, and the
  7-of-12 count. Then rebuild the figures (`src/make_figures.py`) and the summary page (`src/build_site_data.py`).

### 4.2 E4: can a cheap re-ranker's score help predict the cut-off? (MonoT5 feature)

**Limitation.** All the features the cut-off models use come from the *first stage*: retrieval scores and
surface statistics of the documents. None of them says how much the *re-ranker* would change the ranking, which
is exactly what the EET labels measure. The paper itself names re-ranker signals as future work; we tested the idea.

**How we found it.**
- **Reproduction:** on BM25 the oracle reaches .785/.804, while no method exceeds .747/.762.
- **E1:** cost swings widely (avg. k std 144) while quality barely moves. The models cannot see where re-ranking
  stops helping.
- **Proof from code:** the feature list in the training loader contains only first-stage information.

**Proposed improvement.** Add the score of a **cheap cross-encoder** (MonoT5, 220M parameters) as an 8th feature for
every document, so the cut-off models see a relevance estimate much closer to RankLLaMA's. Then evaluate it with
its own cost included.

**Integration.**
- An opt-in hook in the upstream loader (patch `0003`, `RLT_EXTRA_FEATURES=monot5`). With the variable unset,
  behaviour is identical to the original.
- `src/feature_variants.py monot5` aligns the MonoT5 scores with each feature list.
- `scripts/e4.sh` trains both variants with the same code and seed.

**The catch is cost.** MonoT5 must score all 1,000 documents before the cut-off is chosen. Measured on the same
T4 GPUs, MonoT5 runs at ~58 pairs/s and RankLLaMA at ~7.2 pairs/s. **Scoring 1,000 documents with MonoT5
therefore costs about the same as re-ranking 124 documents with RankLLaMA.** The feature only pays off if it
lowers the average depth by more than 124 without losing quality.

**Experiment.** Train all 9 configurations with and without the MonoT5 feature, on all three RankLLaMA pipelines
in both directions (108 runs, seed 42, the same code for both).

![Figure 4](figures/fig4_e4_monot5.png)

*Figure 4. Effect of the MonoT5 feature on each of the 54 configurations. The grey band is the seed noise from E1
(±2σ). Points left of the dashed line save more RankLLaMA work than MonoT5 costs.*

| Pipeline | Mean Δ nDCG@10 | Mean Δ avg. k | Configurations cheaper overall, with no quality loss beyond noise |
|---|---|---|---|
| BM25 → RankLLaMA | −0.002 | −23 | 0 / 18 |
| SPLADE++ → RankLLaMA | −0.003 | +58 | 3 / 18 |
| RepLLaMA → RankLLaMA | +0.004 | **−142** | **9 / 18** |

**The 9 RepLLaMA settings that save more than MonoT5 costs.** RepLLaMA has 18 settings: 3 methods × 3 β × 2 test
years. A setting counts when the MonoT5 feature lowers the average depth by more than 124 documents.

| Method | β | Test year | Δ avg. k | Δ nDCG@10 |
|---|---|---|---|---|
| AttnCut | 0 | DL19 | −304 | +0.003 |
| AttnCut | 0 | DL20 | −421 | −0.005 |
| AttnCut | 1 | DL19 | −292 | −0.001 |
| AttnCut | 1 | DL20 | −274 | −0.004 |
| AttnCut | 2 | DL20 | −197 | −0.007 |
| MtCut | 1 | DL19 | −475 | +0.006 |
| MtCut | 1 | DL20 | −153 | +0.021 |
| MtCut | 2 | DL19 | −457 | +0.006 |
| MtCut | 2 | DL20 | −127 | +0.008 |

- AttnCut saves in 5 of its 6 settings; the sixth (β = 2, DL19) misses the break-even by 3 documents (−121).
- MtCut saves at β = 1 and β = 2, not at β = 0. Choppy never saves: its cut-off barely moves, or moves later.
- Quality in these 9 moves by −0.007 to +0.021, all inside the seed noise (±0.014) except MtCut β = 1 on DL20.
  The saving is in cost, not quality.

**Findings.**
- **It does not improve quality.** The mean change in nDCG@10 is about 0. 39 of the 54 changes lie inside the E1
  seed-noise band, and those outside split evenly (7 up, 8 down).
- **On RepLLaMA, the feature makes the cut-off models much cheaper:** the average depth falls by 142 documents,
  and in half the configurations this saves more than MonoT5 costs.
  - With a dense LLM retriever, the first-stage scores carry little information about where re-ranking stops
    helping, so a cross-encoder signal adds information.
  - With BM25 and SPLADE++, the extra feature mostly adds noise.
- **Takeaway.** Using a second-stage signal to decide the re-ranking depth is promising only where first-stage
  scores are uninformative, and it must always be judged with its own cost included. Without the cost
  accounting, the SPLADE++ and BM25 results would look neutral rather than negative.

### 4.3 Beyond the paper — E3: do cut-off models transfer across retrievers? (score normalisation)

This is not a limitation of the paper: it never claims that a cut-off model transfers to another retriever. The
problem lies in how the RLT score feature is defined, which the paper inherits from earlier RLT work. We report it
as an extra study.

**Problem.** The learned methods take the **raw retrieval score** as a feature, and that score means
something different for each retriever:
- BM25: values around 5–30
- SPLADE++: large integer impact scores
- RepLLaMA: dot products

A model trained on one retriever's lists therefore sees out-of-distribution inputs on another's. In practice you
would want to swap or upgrade the retriever without collecting new labels for training a new cut-off model.

**How we found it.**
- **Proof from code:** the training data loader (`rlt/supervised_rlt/dataset.py`) stacks the raw scores with no
  normalisation.
- **Reproduction:** the oracle depths differ by an order of magnitude between retrievers (BM25 157/229 vs
  SPLADE++ 17/28). So does the meaning of a given score.
- **Other data:** we applied models trained on one retriever to another retriever's result lists (the experiment
  below).

**Proposed improvement.** Replace the score feature by its **per-query z-score**, (s − mean) / std over that
query's 1,000 retrieved documents. This keeps the *shape* of the score distribution (gaps, plateaus) and removes
its scale.

**Integration.** `src/feature_variants.py zscore` writes a normalised copy of the feature files with unchanged
names, so the upstream training code runs on them unmodified. `scripts/e3.sh` trains and evaluates both
variants.

**Experiment.** Train on BM25 or SPLADE++ (one year) and test on all three retrievers (other year), with raw
scores vs z-scored scores (seed 42, 216 runs). The **transfer gap** is the nDCG@10 of the transferred model
minus that of a model trained on the test retriever itself.

![Figure 3](figures/fig3_e3_transfer.png)

*Figure 3. Left: mean transfer gap over 18 configurations (bars) and the worst configuration (black ticks).
Right: the average depth the transferred models actually re-rank.*

| Train → test | Raw scores: gap (mean / worst), avg. k | Z-scored scores: gap (mean / worst), avg. k |
|---|---|---|
| BM25 → SPLADE++ | −0.023 / −0.053, 446 | **+0.002 / −0.010, 374** |
| SPLADE++ → BM25 | −0.000 / −0.118, 562 | −0.046 / −0.125, 138 |

**Findings.**
- **With raw scores, BM25-trained models break on SPLADE++.** Many either cut at k ≈ 1, falling back to the
  retriever's .731/.720, or at k ≈ 1000.
- **Z-scoring fixes this direction completely.** The gap goes from −0.023 to +0.002, the worst case improves
  from −0.053 to −0.010, and the models also re-rank fewer documents (374 vs 446).
- **The reverse direction gets worse, and the raw result is misleading.** With raw scores, SPLADE++-trained
  models applied to BM25 *look* fine (gap ≈ 0) only because they re-rank almost everything (avg. k 562), i.e.
  full quality at nearly full cost. With z-scores they behave as they learned to: SPLADE++ needs only ~20
  documents re-ranked, so they cut early (avg. k 138), and that is too early for the weaker BM25 lists.
- **Takeaway.** Normalising the score is necessary for transfer and costs nothing, but it is not sufficient:
  a cut-off learned on a strong retriever encodes "the relevant documents are near the top", which does not
  hold for a weak one.
- **RepLLaMA as a test retriever is easy for every model.** Its nDCG@10 hardly depends on k between 20 and 1000,
  so any reasonable cut-off scores well. This shows again that nDCG@10 alone hides the cost dimension.

---

## 5. Discussion and remaining limitations

### 5.1 Discussion

- **The reproduction holds, and so do the paper's conclusions.** We find what the paper finds:
  - RLT for re-ranking is very different from RLT for retrieval.
  - The supervised methods do not clearly beat a well-chosen fixed depth.
  - With a strong retriever, re-ranking only the top 20 is both the cheapest and among the most effective options.
  - The oracle shows large headroom that no method realises.
- **Our extensions explain *why* the supervised methods disappoint, and how to read their results.**
  1. **They are fit on 43–54 queries** and are about as sensitive to the random seed as to the choice of method
     (E1). Differences of less than ~0.014 nDCG@10 (2σ) between single runs should not be read as real.
  2. **Their inputs are retriever-specific.** Raw scores make them collapse when the retriever changes, and even
     normalised scores carry a retriever's notion of "how deep relevant documents go" (E3).
  3. **The cost side is much less stable than the quality side.** Avg. k varies by ~144 documents across seeds,
     and by up to ~330 on SPLADE++ where quality is flat. Any evaluation that looks mostly at nDCG@10 will miss
     this (E1, E3).
- **Cost has to be counted end-to-end.** A better cut-off predictor that needs extra model calls (E4) only pays
  off if it saves more re-ranking than it consumes. The same reasoning applies to the RLT features themselves:
  doc2vec inference over the candidate list is not free either.
- **A practical recommendation** from both the paper and our results:
  - Measure how quality varies with depth for the specific retriever + re-ranker, and choose a fixed depth (or
    greedy-k).
  - Use learned per-query truncation only with enough training queries and multi-seed evaluation, and only when
    the retriever is weak enough to leave headroom.

### 5.2 Limitations that remain

| Limitation | Effect on our conclusions |
|---|---|
| **Small evaluation sets.** DL19/DL20 have 43/54 queries, and train/test is a single cross-year swap | All differences below ~0.014 nDCG@10 are within noise (E1). We did not run significance tests for each configuration |
| **avg. k as the cost proxy** | It ignores that passages differ in length and that RLT itself costs something to run (feature extraction, model inference). We measured throughput but not end-to-end latency per query |
| **Scope: LeCut and Robust04 not reproduced** | The RepLLaMA-embedding method and the long-document setting are not checked |
| **E1 uses 5 seeds** | Enough to show the spread, but its size and the 7-of-12 count are rough. Seeds 5–9 are planned (Section 4.1) |
| **E3 and E4 use one seed** | Their effects are judged against E1's noise level rather than with their own repeated runs |
| **BiCut excluded from the extensions** | Its seed stability and transfer behaviour are unknown |
| **Doc2vec features re-trained by us** | Not bit-identical to the authors' (never released). This adds a small, unmeasured share of the learned-method gaps |
| **Pointwise re-rankers only** | Listwise LLM re-rankers (e.g. RankZephyr, RankGPT) have different cost structures (sliding windows); the conclusions may not transfer |
| **nDCG@10 only** | Recall-oriented metrics would reward deeper cut-offs, so the trade-offs might differ |

### 5.3 Future work

- Report learned RLT as **mean ± std over seeds**, and train on larger query sets (e.g. MS MARCO dev queries with
  sparse labels) to reduce variance.
- Learn the cut-off from **retriever-independent** features (normalised scores, rank-based statistics), and test
  transfer between retrievers routinely.
- Use **cheap re-ranker signals adaptively**: score only a prefix with MonoT5, and stop when it stops changing
  the order.
- Measure **real latency** per query, including the cost of computing RLT features.

---

## 6. Conclusion

We reproduced the core of *Ranked List Truncation for LLM-based Re-Ranking* on free hardware:
- All retrieval, re-ranking, label and non-learned results match the paper exactly.
- The learned methods are within 0.002–0.007 nDCG@10.

We found two limitations of the paper and tested a fix for each:
- **Seed instability** that is as large as the differences between methods. Reporting mean ± std over seeds is
  the fix; 5 more seeds are planned.
- **No re-ranker signal**, which the paper leaves as future work. Adding a MonoT5 score does not improve quality,
  and it saves cost only with RepLLaMA.

Beyond the paper, the **retriever-specific score feature** stops cut-off models from transferring across
retrievers, and normalisation only partly fixes it.

For LLM re-ranking today, a tuned fixed depth, which is shallow for strong retrievers, remains the safest choice.

---

## Appendix: how to reproduce

| What | Where |
|---|---|
| Full pipeline, step by step | `README.md` (scripts `00`–`08`, Kaggle jobs in `kaggle/`) |
| Deviations, checks, compute log | `docs/reproduction-notes.md` |
| Reproduction tables (ours, paper, paper cut-offs on our labels) | `results/reproduction/table*.md`, `summary.md` |
| Extension scripts and results | `scripts/e1.sh`, `e3.sh`, `e4.sh`; `results/ext/` |
| Figures in this report | `python src/make_figures.py <repo root>` → `report/figures/` |

## Appendix B: Kaggle notebooks

Every Kaggle job we ran is public. Each notebook was made public with a "quick save", which adds a new version
**without re-running** it. That newest version has no outputs. **To see a job's results and logs, open the
notebook, use the version selector at the top and choose the version in the "Results in" column, then open its
Output / Logs tab.**

**Jobs that produced the results in this report** (account `anhdung147`):

| Notebook | What it ran | Hardware | Results in |
|---|---|---|---|
| [rlt-features](https://www.kaggle.com/code/anhdung147/rlt-features) | Item features for the 6 runs: tokenise 8.8M passages, tf-idf, doc2vec, feature JSONs (§3) | CPU | Version 1 |
| [rlt-monot5](https://www.kaggle.com/code/anhdung147/rlt-monot5) | MonoT5 re-ranking of the 6 first-stage runs (§3; E4 feature) | GPU T4×2 | Version 1 |
| [rlt-rankllama](https://www.kaggle.com/code/anhdung147/rlt-rankllama) | RankLLaMA re-ranking, part A: BM25 DL19/DL20, SPLADE++ DL20 (§3) | GPU T4×2 | Version 4 |
| [rlt-rankllama-b](https://www.kaggle.com/code/anhdung147/rlt-rankllama-b) | RankLLaMA re-ranking, part B: RepLLaMA DL19/DL20, SPLADE++ DL19 (§3) | GPU T4×2 | Version 1 |
| [rlt-train2](https://www.kaggle.com/code/anhdung147/rlt-train2) | Unsupervised RLT + Choppy / AttnCut / MtCut, all pipelines (§3) | GPU T4 | Version 1 |
| [rlt-bicut](https://www.kaggle.com/code/anhdung147/rlt-bicut) | BiCut, all pipelines (§3) | CPU | Version 1 |
| [rlt-e1-gpu-a](https://www.kaggle.com/code/anhdung147/rlt-e1-gpu-a) | E1 seed variance, seeds 42 and 1 (§4.1) | GPU T4 | Version 1 |
| [rlt-e1-gpu-b](https://www.kaggle.com/code/anhdung147/rlt-e1-gpu-b) | E1 seed variance, seeds 2 and 3 (§4.1) | GPU T4 | Version 1 |
| [rlt-e1-gpu-c](https://www.kaggle.com/code/anhdung147/rlt-e1-gpu-c) | E1 seed variance, seed 4 (§4.1) | GPU T4 | Version 1 |
| [rlt-e3](https://www.kaggle.com/code/anhdung147/rlt-e3) | E3 cross-retriever transfer, raw vs z-scored scores (§4.3) | GPU T4 | Version 1 |
| [rlt-e4](https://www.kaggle.com/code/anhdung147/rlt-e4) | E4 MonoT5 score as an extra feature (§4.2) | GPU T4 | Version 1 |

**Failed or superseded attempts**, kept public for transparency (§3.4):

| Notebook | What happened |
|---|---|
| [rlt-rankllama](https://www.kaggle.com/code/anhdung147/rlt-rankllama), versions 1–3 | v1: numpy/jax clash in the Kaggle image. v2: out of GPU memory (KV cache). v3: cancelled when the work was split into parts A/B. |
| [rlt-train](https://www.kaggle.com/code/anhdung147/rlt-train) | First RLT training run. It crashed after ~4 h when per-epoch checkpoints (~54 GB) filled the disk. Replaced by `rlt-train2` + `rlt-bicut`. |
| [kanphm/rlt-rankllama](https://www.kaggle.com/code/kanphm/rlt-rankllama) | Part B on the second account. Stuck in the GPU queue for 4 h; cancelled and run as `rlt-rankllama-b` instead. |
| [kanphm/rlt-gpu-probe](https://www.kaggle.com/code/kanphm/rlt-gpu-probe) | One-off test of L4 GPU availability; cancelled while queued. |
| [kanphm/rlt-e1a](https://www.kaggle.com/code/kanphm/rlt-e1a), [rlt-e1b](https://www.kaggle.com/code/kanphm/rlt-e1b), [rlt-e1c](https://www.kaggle.com/code/kanphm/rlt-e1c) | E1 on CPU sessions. Too slow (~8 min per model), so replaced by the `rlt-e1-gpu-*` jobs and cancelled. |

The input datasets (RankLLaMA inputs, first-stage runs, extension inputs) stay **private** because they contain
MS MARCO passage text. The notebooks' outputs are derived results.
