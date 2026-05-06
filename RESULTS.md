# BetwiXT — experiments and results

This document summarises a clean donor-as-query annotation comparison
against scGPT on HLCA, and a multi-level hierarchy stress test built on
top of it.

---

## 1. HLCA donor-as-query — clean setup

The HLCA experiment evaluates how well each method annotates a
**completely held-out donor**. Setup:

* **Reference** (training): 6 HLCA donors — A26, A32, A37, A40, A43, A44 —
  totalling 116 226 cells. The BetwiXT backbone is trained from scratch on
  these 6 donors only; A47 is never seen during pretraining.
* **Query** (evaluation): donor A47 with 13 086 cells after filtering
  level-2 fallback labels (`2_*`).
* **Cell-type vocabulary**: Azimuth `ann_level_3`, 23 final classes
  after dropping fallback labels.
* **BetwiXT pretraining**: 100 epochs of self-supervised dual-view
  training (recon + KL + cross-view alignment), with the level-3 marker
  membership matrix used inside view-B.

We tested two classifier-head variants on top of the frozen BetwiXT
backbone:

| Variant                  | Accuracy | Macro-F1 | Weighted-F1 | Trained α |
| ------------------------ | -------: | -------: | ----------: | --------: |
| **No-marker** (MLP only) | **0.9273** | **0.7817** | **0.9293** | —          |
| Marker-aware (MLP + prior bias) | 0.9235 | 0.7583 | 0.9262 | 1.05 |

The marker-aware head adds an explicit `α · BN(marker_expr @ M)` bias on
the class logits, where `M` is the (172 marker genes × 23 cell types)
row-normalised membership matrix. The intent was to make the prior
information explicit at the head; in practice the marker-aware head is
slightly worse than the plain MLP head. Two reasons stand out:

1. The backbone embedding `z` already encodes marker information — the
   view-B token stream sees `gene_emb + value_emb + CellTypeMembershipEncoder(M[g])`
   during SS pretraining, so by the time the head sees `z` the prior is
   already internalised. Adding it again as an additive bias is mostly
   redundant.
2. Binary membership is too rigid for graded biology — a gene either
   "marks" a class or doesn't. Continuous expression patterns produce
   softer separation that the MLP head learns more robustly.

The trained α landed at 1.05 (init 1.0) — the optimiser found the prior
weakly useful but not strongly so.

---

## 2. scGPT annotation comparison — recipe-matched

We then ran the standard `Tutorial_Annotation.ipynb` recipe on the same
data: a fresh `TransformerModel` with `n_cls=23, nlayers_cls=3,
cell_emb_style="cls"`, loaded with the pretrained `scGPT_human`
checkpoint (135 / 169 params transferred), and fine-tuned with pure
cross-entropy for 10 epochs. The reference set was sub-sampled to 30 K
cells (27 K train / 3 K val) to match Tutorial defaults.

Three-way comparison on A47 (frozen-head BetwiXT vs scGPT vs marker-aware):

| Method                                | Accuracy | Macro-F1 | Weighted-F1 |
| ------------------------------------- | -------: | -------: | ----------: |
| **scGPT** (pretrained, 10ep CE FT)    | **0.9354** | 0.7687 | **0.9343** |
| **BetwiXT no-marker** (no pretrain)   | 0.9273   | **0.7817** | 0.9293    |
| BetwiXT marker-aware                  | 0.9235   | 0.7583   | 0.9262      |

Read-out:

* **Accuracy / weighted-F1**: scGPT wins by ≈0.8 / 0.5 percentage points
  — its CellxGene pretraining gives it better calibration on the
  high-support classes.
* **Macro-F1**: BetwiXT no-marker wins by ≈1.3 points, primarily because
  it does much better on the long tail (Rare, SM activated stress
  response, Submucosal Secretory, EC arterial).

This is despite scGPT having a pretrained backbone (millions of cells in
CellxGene) while BetwiXT trains from scratch on 116 K HLCA cells — the
recipes used here are each method's published default, so the comparison
reflects "best practice per method" rather than equal compute.

---

## 3. Joint backbone + classifier fine-tuning

The frozen-head setup in §1 leaves the backbone untouched while training
the classifier. scGPT's tutorial instead **trains the backbone and CLS
head jointly** with cross-entropy. To make a recipe-matched comparison,
we added a second phase to BetwiXT:

```
Phase 1 (SS):       100 ep,  recon + KL + align            (unchanged from §1)
Phase 2 (joint FT): 15 ep,   recon · 0.01 + CE · 1.0 + align · 0.1
                             — backbone + classifier head trained together
```

The small recon / align weights act as regularisers that prevent feature
collapse during joint FT — BetwiXT lacks scGPT's external pretraining
buffer, so we keep a light reconstruction signal alive. The Phase-1
backbone is cached after pretraining so Phase 2 (and the multi-level
follow-up in §4) skip the 55-min SS pretraining.

| Variant                          | Accuracy | Macro-F1 | Weighted-F1 |
| -------------------------------- | -------: | -------: | ----------: |
| BetwiXT frozen-head (§1)         | 0.9273   | 0.7817   | 0.9293      |
| **BetwiXT joint FT**             | **0.9459** | **0.8567** | **0.9469** |
| scGPT joint FT (§2)              | 0.9354   | 0.7687   | 0.9343      |
| Δ (joint FT − frozen)            | **+0.019** | **+0.075** | **+0.018** |
| Δ (BetwiXT joint FT − scGPT)     | **+0.011** | **+0.088** | **+0.013** |

Joint FT lifts BetwiXT from "comparable to scGPT" to "ahead on every
metric". The macro-F1 jump (+7.5 over frozen, +8.8 over scGPT) is the
most striking — once the classifier gradient flows back through the
backbone, the encoder learns subspaces dedicated to underrepresented
classes that the frozen variant could not distinguish.

![](figures/fig1_joint_ft_effect.png)

---

## 4. Multi-level annotation — train at L3, evaluate at L3 / L4 / L5

The BetwiXT backbone is conditioned on **level-3 marker prior** during
pretraining. We tested whether that prior generalises down to finer
hierarchies by holding the SS backbone fixed and re-running the joint FT
phase separately at three label levels:

| Level | Total raw classes | After `≥5` ref-cell filter | Cells available |
| ----: | ----------------: | -------------------------: | --------------: |
|  3    | 24                | 23                         | 127 635         |
|  4    | 50                | 37                         | 110 328         |
|  5    | 60                | 14                         |  14 067         |

scGPT was run with the same per-level setup
(`Tutorial_Annotation` recipe, fresh CLS head per level, 10 epochs joint
FT, `n_cls` set to the level vocab).

| Level | n_classes | Method      | Accuracy | Macro-F1 | Weighted-F1 |
| :---: | :-------: | :---------- | -------: | -------: | ----------: |
| **3** | 23        | scGPT       | 0.9355   | 0.8106   | 0.9355      |
|       |           | **BetwiXT** | **0.9418** | **0.8420** | **0.9428** |
| **4** | 37        | scGPT       | 0.8590   | 0.6085   | 0.8589      |
|       |           | **BetwiXT** | **0.8704** | **0.6965** | **0.8681** |
| **5** | 14        | **scGPT**   | **0.8938** | **0.6989** | **0.8903** |
|       |           | BetwiXT     | 0.8716   | 0.6522   | 0.8680      |

![](figures/fig2_multilevel_comparison.png)

### Read-out

**Level 3 & 4 — BetwiXT wins on every metric.** The level-3 marker prior
baked into the SS backbone transfers cleanly to a 37-way level-4 split:
marker genes for `T cell lineage` are still informative for separating
`CD4 T cells / CD8 T cells / NK cells`, even though those finer
distinctions were never targets during pretraining. BetwiXT's level-4
macro-F1 lead of +8.8 points is driven mostly by rare classes:

* **DC1** (n=16): scGPT 0.095 → BetwiXT **0.583** (+0.49)
* **Subpleural fibroblasts** (n=15): scGPT 0.000 → BetwiXT **0.571** (+0.57)
* **SMG mucous** (n=10): scGPT 0.571 → BetwiXT **1.000** (+0.43)
* **Goblet** (n=116): scGPT 0.398 → BetwiXT **0.582** (+0.18)
* **Basal resting** (n=264): scGPT 0.813 → BetwiXT **0.911** (+0.10)

![](figures/fig3_level4_per_class_scatter.png)

**Level 5 — scGPT wins.** Only 14 classes survive support filtering and
total training data drops 10× to ~11 K cells. Two effects compound: at
this scale, scGPT's external pretraining advantage outweighs BetwiXT's
marker prior; and the support filter throws away most of the rare
classes that BetwiXT was good at, eroding its niche advantage.

### When the marker prior helps and when it hurts

The level-3 prior helps BetwiXT **as long as level-4 sub-types still
respect level-3 partitions** — which they almost always do biologically
(a CD8 T cell is still a T cell). The prior contributes nothing inside a
level-3 group (CD4 vs CD8 within `T cell lineage` — both methods are
within ±1 F1). And it actively hurts when level-4 classes cross level-3
boundaries: `Suprabasal` is a sub-state of `Basal`, and BetwiXT gets
0.530 vs scGPT's 0.709 there because the prior puts both on the wrong
side of a hard boundary. scGPT, with a flatter prior, stays neutral on
such cases.

---

## Bottom line

| Setting                  | Winner                                          |
| ------------------------ | ----------------------------------------------- |
| HLCA L3 frozen-head      | scGPT on accuracy, BetwiXT on macro-F1          |
| HLCA L3 joint FT         | **BetwiXT** on every metric (+1.1% acc, +8.8 macro-F1) |
| HLCA L4                  | **BetwiXT** on every metric (+1.1% acc, +8.8 macro-F1) |
| HLCA L5 (low data)       | **scGPT** on every metric                       |

BetwiXT — trained from scratch, no external pretraining — is competitive
with or better than scGPT on data-rich annotation regimes (HLCA level
3-4, ~100 K cells). The marker-prior view-B encoding gives it a clear
edge on long-tail / rare classes. scGPT's CellxGene pretraining still
dominates in the low-data regime (HLCA level 5, ~11 K cells), where
BetwiXT lacks comparable knowledge transfer.
