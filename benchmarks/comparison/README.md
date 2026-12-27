# Protein function prediction under three levels of prior knowledge

## Research question

Does transferring annotations by shared GO terms improve the ranking
obtained from ProtT5 sequence similarity alone? We evaluated the frozen
[ProtLoom method](../../docs/method.md) against a supervised classifier,
a published convolutional network and archived CAFA5 predictions. The
same 819 proteins appeared in the [TabICL comparison](../ablation).
They were held out of method selection. This analysis reuses those targets
and does not constitute a second independent replication.

## Study population

We retained all 999 protein–aspect queries and 10,664 new associations
from the [CAFA5 evaluation archive](https://doi.org/10.5281/zenodo.22381862).
The test set comprised 224 human, 250 mouse, 142 rat and 203 yeast proteins.
The [sampling protocol](../ablation#study-design) excluded earlier evaluation
targets and close sequence matches, then separated 437 selection proteins
from the test set. We fixed the GO graph and reference annotation cutoff
at 1 January 2023. We used the published query annotations as of
14 August 2023 and evaluated subsequent annotations through March 2025.

| Task | Experimental evidence at the deadline | Proteins | Queries | New associations |
| --- | --- | ---: | ---: | ---: |
| NK | No known terms in any aspect | 208 | 307 | 4,627 |
| LK | Known terms only in other aspects | 314 | 340 | 4,254 |
| PK | Known terms in the requested aspect | 310 | 352 | 1,783 |

A protein can contribute queries to multiple aspects and to both LK and
PK. NK uses genuine no-knowledge targets. We did not simulate missing
knowledge by hiding existing annotations.

We withheld all 819 test proteins and 19 additional exact sequence
matches simultaneously, leaving **51,844 reference vectors**. The MLP
and local retrieval methods used this same pool. The earlier study
excluded each query and its exact copies separately. The changed reference
explains small differences in ProtLoom scores between reports. Other
reference homologs remained available. This design evaluates new
annotations in four species. Generalization to unseen families remains
an open question.

## Results

Each cell gives Fmax / MAP. We scored each aspect separately and averaged
the three estimates with equal weight. All methods received the same
ontology, query list, term restrictions and known-term exclusions.

### Methods with a shared local reference

| Method | NK | LK | PK |
| --- | ---: | ---: | ---: |
| ProtLoom | 0.514 / 0.543 | 0.504 / 0.517 | 0.185 / 0.221 |
| Sequence vote alone | 0.514 / 0.543 | 0.500 / 0.540 | 0.171 / 0.196 |
| ProtT5 MLP | 0.548 / 0.573 | 0.521 / 0.550 | 0.174 / 0.195 |
| ProtT5 10-NN | 0.443 / 0.411 | 0.477 / 0.443 | 0.143 / 0.140 |
| Nearest annotated sequence | 0.385 / 0.221 | 0.363 / 0.196 | 0.101 / 0.037 |

The MLP gave the highest average MAP on NK and LK. ProtLoom obtained
the highest MAP on PK. Its advantage over the MLP on PK was uncertain
after correction for multiple comparisons.

We repeated MLP training with two more random seeds as a sensitivity
analysis. Across seeds 0, 1 and 2, MAP ranged from 0.561 to 0.573 on NK,
0.548 to 0.550 on LK and 0.195 to 0.205 on PK. The direction of all three
comparisons with ProtLoom was stable. We retained seed 0 for inference.
The [scores](scores.csv) label the three runs `mlp`, `mlp1` and `mlp2`.

### Published weights and external predictions

| Method | NK | LK | PK |
| --- | ---: | ---: | ---: |
| ProteInfer | 0.461 / 0.416 | 0.489 / 0.456 | 0.172 / 0.165 |
| ESM–GRU submission | 0.517 / 0.529 | 0.491 / 0.519 | 0.215 / 0.214 |
| INGA predictions | 0.478 / 0.390 | 0.492 / 0.424 | 0.165 / 0.151 |
| SPROF-GO export | 0.507 / 0.459 | — | — |
| CAFA5 BLAST | 0.423 / 0.351 | 0.419 / 0.351 | 0.135 / 0.115 |
| CAFA5 ProtT5 5-NN | 0.446 / 0.364 | 0.433 / 0.329 | 0.151 / 0.092 |
| CAFA5 non-experimental evidence | 0.472 / 0.282 | 0.495 / 0.298 | 0.143 / 0.059 |

These methods differ in training data and access to prior knowledge.
The ESM–GRU submission achieved the highest PK Fmax (0.215). Its largest
PK advantage over ProtLoom was in cellular component (0.321 versus 0.268
MAP). The mean PK MAP difference favored ProtLoom by 0.007, with an
exploratory 95% interval of −0.018 to +0.031. The data do not establish
a ranking advantage over this submission.

External scores describe the specific prediction files. The public INGA
archive was updated on 12 August 2023. The ESM–GRU and SPROF-GO archives
were updated after the submission deadline, on 21 August 2023 and 8 January
2024, respectively. We cannot verify their training cutoffs or exclude
target overlap.

We ran ProteInfer on all 819 sequences. It returned an eligible score
of at least 0.001 on 276 NK, 327 LK and 346 PK queries. When restricted
to those queries, ProtLoom and ProteInfer achieved MAP of 0.554 and
0.438 for NK, 0.525 and 0.464 for LK, and 0.219 and 0.166 for PK.
The direction of the difference persisted at matched coverage.

SPROF-GO had a usable prediction for only one LK query and no PK queries.
Dashes mark those comparisons as uninterpretable. [Raw scores](scores.csv)
retain all queries, assigning zero recall and AP to unanswered queries.
On NK, SPROF-GO covered 282 of 307 queries. Restricting both rankings to
[shared predictions](common.csv), ProtLoom and SPROF-GO achieved MAP of
0.600 and 0.557 for MF, 0.296 and 0.202 for BP, and 0.733 and 0.733 for CC.
Conditioning on coverage changes the population and can introduce bias.

### Results by GO aspect

| Task | Aspect | Queries | ProtLoom | Sequence vote | MLP | ProteInfer | ESM–GRU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NK | MF | 71 | 0.580 / 0.594 | 0.580 / 0.594 | 0.609 / 0.627 | 0.565 / 0.482 | 0.542 / 0.534 |
| NK | BP | 123 | 0.299 / 0.300 | 0.299 / 0.300 | 0.337 / 0.322 | 0.288 / 0.229 | 0.339 / 0.289 |
| NK | CC | 113 | 0.662 / 0.736 | 0.662 / 0.736 | 0.697 / 0.769 | 0.530 / 0.539 | 0.671 / 0.765 |
| LK | MF | 116 | 0.486 / 0.471 | 0.512 / 0.548 | 0.532 / 0.559 | 0.520 / 0.463 | 0.480 / 0.503 |
| LK | BP | 118 | 0.390 / 0.374 | 0.363 / 0.356 | 0.384 / 0.377 | 0.366 / 0.307 | 0.357 / 0.331 |
| LK | CC | 106 | 0.638 / 0.707 | 0.626 / 0.716 | 0.648 / 0.715 | 0.581 / 0.599 | 0.635 / 0.723 |
| PK | MF | 111 | 0.196 / 0.223 | 0.178 / 0.199 | 0.178 / 0.197 | 0.154 / 0.147 | 0.228 / 0.220 |
| PK | BP | 122 | 0.146 / 0.173 | 0.127 / 0.133 | 0.113 / 0.111 | 0.151 / 0.122 | 0.128 / 0.103 |
| PK | CC | 119 | 0.213 / 0.268 | 0.209 / 0.256 | 0.230 / 0.276 | 0.210 / 0.225 | 0.288 / 0.321 |

### Contribution of annotation transfer

The following differences are ProtLoom MAP minus control MAP. Brackets
show paired, multiplicity-adjusted 99.55% percentile intervals.

| Control | NK | LK | PK |
| --- | ---: | ---: | ---: |
| ProtT5 MLP | -0.029 [-0.052, -0.007] | -0.033 [-0.058, -0.008] | +0.026 [-0.003, +0.059] |
| Local 10-NN | +0.133 [+0.094, +0.178] | +0.074 [+0.042, +0.108] | +0.081 [+0.045, +0.120] |
| ProteInfer | +0.127 [+0.071, +0.180] | +0.061 [+0.020, +0.103] | +0.057 [+0.014, +0.097] |
| Sequence vote | Identical | -0.023 [-0.041, -0.004] | +0.025 [+0.002, +0.051] |

![Adjusted MAP differences for the MLP and annotation comparisons.](effects.svg)

The sequence vote is identical to ProtLoom for NK. In PK, combining
sequence and annotation votes improved MAP in all three aspects, with
the largest observed change in BP (+0.040). For LK the same rule hurt
MF (−0.076), improved BP (+0.018) and slightly reduced CC (−0.010).
The effect of shared annotations therefore depends on the knowledge
available for the requested function. Differences in species and term
composition between groups prevent a causal interpretation across tasks.

The NK gain over 10-NN cannot come from annotation overlap. ProtLoom
changes neighborhood size, weighting and eligibility together. These
experiments do not isolate their individual effects.

### Variation across species

We recomputed the [per-query results](targets.csv) within each species,
again weighting the three aspects equally. The table gives differences in
MAP. Positive values favor ProtLoom.

| Species | Queries (NK / LK / PK) | vs. MLP, NK | vs. MLP, LK | vs. MLP, PK | vs. sequence, PK |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human | 76 / 102 / 94 | -0.016 | -0.045 | +0.044 | +0.013 |
| Mouse | 124 / 112 / 79 | -0.038 | -0.047 | +0.006 | +0.018 |
| Rat | 50 / 42 / 83 | -0.035 | -0.024 | -0.001 | +0.020 |
| Yeast | 57 / 84 / 96 | -0.059 | -0.012 | +0.047 | +0.046 |

The MLP led on NK and LK in all four species. For PK, the largest
differences favoring ProtLoom over the MLP occurred in human and yeast.
These estimates are descriptive. Some subgroups were small, including
only four rat queries for molecular function in LK.

## Methods

- **ProtLoom** uses the production settings and CPU implementation.
  We retained the complete positive ranking. The sequence control reads
  the sequence vote before averaging and applies the same exclusions.
  This isolates the incremental contribution of the annotation vote.
- **Local 10-NN** transfers labels with positive cosine weights from the
  ten closest ProtT5 vectors. The **nearest annotated sequence** control
  uses the [FANTASIA cosine, k = 1 configuration](https://fantasia.readthedocs.io/en/latest/explanation/similarity_and_transfer.html)
  as a reference design. We implemented the search locally on the matched
  database, merging labels for identical reference sequences and assigning
  the clipped cosine to each term. This is an adaptation of the retrieval
  rule. We did not run the full [FANTASIA pipeline](https://www.nature.com/articles/s42003-025-08651-2).
- **ProtT5 MLP** uses the [previously fixed training schedule](../validation/mlp.py).
  We standardized vectors within each aspect's training set. The network
  has a 512-unit hidden layer, layer normalization, ReLU, dropout of 0.3
  and sigmoid outputs. AdamW minimized binary cross-entropy over propagated
  labels for 20 epochs at a learning rate of 0.001 and batch size of 256.
  We fitted 4,696 MF, 14,668 BP and 1,908 CC terms on 24,774, 25,681 and
  26,195 annotated reference proteins, respectively. Seed 0 is the main run.
- **[ProteInfer](https://elifesciences.org/articles/80942)** used the authors'
  pretrained GO network 13703706 and full sequences for all 819 proteins.
  We did not retrain or ensemble the published weights.
- **External predictions** came from the [CAFA5 baselines](https://doi.org/10.5281/zenodo.20186533)
  and three public archives listed below. For the ESM–GRU file we use the
  contributor's filename to label the submission. Its full training recipe
  is unavailable. We use the SPROF-GO export separately from QuickGO.
  We did not train or rerun these external systems.

## Scoring and uncertainty

We mapped identifiers to the frozen ontology and propagated the maximum
descendant score along `is_a` and `part_of` before removing roots, known
terms and terms outside the official evaluation list. A query with no
prediction contributes zero AP and zero recall. [Coverage](scores.csv)
counts queries with at least one score of 0.001 or greater.

[Fmax](../metrics.py) maximizes the harmonic mean of precision and recall
on thresholds 0.001 through 0.999 in steps of 0.001. Precision averages
over covered queries at each threshold and recall over all queries.
Average precision groups equal scores and includes missed positives in
the denominator. MAP averages AP across proteins within each aspect.

We drew 5,000 paired bootstrap samples of proteins within each organism,
retaining all queries for each sampled protein and reselecting Fmax
thresholds in each draw. We used a Bonferroni correction across 11 MAP
contrasts (three tasks against MLP, 10-NN and ProteInfer, plus the LK and
PK sequence ablations). Other intervals are exploratory pointwise 95%
intervals. All differences use unrounded estimates. Intervals condition on the fitted models and reference.
They do not include uncertainty in pretraining, curation or model selection.

The study is retrospective. Reference labels were filtered against the
historical knowledge state, but the archived Swiss-Prot vectors and GOA
source files were assembled later. Unrecorded functions can be real
positives. The metrics are specific to this cohort and scoring protocol.

## Reproduction

This study used the [earlier transfer implementation](https://github.com/yanmazrauf/protloom/tree/1157cf3197dacb76d9368b21df36646346756367).
Use that revision to reproduce these scores. See the
[current study](../transfer) for the revised retrieval rule.

Use Python 3.12 from the repository root. Start with a clean
`data/comparison/` directory. Recreate the [CAFA5 reference](../cafa5#reproduction)
and [frozen cases](../ablation#reproduction) through
`python -m benchmarks.ablation.cohort`. The TabICL runs are unnecessary.
Restore `data/cafa5/baselines.tar.gz` from Zenodo record 20186533 and the
[ProteInfer checkpoint](../validation#reproduction) at
`data/validation/proteinfer.tar.gz`.

Save the following Kaggle ZIP downloads without extracting them. The
[manifest](manifest.json) records file hashes. The INGA link refers to
the complete archive. The other two use the indicated single-file download.

| Public record | Contents | Filename in `data/comparison/` |
| --- | --- | --- |
| [SPROF-GO, version 1](https://www.kaggle.com/datasets/zmcxjt/sprof-quickgo/versions/1) | `sprof_submission.tsv` | `sprof.download` |
| [INGA, version 31](https://www.kaggle.com/datasets/jbomitchell/inga-cafa5-predictions/versions/31) | All 94 files | `inga.download` |
| [ESM–GRU, version 9](https://www.kaggle.com/datasets/takanashihumbert/cafa-esm-2560-submission/versions/9) | `ESM1280_3000to80_600to50_800to30_GRU.tsv` | `esm.download` |

```sh
uv sync --frozen --extra model
export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
uv run --no-sync python -m benchmarks.comparison.predict mlp
uv run --no-sync python -m benchmarks.comparison.predict seeds
uv run --no-sync python -m benchmarks.comparison.predict transfer
uv run --isolated --no-project --python 3.12 --with tensorflow==2.20.0 python benchmarks/validation/proteinfer.py --root data/comparison
uv run --no-sync python -m benchmarks.comparison.external
uv run --no-sync python -m benchmarks.comparison.report
```

[All metrics and intervals](scores.csv) · [Per-query AP](targets.csv) ·
[Shared prediction coverage](common.csv) · [Checksums](manifest.json)
