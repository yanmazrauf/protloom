# CAFA5 evaluation on held-out proteins

This study evaluated an [earlier scoring rule](https://github.com/yanmazrauf/protloom/tree/806a83f482bcc921f291a12336989a334bd1fafb/benchmarks/cafa5). Use that revision for reproduction. See the [current validation](../validation) for the deployed method.


**Question.** Does ProtLoom recover more newly recorded functions than
cosine-weighted ProtT5 10-NN when the reference proteins and known annotations
are identical? We compare the original score with each of its components,
term frequency and three published CAFA5 baselines.

## Results

ProtLoom improved the ordering of newly recorded terms relative to local
10-NN across all three GO aspects. The evidence for a gain at a common
threshold was strongest in biological process (BP).

| Aspect | Fmax, ProtLoom / 10-NN | Δ Fmax [98.33% CI] | MAP, ProtLoom / 10-NN | Δ MAP [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Molecular function (MF) | 0.156 / 0.144 | +0.012 [−0.016, +0.042] | 0.203 / 0.159 | +0.045 [+0.025, +0.065] |
| Biological process (BP) | 0.149 / 0.113 | +0.036 [+0.012, +0.060] | 0.155 / 0.109 | +0.046 [+0.024, +0.068] |
| Cellular component (CC) | 0.261 / 0.225 | +0.035 [−0.003, +0.067] | 0.291 / 0.203 | +0.088 [+0.066, +0.111] |

![Paired Fmax differences with Bonferroni-adjusted intervals for three comparisons.](effects.svg)

Differences use unrounded scores. The 95% interval for CC Fmax was
[+0.003, +0.060]. Its lower bound fell below zero after correction. MAP
is a secondary outcome. Its intervals are pointwise.

### Results by organism

Cells show MAP for ProtLoom / local 10-NN on 64 targets. Each organism
contributed equally to the pooled MAP. The [organism table](species.csv)
also gives coverage and Fmax for every method. Subgroup Fmax values use
separately optimized thresholds, so their mean need not equal pooled Fmax.

| Organism | MF | BP | CC |
| --- | ---: | ---: | ---: |
| Human | 0.243 / 0.168 | 0.170 / 0.113 | 0.395 / 0.274 |
| Mouse | 0.251 / 0.236 | 0.137 / 0.074 | 0.293 / 0.207 |
| Rat | 0.130 / 0.111 | 0.136 / 0.109 | 0.218 / 0.131 |
| Yeast | 0.190 / 0.119 | 0.176 / 0.141 | 0.259 / 0.200 |

The largest observed MAP difference was in human CC (+0.121). The smallest
was in mouse MF (+0.015). These subgroup estimates are descriptive.

### Information content and coverage

Each cell compares ProtLoom / local 10-NN. Lower Smin is better.

| Aspect | Weighted Fmax | Weighted Smin | Hits across full ranking | New pairs |
| --- | ---: | ---: | ---: | ---: |
| MF | 0.160 / 0.142 | 7.025 / 7.104 | 568 / 322 | 727 |
| BP | 0.146 / 0.114 | 9.593 / 9.601 | 1,275 / 762 | 2,388 |
| CC | 0.249 / 0.218 | 7.472 / 7.524 | 966 / 527 | 1,177 |

ProtLoom covered all 256 targets per aspect. Its full ranking reached
more observed terms in every aspect. Longer lists can raise the hit count
without improving precision. For example, the frequency baseline reached
1,039 CC pairs but had an Fmax of 0.167.

### Scoring components and published baselines

Each cell reports Fmax / MAP.

| Method | MF | BP | CC |
| --- | ---: | ---: | ---: |
| ProtLoom | 0.156 / 0.203 | 0.149 / 0.155 | 0.261 / 0.291 |
| Local ProtT5 10-NN | 0.144 / 0.159 | 0.113 / 0.109 | 0.225 / 0.203 |
| TabICLv2 component | 0.155 / 0.197 | 0.146 / 0.153 | 0.235 / 0.267 |
| Term frequency | 0.085 / 0.102 | 0.119 / 0.119 | 0.167 / 0.169 |
| CAFA5 BLAST | 0.148 / 0.138 | 0.076 / 0.056 | 0.223 / 0.179 |
| CAFA5 ProtT5 5-NN | 0.155 / 0.102 | 0.089 / 0.044 | 0.227 / 0.149 |
| CAFA5 non-experimental | 0.174 / 0.087 | 0.120 / 0.038 | 0.262 / 0.129 |

The final averaging step increased MAP over the extracted TabICLv2 scores
by 0.006 in MF, 0.002 in BP and 0.025 in CC. Only the CC difference had
a pointwise 95% interval above zero [+0.006, +0.045]. All three Fmax
intervals for this ablation included zero. The tabular model itself uses
neighbor features, so these differences isolate the final averaging step.

In BP, ProtLoom exceeded the published BLAST baseline by 0.073 Fmax
(95% interval +0.042 to +0.100). The non-experimental baseline led on
MF and CC Fmax, covering 188 and 189 targets, respectively. Comparisons
with published methods are exploratory because the available evidence differs.

See [all scores and timings](scores.csv), [paired differences](contrasts.csv)
and [per-protein counts and average precision](targets.csv).

## Cohort and exclusions

We used the partial-knowledge task from the [CAFA5 evaluation archive](https://doi.org/10.5281/zenodo.22381862)
and the [CAFA5 study protocol](https://doi.org/10.64898/2026.04.27.716980).
A target needed a reviewed sequence, a ProtT5 vector, a known annotation
in the aspect at the submission deadline (14 August 2023) and at least one
new term of interest in the March 2025 evaluation. We propagated labels in
the GO graph before removing roots and terms implied by the known annotations.

| Organism | Taxon | Eligible MF | Eligible BP | Eligible CC | Selected per aspect |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human | 9606 | 2,681 | 3,609 | 1,869 | 64 |
| Mouse | 10090 | 1,046 | 2,727 | 876 | 64 |
| Rat | 10116 | 471 | 971 | 325 | 64 |
| Yeast (S288C) | 559292 | 605 | 1,355 | 301 | 64 |

We excluded the [566 accessions](excluded.txt) associated with earlier
evaluations and their exact sequence matches. Within each organism and
aspect, we sorted eligible accessions by SHA-256 of
`protloom-multispecies-pk:<accession>` and retained the first 64 distinct
sequences, skipping duplicates across organisms. Equal allocation prevents
the largest pool from dominating the sample. The CPU budget determined
the number per group. The 768 protein–aspect pairs represent 652 distinct
proteins with 652 distinct sequences. A protein can qualify in several aspects.

The reference contains 52,686 Swiss-Prot records and 52,682 ProtT5 vectors
from release 2026_04. We used the CAFA5 GO graph dated 1 January 2023.
We retained GOA rows dated through that day only if their protein–term pair
appeared in `known_t0.tsv` and the assertion lacked a `NOT` qualifier.
Of 519,903 annotation rows, 353,558 met the positive evidence policy.
The query and identical sequences were excluded from neighbor search.
All four organisms shared a reference. Taxon filtering, optional evidence
and live lookups were disabled.

### Scope of inference

The [prior yeast sample](https://github.com/yanmazrauf/protloom/tree/8472d866d59cfcf416d489fee48d2fa768a10aee/benchmarks/cafa5)
and this evaluation use the same CAFA5 release. Target identities are new,
but related proteins may occur in development, evaluation and reference data.
The sequences and GOA files postdate the challenge. Filtering on annotation
dates and known pairs cannot undo later revisions or survivorship bias.
These results support a retrospective comparison on partially annotated
proteins. Generalization to new families, entirely unannotated proteins and
future releases remains open.

## Comparators

| Method | Inputs and role |
| --- | --- |
| ProtLoom | Eight TabICLv2 estimators, 512 context rows at most, and cosine-weighted transfer from ten neighbors. Equal weights were fixed before this run. |
| Local 10-NN | Same query vector, eligible proteins and propagated reference labels. This is the primary comparison. |
| TabICLv2 component | Scores from the same prediction call before adding neighbor votes. This ablation isolates the contribution of the final scoring step. |
| Frequency | Term prevalence among reference proteins annotated in the same aspect. |
| CAFA5 BLAST | Published sequence alignment baseline. |
| CAFA5 ProtT5 5-NN | Published cosine embedding baseline with five neighbors. |
| CAFA5 non-experimental | Published transfer of annotations supported by non-experimental evidence. |

The [external predictions](https://doi.org/10.5281/zenodo.20186533) use the
same evaluation targets, ontology, exclusions and threshold grid. They have
different reference data and evidence access. Their results are descriptive.
We make no comparison to a global leaderboard score from a different population.

## Metrics and uncertainty

The pinned [CAFA-evaluator-PK](https://github.com/claradepaolis/CAFA-evaluator-PK/tree/e386b085e204ccfbd75a4f52c1a8b25987d8b465)
uses the official terms of interest, information accretion table, known-term
exclusions, fill propagation and orphan removal. It sweeps thresholds from
0.001 to 0.999 in steps of 0.001.

- **Fmax** maximizes the harmonic mean of mean precision over covered proteins
  and mean recall over all targets. A shared threshold is selected per method
  and aspect. It describes the curve and does not specify a deployment threshold.
  We recompute Fmax from propagated matrices and check agreement with the
  evaluator within rounding tolerance.
- **MAP** averages per-protein precision weighted by successive recall gains.
  Ties enter together. Missing positives remain in the denominator.
- **Weighted Fmax and Smin** use the supplied information accretion weights.
  Smin minimizes the semantic distance between remaining uncertainty and
  misinformation over thresholds. Lower Smin is better.
- **Coverage** is the largest fraction of targets receiving a prediction
  across the threshold grid. Hits count observed protein–term pairs assigned
  a positive score after propagation. Unobserved annotations may be incomplete.
- **Paired uncertainty** uses 5,000 bootstrap draws within each organism
  and aspect, with 64 distinct sequences as sampling units in each stratum. All methods share each draw. Each Fmax threshold is
  reselected within the draw. We report percentile intervals at 95% and,
  for the three primary Fmax contrasts, Bonferroni-adjusted intervals at
  98.33%. Other contrasts are exploratory. Related proteins and shared
  publications can produce additional dependence.
- **Runtime** is elapsed CPU-host time per target and aspect, measured by the
  runner. It excludes snapshot construction, shared query resolution and
  evaluation. Other jobs ran on the same machine. One CC call (Q8CDK3) spanned
  a host suspension. We excluded elapsed times of an hour or more from
  timing summaries only (`timed_n`). The accuracy analysis includes that
  protein. Timings are descriptive. External
  submissions and the extracted ablation have no independent timing.

## Sequence encoder check

Could a general-purpose embedding model retrieve useful neighbors directly
from amino acid strings? We ran a separate, exploratory leave-one-out
comparison on the 652 unique sequences. Each query could retrieve any of
the other 651 proteins. Both encoders used the same historical labels,
positive cosine weights and known-term exclusions. No evaluation labels
were transferred. This small reference set is enriched for proteins that
later gained annotations. Its scores cannot be compared directly with
the full-reference results above.

We used the text encoder of [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2)
locally. Each unspaced sequence followed the prompt
`task: sentence similarity | query: `. We averaged the last hidden states
over all tokens without truncation and normalized each 768-dimensional
vector. ProtT5 used the stored UniProt vectors. The table gives Fmax / MAP
on 256 targets per aspect. The mean combines the two sets of term scores
with equal weights. Neither TabICLv2 nor its context features enter this test.

| Retrieval rule | MF | BP | CC |
| --- | ---: | ---: | ---: |
| ProtT5, 10 neighbors | 0.111 / 0.108 | 0.126 / 0.109 | 0.186 / 0.179 |
| EmbeddingGemma 2, 10 neighbors | 0.075 / 0.075 | 0.104 / 0.106 | 0.156 / 0.154 |
| Mean of both 10-neighbor scores | 0.106 / 0.118 | 0.136 / 0.124 | 0.189 / 0.202 |
| ProtT5, 20 neighbors | 0.103 / 0.120 | 0.135 / 0.122 | 0.202 / 0.205 |

ProtT5 scored higher on both metrics in all three aspects at equal depth.
The mean improved MAP over ProtT5 at depth ten, but it could draw evidence
from up to twice as many proteins. We therefore added a post hoc control
with 20 ProtT5 neighbors. Against that control the MAP differences were
−0.002 (MF), +0.002 (BP) and −0.003 (CC). All three paired 95% intervals
included zero. The [encoder results](encoders.csv) show differences from
the ten-neighbor reference. The comparison script also prints the intervals
against 20 neighbors. These exploratory intervals have no multiplicity
adjustment. This experiment leaves the production encoder unchanged.

## Reproduction

Use Python 3.12 and `uv sync --frozen --extra model`. Run from the repository root.
The [evaluated source](https://github.com/yanmazrauf/protloom/commit/3d912fe54150bd7466d4133d108b5fb2c22b2b93)
fixes the inference code and cohort selection. The current reporting scripts
include the evaluation checks. Keep inputs and raw outputs outside Git. Match the hashes in the [manifest](manifest.json) before
comparing runs. Live upstream files change.

| Location | Input |
| --- | --- |
| `data/verification/cafa5-official-22381862/` | `full_evaluation.tar.gz` from Zenodo |
| `data/cafa5/` | `baselines.tar.gz` from Zenodo record 20186533 |
| `data/sources/swissprot-curated/` | Swiss-Prot `proteins.fasta.gz`, `per-protein.h5`, `reldate.txt` |
| `data/temporal/sources/` | GOA files `{human,mouse,rat,yeast}-after.gaf.gz` from 2 December 2026, as in the [temporal study](../temporal) |
| `models/` | Pinned TabICLv2 checkpoint from the [runbook](../../docs/runbook.md#local-prediction-setup) |

```sh
uv run --no-sync python -m research.cafa5 prepare
uv run --no-sync python -m research.cafa5 MF
uv run --no-sync python -m research.cafa5 BP
uv run --no-sync python -m research.cafa5 CC
uv run --no-sync python -m benchmarks.cafa5.score extract
uv run --no-sync python -m benchmarks.cafa5.score internal
uv run --no-sync python -m benchmarks.cafa5.score external
uv run --no-sync python -m benchmarks.cafa5.report
```

Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 5 for
prediction and 1 for scoring. Preparation requires a fresh snapshot directory.
Predictions resume from `results/cafa5-multispecies/` on matching inputs. Scoring accepts
`--aspect MF`, `--aspect BP` or `--aspect CC` to process one aspect.


For the optional encoder check, run the following after preparation.
The [script](encoders.py) pins the model revision and verifies the weights.

```sh
uv run --no-sync python -m benchmarks.cafa5.encoders download
uv run --no-sync python -m benchmarks.cafa5.encoders encode
uv run --no-sync python -m benchmarks.cafa5.encoders compare
```
