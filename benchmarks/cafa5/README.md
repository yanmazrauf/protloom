# CAFA5 ablation of example selection

This supplementary experiment isolates the effect of selecting examples for
each query. It uses one TabICLv2 estimator on a retrospective yeast subset.
The [main study](../temporal) evaluates the eight-estimator production method.

The control draws a seeded, class-stratified sample from the same reference
pools. The model, feature builder, candidate terms and context budget remain
constant. The tables label this control **fixed** and the query-dependent
selection rule **adaptive**. Comparisons with external methods are descriptive.

## Findings

Adaptive selection ranked first by observed BP Fmax. The paired BP difference
against BLAST was +0.1196 (95% interval +0.0554 to +0.2040). Against the local
10-NN control it was +0.0572 (−0.0047 to +0.1175). BLAST and the other
external controls used different source data, so this comparison cannot isolate
the effect of example selection.

| Aspect | Adaptive Fmax | Fixed Fmax | Paired difference [95% interval] | Direct candidate hits | Adaptive median / p95 (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MF | 0.1165 | 0.1014 | +0.0151 [−0.0214, +0.0668] | 81 / 122 (66.4%) | 7.09 / 9.76 |
| BP | 0.1546 | 0.1329 | +0.0218 [−0.0382, +0.0764] | 116 / 239 (48.5%) | 7.56 / 10.37 |
| CC | 0.2083 | 0.2085 | −0.0002 [−0.0606, +0.0534] | 150 / 189 (79.4%) | 7.50 / 9.97 |

All three intervals include zero. The same holds for the paired MAP contrasts
against fixed selection. There is insufficient evidence to attribute an improvement
to the adaptive selector. The cost difference is substantial. Local 10-NN took
8.8 to 9.7 ms per target and aspect at the median and achieved a higher CC Fmax
than either TabICL arm. The strongest observed MF and CC Fmax values came from
the non-experimental annotation baseline, which covered 33 and 21 of 48 targets,
respectively. All five local methods covered 48 of 48 targets in each aspect.

The two TabICL arms had identical proposals across all 144 protein-aspect pairs.
BP had the lowest direct retrieval rate. Of 335 BP positives before the evaluation
mask, 239 remained eligible and 116 appeared among the proposals. This distinction
matters when attributing missed annotations to retrieval or ranking.

![Paired differences for the selection control](effects.svg)

## Design

We used the [CAFA5 evaluation data](https://doi.org/10.5281/zenodo.20186533)
and the [CAFA5 study protocol](https://doi.org/10.64898/2026.04.27.716980).
The evaluation archive from [record 22381862](https://doi.org/10.5281/zenodo.22381862)
has the same published MD5 as the original release.

- **Population.** Reviewed *Saccharomyces cerevisiae* S288C proteins (taxon 559292)
  with prior knowledge in the evaluated aspect and at least one new non-root term
  in the March 2025 partial-knowledge file. We removed 26 accessions used in earlier
  pilots. Eligible counts were 744 MF, 1,544 BP and 423 CC before the terms-of-interest
  filter. Within each aspect we took the first 48 accessions by a fixed SHA-256
  ordering. The CPU budget determined the sample size. No outcomes were used to
  rank eligible targets. The 144 protein-aspect pairs represent 124 proteins.
- **Time boundaries.** Query annotations come from CAFA5 at the submission deadline
  (14 August 2023). The reference uses Swiss-Prot 2026_04 sequences and ProtT5 vectors.
  We intersected the December 2026 yeast GAF with the CAFA5 known protein-term pairs,
  excluded negative assertions and retained rows dated through 1 January 2023.
  The snapshot contains 6,733 vectors and 50,134 annotation rows, of which 43,971
  qualify as positives. Query accessions and identical sequences are excluded from
  retrieval. Taxonomy constraints and optional evidence were disabled.
- **Model.** Both TabICL arms use one estimator, seed 0, up to 128 candidates and
  512 context rows. The default service uses eight estimators. The fixed arm draws
  a class-stratified sample from the same pools. The adaptive arm changes pool
  allocation and example ranking. The report checks candidate identity per target.
- **Local controls.** Frequency ranks common terms in the reference. ProtT5 10-NN
  transfers labels by cosine-weighted voting. The restricted variant only scores
  retrieved candidates with positive neighbor support.
- **External controls.** We extracted the organizers' BLAST, cosine ProtT5 5-NN and
  non-experimental annotation predictions for the selected accessions. These methods
  have different reference data and information access. Only the evaluated targets,
  graph, knowledge exclusions and scoring protocol are shared.

## Reading the results

[Scores](scores.csv) give Fmax, information-weighted Fmax, minimum semantic
distance with information and unit weights, maximum coverage, and mean per-protein
average precision (MAP). Higher is better except for distance and runtime.
[Paired differences](contrasts.csv) subtract each comparator from adaptive TabICL.
[Run metadata](manifest.json) records input and prediction digests and software versions.

The pinned [CAFA-evaluator-PK](https://github.com/claradepaolis/CAFA-evaluator-PK/tree/e386b085e204ccfbd75a4f52c1a8b25987d8b465)
uses the 2023-01-01 graph, supplied terms of interest, known-term exclusions,
information accretion, fill propagation and no orphans. It sweeps thresholds from
0.001 to 0.999 in steps of 0.001. Fmax is the maximum harmonic mean of precision
over covered proteins and recall over all eligible proteins. It describes a curve,
not a threshold selected on independent validation data. Weighted Smin is the
minimum of the evaluator's `s_w` column over reported thresholds.

We independently recompute Fmax from the evaluator's propagated matrices and
require agreement within output rounding. AP integrates precision at distinct
positive scores over the increase in recall. Ties enter together. Missing positives
remain in the denominator. The retrieved count measures direct proposals before
evaluation propagation, so it is not an upper bound on the evaluator's recall.

The tables show evaluator output to four decimal places. Differences use unrounded
scores before display.

Intervals are pointwise 95% percentile intervals from 5,000 paired bootstrap
replicates per aspect (seed 0). We sample exact-sequence groups with replacement,
retain all accessions in each selected group and maximize F separately for each
method in each replicate. Closely related sequences may still be correlated.
Intervals exclude variation across seeds, snapshots and organisms. We make no
family-wise significance claims.

Median and 95th percentile times are wall seconds per target and aspect in the
local runner. Three jobs shared an AMD Ryzen 5 4600H CPU with other checks.
These timings exclude snapshot preparation, model initialization, shared query
resolution, evaluation and network latency. External submissions have no local
timings. The recorded times should not be used as endpoint latency estimates.

## Reproduction

Use Python 3.12 and `uv sync --frozen --extra model`. Run from the repository root.
Keep inputs and raw outputs outside Git. Match the hashes in the manifest before
comparing runs. Live upstream files change.

| Location | Input |
| --- | --- |
| `data/verification/cafa5-official-22381862/` | `full_evaluation.tar.gz` from Zenodo |
| `data/cafa5/` | `baselines.tar.gz` from Zenodo record 20186533 |
| `data/sources/swissprot-curated/` | Swiss-Prot `proteins.fasta.gz`, `per-protein.h5`, `reldate.txt` and UniProt yeast `yeast.gaf.gz` |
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

Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 2 for
prediction and 1 for scoring. Preparation requires a fresh snapshot directory.
Predictions resume from `results/cafa5/` on matching inputs. Scoring accepts
`--aspect MF`, `--aspect BP` or `--aspect CC` to process one aspect.

## Scope

This retrospective subset does not establish performance on a blind CAFA round.
Later sequence and annotation releases can introduce survivorship and revision
bias even after filtering. Coverage of unannotated proteins, other taxa and remote
homologs needs independent evaluation. Absence of a later annotation is not
evidence of biological absence. A confirmatory study should freeze historical
inputs, the deployed ensemble and model choices before a new evaluation window.
