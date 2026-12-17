# Research evaluation

The [four-organism temporal study](../benchmarks/temporal) evaluates the eight-estimator
production configuration against two baselines. Its earlier and later annotation
files are physically separate. The table in the main README comes from this study.

The [CAFA5 yeast benchmark](../benchmarks/cafa5) has its own scoring and reporting
commands. It uses the official terms of interest and threshold grid, and derives
weighted Smin from the evaluation curves. The generic runner below also supports
synthetic fixtures and other temporal splits.

Research runs require an explicit research snapshot and use local artifacts and
inputs. Research configurations are in [`research/configs`](../research/configs).
Research arms are named `<policy>[+structure-fixed|+structure-adaptive][+generative]`
(`research/runner.py`). Each run writes `candidates/<method>.tsv`, records channel status
per target, and the evaluation reports channel availability and per-source candidate
recall over all targets and over the eligible subset. The pinned evaluator reports
F-max and unit-weight S-min from its `f` and `s` outputs. An information-accretion
table enables the separate weighted F-max output. The adapter does not extract
an information-weighted S-min.

A run using the official target files with a reference reconstructed from a newer
GOA release is a retrospective comparison. Record the GOA and sequence source
releases and the cutoff alongside the official evaluator and target data version.

## Interpreting the diagnostics

Candidate recall counts observed targets found in the recorded proposals. Scored recall
counts observed targets with a returned score. Both use the same denominator after GO
propagation and removal of roots and known annotations. Micro recall pools terms across
targets. Macro recall averages the per-target fractions. Methods without candidate
artifacts report scored recall only. In older reports the fields named
`candidate_recall_micro` and `candidate_recall_macro` measured scored recall.

Per-target average precision sums precision at each distinct score threshold, weighted by
the increase in recall at that threshold. Tied terms enter together. Unscored positives
remain in the recall denominator. Top-k metrics use the displayed order, with GO IDs
breaking score ties. These diagnostics measure agreement with observed annotations.
See the [CAFA2 assessment](https://arxiv.org/abs/1601.00891) and the
[average precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).

## Retrospective yeast check

The tables below compare two calculations of average precision on saved scores.
The earlier implementation (commit `2a4488b`) serves as a reference for the metric
change. The comparison does not measure an improvement in model predictions.

Re-scoring saved *S. cerevisiae* BP predictions with the checksum-matched ontology
changed average precision for the same prediction files. The official CAFA F-max
column comes from the original archived evaluation.

| Split | Arm | Candidate recall, micro | Scored recall, micro | Mean AP before | Mean AP after | Archived F-max | Method seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development (6) | Adaptive | 0.754 | 0.754 | 0.404 | 0.415 | 0.377 | 35.25 |
| Development (6) | Coverage | 0.754 | 0.754 | 0.386 | 0.396 | 0.490 | 35.26 |
| Development (6) | kNN | — | 0.561 | 0.359 | 0.372 | 0.429 | 0.06 |
| Holdout (8) | Adaptive | 0.440 | 0.440 | 0.070 | 0.074 | 0.165 | 55.79 |
| Holdout (8) | Coverage | 0.440 | 0.440 | 0.062 | 0.062 | 0.160 | 56.57 |
| Holdout (8) | kNN | — | 0.400 | 0.081 | 0.076 | 0.099 | 0.09 |

The target IDs in the two splits were disjoint. In the archived holdout, both TabICL
arms scored all retrieved positives, and their candidate lists covered 44% of observed
positive terms. The remaining losses occurred before scoring. The relative F-max of the
two selectors changed across splits. These retrospective BP subsets are too small to
justify a selector change or a claim about performance on new cohorts. This check used the original prediction and
candidate files, ground truth, known annotations, run manifests and the matching GO file.

## Reproducing the synthetic check

All four arms scored 10 of 12 targets. The two targets with missing embeddings
remain in the evaluation. The aspect counts overlap because a protein can have
new annotations in multiple aspects. All three TabICL arms retrieved and scored
the same share of observed positive terms in this fixture.

| Arm | Mean AP MF (8), before → after | Mean AP BP (6), before → after | Mean AP CC (9), before → after | Method seconds |
| --- | ---: | ---: | ---: | ---: |
| Adaptive | 0.654 → 0.689 | 0.564 → 0.552 | 0.444 → 0.441 | 86.25 |
| Coverage | 0.640 → 0.682 | 0.614 → 0.607 | 0.592 → 0.587 | 90.15 |
| Fixed | 0.872 → 0.887 | 0.612 → 0.611 | 0.588 → 0.593 | 84.72 |
| Candidate-matched kNN | 0.629 → 0.688 | 0.583 → 0.583 | 0.692 → 0.717 | 0.20 |

Micro candidate recall for the TabICL arms was 0.970 (MF), 0.750 (BP), and 0.818
(CC). Their scored recall matched candidate recall in each aspect. Missing
embeddings account for all six candidate misses in BP and all six in CC. MF
had one candidate miss among 33 observed terms. Scored recall for kNN was
0.909, 0.625, and 0.818, respectively. Before and after columns use identical saved
scores. The runtime column sums the runner's per-target timings and excludes
CAFA evaluation. Peak memory was not recorded.

On the synthetic partial-knowledge subset, the adaptive, coverage, and fixed arms
had BP F-max of 0.667, 0.571, and 0.679. Their BP unit-weight S-min values were
1.800, 2.400, and 1.612. The full report also includes the other knowledge groups
and aspects with observations. This fixture measures evaluation behavior and
runtime on a small workload. It provides no evidence of biological accuracy.

Use the pinned TabICLv2 checkpoint in `models/` and the research and model dependencies
from the lockfile. From the repository root, run the following in PowerShell.

```powershell
uv sync --frozen --extra model
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"
uv run --no-sync python -c "from pathlib import Path; from protloom.config import MethodConfig; from tests.snapshot_fixture import build_fixture_snapshot; build_fixture_snapshot(Path('data/refinement'), 'synthetic-temporal', MethodConfig(), cutoff='2018-01-01', kind='research')"
uv run --no-sync python -m research.datasets.prepare --gaf data/refinement/fixture-sources/annotations.gaf.gz --snapshot data/refinement/snapshots/synthetic-temporal --cutoff 2018-01-01 --end 2024-12-31 --out data/refinement/benchmark
uv run --no-sync python -m research.runner --config research/configs/pilot-synthetic.toml --evaluate
```

The configuration compares the existing adaptive, coverage, and fixed TabICL arms
with kNN on the same fused candidates. It uses the first 12 fixture targets, one
TabICL estimator, fixed seeds and a 512-row context budget across the TabICL arms.
The fixture setup commands are for a fresh snapshot. The runner records the input
paths, artifact identities, predictions, timings and metrics under `results/refinement/synthetic/`.
