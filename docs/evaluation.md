# Evaluation guide

## Scientific evidence

The [temporal study](../benchmarks/temporal) is the source of the main results.
It evaluates the deployed method on 250 proteins with partial prior knowledge.
The reference snapshot and later annotations come from separate releases.
The two baselines use the same targets and frozen reference.

| Question | Evidence |
| --- | --- |
| How well does ProtLoom rank new annotations? | [Fmax, MAP, coverage and runtime](../benchmarks/temporal/scores.csv) |
| How uncertain is the difference from 10-NN? | [Paired bootstrap intervals](../benchmarks/temporal/paired.csv) |
| Do the pooled results reflect the same pattern in each organism? | [MAP by organism](../benchmarks/temporal/species.csv) |
| How much does one source affect the comparison? | [Fmax after excluding linked targets](../benchmarks/temporal/sensitivity.csv) |

The [CAFA5 ablation](../benchmarks/cafa5) asks a narrower question about example
selection. It holds candidate terms, features and context budget constant and
uses a single estimator on a retrospective yeast subset. Its intervals include
zero for both Fmax and MAP against random stratified selection. The two studies
use different cohorts and cannot establish the effect of estimator count.

An [archived exploratory analysis](https://github.com/yanmazrauf/protloom/tree/1d02ad680fc8ae4e2bfa94fe7d1c0f4b82a08388/benchmarks/temporal)
tested score averaging after inspection of the temporal results. That comparison
requires independent validation and is excluded from the production estimates.

## Reproduction

Follow the study-specific instructions for the [temporal evaluation](../benchmarks/temporal#reproduction)
or the [CAFA5 ablation](../benchmarks/cafa5#reproduction). Both use the
[shared metrics](../benchmarks/metrics.py). Each study records its inputs and
software versions in `manifest.json`. Raw reference files and predictions stay
outside Git.

To recompute the main tables and figure from a completed temporal run, use the
same source archives, snapshot and prediction files. The report checks the
method, reference and target files before scoring.

```sh
uv sync --frozen
uv run python -m benchmarks.temporal.report
```

## Software verification

Run these checks from the repository root with Python 3.12 and uv.

```sh
uv sync --frozen
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

The [metric tests](../tests/test_benchmark_metrics.py) cover missed positives,
ties, threshold selection and resampling. The [temporal tests](../tests/test_temporal.py)
check split dates, production settings and agreement between the README and
the published scores. Synthetic fixtures test software behavior only.

For the [real model tests](../tests/test_model.py), install the
[pinned checkpoint](runbook.md#local-prediction-setup) and run
`uv run --extra model pytest -m model`. Tests that require unavailable weights
are skipped. The [CI workflow](../.github/workflows/ci.yml) also verifies
the interface and browser integration.
