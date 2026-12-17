# Evaluation guide

## Study design

The [CAFA5 study](../benchmarks/cafa5) evaluates the production method
on 165 previously unused proteins. It compares the full ranking with both
score components, term frequency and the organizers’ BLAST, ProtT5 and
non-experimental annotation predictions. The analysis uses paired uncertainty
estimates, official evaluation files and the same targets for all methods.

The [four-organism temporal study](../benchmarks/temporal) informed method
selection. It is development evidence. The [CAFA5 report](../benchmarks/cafa5#reproduction)
contains the instructions for reproducing the independent target evaluation.
Both protocols use [shared metrics](../benchmarks/metrics.py). Raw downloads,
snapshots and model weights stay outside Git.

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
check the split dates and production settings. The [CAFA5 tests](../tests/test_cafa5.py)
check target exclusion, method identity and the published scores. Synthetic fixtures test software behavior only.

For the [real model tests](../tests/test_model.py), install the
[pinned checkpoint](runbook.md#local-prediction-setup) and run
`uv run --extra model pytest -m model`. Tests that require unavailable weights
are skipped. The [CI workflow](../.github/workflows/ci.yml) also verifies
the interface and browser integration.
