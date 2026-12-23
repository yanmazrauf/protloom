# Evaluation guide

## Study design

The [four-organism temporal study](../benchmarks/temporal) informed the
choice of scoring rule. We then fixed the rule and tested it on
[652 held-out CAFA5 proteins](../benchmarks/cafa5) from human, mouse, rat
and yeast. Each organism contributes 64 targets per GO aspect. Earlier
targets and exact sequence matches were excluded.

The primary comparison holds the reference data fixed. It asks how much
the complete ranking gains over local ProtT5 neighbor transfer. We also
report the TabICLv2 component, term frequency and three published CAFA5
baselines. The [reproduction guide](../benchmarks/cafa5#reproduction) covers
input files, inference, official scoring and paired uncertainty estimates.
The [encoder comparison](../benchmarks/cafa5#sequence-encoder-check) tests
retrieval on a smaller reference set and has no role in model selection.

The split separates target proteins. The CAFA5 release is shared with the
[earlier yeast study](https://github.com/yanmazrauf/protloom/tree/8472d866d59cfcf416d489fee48d2fa768a10aee/benchmarks/cafa5).

The [temporal validation](../benchmarks/validation) uses 193 other proteins
from ten species, archived annotations and a common reference filtered by
sequence similarity and Pfam family. It includes a supervised ProtT5 MLP
and a published ProteInfer network. We resample related targets together.
See [reproduction](../benchmarks/validation#reproduction) for data versions
and the separate TensorFlow environment.

The studies use [shared metrics](../benchmarks/metrics.py). Raw downloads,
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
check target exclusion, method identity and the published scores. The
[validation tests](../tests/test_validation.py) cover family exclusions,
linked resampling groups and agreement with the protein-level results.
Synthetic fixtures test software behavior only.

For the [real model tests](../tests/test_model.py), install the
[pinned checkpoint](runbook.md#local-prediction-setup) and run
`uv run --extra model pytest -m model`. Tests that require unavailable weights
are skipped. The [CI workflow](../.github/workflows/ci.yml) also verifies
the interface and browser integration.
