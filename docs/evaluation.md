# Evaluation guide

## Study design

The [MLP study](../benchmarks/fusion) compares the transfer component,
a supervised classifier and an evidence-preserving reranker on six held-out
species. It uses the same four-species reference as the retrieval study.
The hosted service uses the same combination rule with [separately fitted
Swiss-Prot classifiers](../deployment/model-manifest.json). Export checks
test numerical agreement and routing checks test sequence exclusion.
Neither estimates accuracy on new data.

The [retrieval study](../benchmarks/transfer) tests the transfer component against
its predecessor and a newly fitted MLP. A separate reserve of previously
unused proteins evaluates transfer in biological process and cellular
component. The original test set provides a descriptive comparison.

The [earlier comparison](../benchmarks/comparison) measures the effect of
annotation transfer and compares ProtLoom with supervised and published
methods. All 819 test proteins and their exact sequence matches are absent
from the local reference. External methods have separate training histories.

The [TabICL comparison](../benchmarks/ablation) was the basis for selecting
label transfer for candidate retrieval. It separates protein-level selection and test
sets and evaluates each GO aspect at three levels of prior knowledge.
The two implementations run in separate processes on matched inputs.
Both studies use the same test queries. Their exclusion policies differ.

## Earlier studies

- The [family holdout](../benchmarks/validation) compared two earlier
  tabular scoring rules on 259 proteins from ten species. The analysis
  of component scores motivated the standalone transfer experiment.
- The [four-species temporal analysis](../benchmarks/temporal) informed the
  first scoring rule. Its outcome window overlaps the family holdout. The
  protein sets are disjoint.
- The [CAFA5 study](../benchmarks/cafa5) compared that rule with three
  published baselines and matched controls on 652 additional proteins.
  The [encoder comparison](../benchmarks/cafa5#sequence-encoder-check)
  used a smaller reference set.
- The [July to October holdout](https://github.com/yanmazrauf/protloom/tree/806a83f482bcc921f291a12336989a334bd1fafb/benchmarks/validation)
  served as development data for the current rule. It exposed gaps in
  biological process coverage and cellular component ranking.

Compare methods within each study using its stated reference and exclusions.
The studies share [metric definitions](../benchmarks/metrics.py). Downloads,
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
The [comparison tests](../tests/test_comparison.py) check the frozen cohort,
common score processing and agreement between target records and reported
means. Synthetic fixtures test software behavior only.

For the [real model tests](../tests/test_model.py), install the
[pinned checkpoint](runbook.md#research-checkpoint) and run
`uv run --extra model pytest -m model`. Tests that require unavailable weights
are skipped. The [CI workflow](../.github/workflows/ci.yml) also verifies
the interface and browser integration.
