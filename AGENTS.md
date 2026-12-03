# Agent notes

Read `PROTLOOM_MULTI_EVIDENCE_UPDATE.md` (v1.2) for the current implementation scope. `PROJECT_SPECIFICATION.md` provides the base architecture and `PROTLOOM_METHOD_UPDATE.md` describes the method retained by v1.2.
Guardrails that must survive every change:

- One scientific engine (`src/protloom/engine`) shared by the product and `research/`;
  `research` imports `protloom`, never the reverse.
- No fake or fallback predictor in production. The test-only scorer lives in
  `tests/conftest.py`. If TabICL is unavailable, return `model_unavailable`.
- Leakage rules: a row's label never enters `X`; statistics about a row's target exclude
  the row's protein and the request's excluded rows; target-entailing annotations are
  hidden before visible knowledge is computed. Keep `tests/test_engine.py` leakage tests
  passing.
- Unannotated means unlabeled. NOT annotations are abstained from as labels.
- Research mode: explicit snapshot paths, no live providers, no product snapshots.
- Cost and privacy: prediction, public serving and costly cloud actions default off;
  never log raw sequences, tokens or assumptions; never send user sequences to providers.
- Optional evidence (addendum v1.2) is isolated: structure and generative channels are off
  by default, never block a prediction, and report their status per request. Keep the
  default path identical to `tests/fixtures/golden_default_path.json`.
- Generative enrichment fails closed: server flag and request toggle both required, the
  eligibility policy is enforced, there is no generator endpoint, and outputs are labeled
  experimental.
- Do not commit data, models, results, built UI bundles or secrets.

Checks: `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest`
and `npm --prefix ui run typecheck && npm --prefix ui run test && npm --prefix ui run build`.
