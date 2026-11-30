# Agent notes

`PROJECT_SPECIFICATION.md` is the authoritative brief; read it before changing behavior.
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
- Do not commit data, models, results, built UI bundles or secrets.

Checks: `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest`
and `npm --prefix ui run typecheck && npm --prefix ui run test && npm --prefix ui run build`.
