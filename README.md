# ProtLoom

Knowledge-adaptive tabular in-context learning for protein function prediction under
incomplete biological knowledge.

ProtLoom ranks plausible **additional** Gene Ontology terms (MF, BP, CC) for a protein. For
each query and aspect it builds a bounded, function-conditioned context of labeled
reference protein–GO rows. How those rows are allocated and ranked depends on the
protein's visible knowledge. The context then conditions the frozen TabICLv2 classifier,
and no model weights are updated. It is offered as an MCP server with a small embedded
view. A research runner reuses the same engine.

Adaptive selection is a **hypothesis under test**. Pilot results are kept with their
run manifests. Scores rank candidate terms for follow-up research.

- Current implementation brief: [Multi-evidence update v1.2](PROTLOOM_MULTI_EVIDENCE_UPDATE.md)
- Base specification: [`PROJECT_SPECIFICATION.md`](PROJECT_SPECIFICATION.md)
- Method details and deviations: [`docs/method.md`](docs/method.md)
- Operations runbook (Modal, sync, rollback, budget): [`docs/runbook.md`](docs/runbook.md)
- Data/model provenance and third-party notices: [`docs/provenance.md`](docs/provenance.md)

## Hosted MCP

Connect an MCP client over Streamable HTTP to
[ProtLoom on Modal](https://rauf-yanmaz--protloom-mcp.us-east.modal.run/mcp).
The public endpoint accepts reviewed UniProt accessions and protein names.
Search and annotation lookup use the reference snapshot. Predictions reuse stored
embeddings and share a global quota of 12 model runs per UTC day. A comparison
uses two model runs. See the [operations runbook](docs/runbook.md#public-access)
for the client configuration and quotas.

See the [Claude Desktop listing materials](docs/claude-directory.md) for the
directory submission.

## Layout

```text
src/protloom/   request orchestration, contracts, inference backend and scientific engine
ui/             React and TypeScript MCP view
research/       experiment runner, baselines, temporal datasets and CAFA evaluation
deployment/     separate Modal entry points for serving and owner-run operations
tests/          synthetic snapshot, test scorer, suites and an opt-in live MCP check
```

| Step | Code |
| --- | --- |
| Resolve a protein and read its stored annotations | [Product service](src/protloom/service.py), [DuckDB queries](src/protloom/data/reference.py) |
| Pin the reference and obtain the query embedding | [Snapshots](src/protloom/data/snapshots.py), [inference backend](src/protloom/inference.py) |
| Retrieve similar proteins and propose GO terms | [FAISS index](src/protloom/data/vectors.py), [candidate generation](src/protloom/engine/candidates.py) |
| Build reference protein–term rows and choose a bounded context | [Row pools](src/protloom/engine/context_pool.py), [adaptive and fixed selectors](src/protloom/engine/context.py) |
| Build numeric features and score the candidates | [Engine pipeline](src/protloom/engine/pipeline.py), [features](src/protloom/engine/features.py), [frozen TabICL adapter](src/protloom/engine/predictor.py) |
| Rank terms and attach supporting evidence | [Ranking](src/protloom/engine/ranking.py), [MCP tools](src/protloom/mcp/tools.py) |

## Prerequisites

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and Node 22 LTS with npm. Git is
needed for the evaluator dependency. On Windows, use `npm.cmd` if PowerShell blocks
`npm.ps1`. The Modal CLI is only needed for deployment.

## Local quickstart

```powershell
uv sync                                   # core + dev tools (no PyTorch)
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest                             # offline; real-model tests skip with a reason

npm.cmd --prefix ui ci
npm.cmd --prefix ui run typecheck
npm.cmd --prefix ui run test
npm.cmd --prefix ui run build             # writes src/protloom/mcp/static/analysis.html
npm.cmd --prefix ui run test:e2e          # Playwright smoke; needs an installed Chrome
```

On macOS or Linux, use `npm` instead of `npm.cmd`.

Build the deterministic **synthetic** fixture snapshot and start the MCP server locally.
The fixture is visibly marked as demo data and is refused in production.

```powershell
uv run python -m tests.snapshot_fixture --root data/reference --publish
$env:PROTLOOM_REFERENCE_ROOT = "data/reference"; $env:PROTLOOM_LIVE_PROVIDERS = "0"
uv run python -m protloom.mcp.server      # http://127.0.0.1:8000/mcp (Streamable HTTP)
```

Prediction stays disabled until the real model is present and the gate is switched on:

```powershell
uv sync --extra model
uv run python -c "from pathlib import Path; from protloom.engine.predictor import download_checkpoint as d; from protloom.config import MethodConfig as M; m=M().model; print(d(Path('models'), m.checkpoint, m.checkpoint_sha256))"
$env:PROTLOOM_MODEL_DIR = "models"; $env:PROTLOOM_PREDICTION_ENABLED = "1"
uv run --extra model python -m protloom.mcp.server
```

You can inspect the server with any MCP client, for example MCP Inspector, at
`http://127.0.0.1:8000/mcp`. It exposes four tools: `search_proteins`, `analyze_protein`,
`predict_functions` and `compare_predictions`. The view is served at
`ui://protloom/analysis.html`.

### Local smoke test with real data

If `data/local-reference/active_version.json` points to a prepared reference, use the
local checkpoint and keep provider lookups off during the check:

```powershell
$env:PROTLOOM_REFERENCE_ROOT = "data/local-reference"
$env:PROTLOOM_MODEL_DIR = "models"
$env:PROTLOOM_LIVE_PROVIDERS = "0"
$env:PROTLOOM_PREDICTION_ENABLED = "1"
uv run --extra model python -m protloom.mcp.server
```

Connect an MCP client to `http://127.0.0.1:8000/mcp`. Query an accession from the
active reference so the smoke test uses a pinned published embedding.

## Reference data

These commands need network access to UniProt, the Gene Ontology site and EBI.

```powershell
# Small real subset (yeast reviewed proteins + GOA yeast GAF + UniProt ProtT5 embeddings + GO)
uv run python -m protloom.data.preparation download --dest data/sources --subset yeast
uv run python -m protloom.data.preparation files --root data/reference --sources data/sources --publish

# Weekly release check (no rebuild) and update planning
uv run python -m protloom.data.sync check --root data/reference
uv run python -m protloom.data.sync plan --root data/reference --sources data/sources
```

For yeast, the reference build still downloads the reviewed Swiss-Prot per-protein
embedding file and reads the yeast accessions from it.

The full corpus (`--subset full`) streams `goa_uniprot_all.gaf.gz` and the Swiss-Prot
embeddings file. Plan for tens of GB and run it only as a budget-approved Modal job (see
the runbook). The runtime ProtT5 encoder is used only after its agreement with the
published vectors has been checked:

```powershell
uv run python -m protloom.providers.prott5 download --dest models/prott5
uv run python -m protloom.providers.prott5 compat --model-dir models/prott5 --sources data/sources
```

## Research

```powershell
uv sync --extra model --group research
uv run python -m research.datasets.prepare --gaf LATER.gaf.gz --snapshot data/research/snapshots/research-2023 --cutoff 2023-01-01 --end 2024-06-30 --out data/benchmarks/pilot1
uv run python -m research.runner --config research/configs/pilot.toml --evaluate
```

Research mode loads an explicit snapshot directory, opens no live biological provider and
records a failure for any target it cannot score. Primary metrics come from the pinned
official CAFA-evaluator-PK, run as a separate process. The full CAFA benchmark has not been executed. For validation-only selective release,
set `evaluation.validation_run` to an independent completed run directory. The evaluator
rejects overlapping cohorts and reports held-out coverage, observed precision and recall loss.

Evidence arms (addendum v1.2) use method names such as `adaptive+structure-adaptive`;
see `research/configs/pilot-yeast-evidence-modal.toml` and the "Multi-evidence boundary"
section of [`docs/method.md`](docs/method.md). The structure artifact is built in the
cloud with `--action build-structures` (AlphaFold DB + Foldseek, metered).

## Deployment

`deployment/modal_app.py` deploys the scale-to-zero MCP endpoint and inference worker.
`deployment/modal_operations.py` runs reference preparation, maintenance and research
as owner-initiated jobs. Metered operations require `--confirm-budget`. See
[`docs/runbook.md`](docs/runbook.md) for release flags and verification commands.

## Limitations

- These are research rankings. They are not validated assays or clinical guidance, and
  they are not calibrated probabilities.
- The reference data cover reviewed Swiss-Prot proteins only, with experimental-evidence
  positive labels by default. Unannotated pairs are unlabeled, not negative.
- GO terms with no supported reference positives cannot be predicted. They are counted as
  misses in evaluation.
- The service caps concurrent inference. Hosted public use also has a shared daily quota
  and a separate workspace billing limit.
- Structural evidence applies only to queries whose sequence is identical to a reference
  protein with an AlphaFold DB model. Generative enrichment is experimental, off by
  default, and has no vetted catalog yet.
- License questions about model weights are still open; see `docs/provenance.md`. No
  release license has been chosen.
