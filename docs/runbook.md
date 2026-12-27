# Operations runbook

All cloud actions are manual. Nothing deploys on push, and no schedule is registered.
Commands are shown for PowerShell from the repository root.
The serving app is defined in `deployment/modal_app.py`. Run maintenance and
research jobs through `deployment/modal_operations.py`.

## 0. Before any cloud action

1. Open the Modal dashboard → Settings → Usage & Billing. Read the **usable** credit (not
   the nominal credit) and the workspace usage and spend limits. If a zero net-spend limit
   is supported, set it yourself. Set a usage cap well below the usable credit. No
   provider budget API is used here, so this check is manual.
2. Confirm that the actions you are about to run fit inside that headroom. Allow for cold
   starts, idle scale-down windows, storage, egress and retries. A local flag or estimate
   is not a billing cap.
3. Never add a payment method or raise limits on the owner's behalf.

Resource ceilings in `deployment/modal_app.py` (candidates; profile before public use):

| Function | Resources | Scale | Timeout |
|---|---|---|---|
| `mcp` (endpoint) | 1 vCPU, 2 GiB | 0–1 containers, 300 s idle | 120 s prediction budget by default, up to 140 s |
| `Worker` (inference) | 4 vCPU, 16 GiB, CPU only for public access | 0–1, 120 s idle | 300 s |
| `operate` (maintenance) | 4 vCPU, 32 GiB, volume writer | 0–1 | 6 h |

## Scripted path (Windows)

`-Only` selects stages by name (`test, setup, models, data, train-mlp, smoke, publish, research,
pilot, structures, evidence-pilot, deploy`). The `test` stage runs locally. Modal stages
require `-ConfirmBudget`.

`deployment/cloud.ps1` runs `test`, `setup` and `data` by default.
A failed check stops the run. Both `test` and `deploy` build a fresh UI bundle.
The browser tests require Chrome. Review
`data/cloud/build-snapshot.json`, then select `-Only "train-mlp,smoke,publish" -PublishSnapshot <id>`
to train, check and publish the candidate. Omit `train-mlp` for a completed bundle. For an already verified
candidate, use `-Only publish -PublishSnapshot <id>`. Run research, pilot and deploy as
explicitly selected stages. The script records the steps in `data/cloud/run-*.log`.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File deployment\cloud.ps1 -ConfirmBudget
```

## 1. One-time setup

```powershell
uv run modal profile current             # confirm the workspace (prints no secrets)
powershell -NoProfile -ExecutionPolicy Bypass -File deployment\cloud.ps1 -ConfirmBudget -Only setup
```

Setup stores the generated token locally in `data/cloud/access-token.txt`. Keep it in
your password manager. Private MCP clients send it as an `Authorization: Bearer` header.

## 2. Data and models (costly; requires `--confirm-budget`)

```powershell
uv run modal run deployment/modal_operations.py --action readiness
uv run modal run deployment/modal_operations.py --action build-snapshot --subset yeast --confirm-budget
uv run modal run deployment/modal_operations.py --action train-mlp --snapshot-id <id-from-build> --confirm-budget
uv run modal run deployment/modal_operations.py --action smoke --snapshot-id <id-from-build> --confirm-budget
uv run modal run deployment/modal_operations.py --action publish --snapshot-id <id-from-build>
```

`build-snapshot` downloads official files, reuses compatible embeddings, validates the
result and commits the volume. Use `--subset swissprot` for the Swiss-Prot FASTA and
embeddings with the upstream UniProt GOA file plus the GO Consortium's UniProt-centric
files for the 11 model organisms listed in the source recipe. The upstream GOA file can
be large. Select the Consortium's archive with `--go-release YYYY-MM-DD`. The manifest
records input hashes, source URLs, releases, and the build revision. Preserve those
inputs alongside the manifest to replay the build. Inspect the per-source annotation
counts before switching the pointer. Publishing moves `active_version.json` and commits
the volume. Redeploy the serving app to pick up the published snapshot immediately.
When replacing an active snapshot that has taxonomy constraints, stage the matching
taxonomy source bundle beside the new GO ontology before building. The publish step
requires the replacement to retain taxonomy constraints.

The training job uses one L4 with a 30-minute limit. It checks the snapshot,
fits and verifies 18 classifiers, then commits the completed bundle under
`/data/models/fusion/<snapshot-id>/<snapshot-manifest-sha256>/`. A second
run cannot replace a completed bundle. Keep the matching manifest in
[`deployment/model-manifest.json`](../deployment/model-manifest.json) with LF
line endings. Publishing verifies each classifier before changing the pointer.
The optional `models` stage downloads the encoder and research checkpoint.

After deployment, check `/readyz` for `model_ready` and compare `model_bundle`
with the SHA-256 of the classifier manifest. Exercise a prediction to check
the actual weights. A rollback also needs a matching model bundle.

### Optional evidence research

```powershell
uv run modal run deployment/modal_operations.py --action build-structures --snapshot-id afdb-yeast-v1 --confirm-budget
uv run modal run deployment/modal_operations.py --action pilot --config pilot-yeast-evidence-modal.toml --confirm-budget
uv run modal run deployment/modal_operations.py --action evaluate --config pilot-yeast-evidence-modal.toml --confirm-budget
```

Or `deployment\cloud.ps1 -ConfirmBudget -Only structures,evidence-pilot`. `build-structures` runs on CPU
(8 vCPU, at most 4 h), fetches AlphaFold DB models for the active snapshot (cached on the
volume). The job selects at most 256 public accessions in canonical order and writes
to `research/artifacts/structure/<version>`. Product use requires separate validation
and product approval. The example evidence pilot uses the retrospective research mode.

## 3. Deploy the private endpoint

Use the serving-only app for deployment so Modal builds and registers only the MCP
endpoint and inference worker. Maintenance and research jobs run through the manual
commands above.

```powershell
npm.cmd --prefix ui ci; npm.cmd --prefix ui run build
uv run modal deploy deployment/modal_app.py
```

Smoke test with the URL that Modal prints:

```powershell
curl.exe https://<workspace>--protloom-mcp.modal.run/healthz
curl.exe https://<workspace>--protloom-mcp.modal.run/readyz
```

After confirming the budget, set `PROTLOOM_PREDICTION_ENABLED=1` in the runtime secret
and redeploy. Verify access control, the embedded view and one real prediction with
the same bearer token used by the MCP host.

```powershell
uv run python -m tests.smoke_mcp --endpoint https://<modal-host>/mcp --accession <reference-accession> --snapshot <active-snapshot>
```

The check uses the git-ignored `data/cloud/access-token.txt` by default. Keep
`PROTLOOM_PUBLIC_SERVING=0` for the private deployment.

A Claude Code project can use the following Streamable HTTP configuration. Set
`PROTLOOM_MCP_TOKEN` in the client's process environment and keep the value out of
the configuration file and Git.

```json
{
  "mcpServers": {
    "protloom": {
      "type": "http",
      "url": "https://<modal-host>/mcp",
      "headers": { "Authorization": "Bearer ${PROTLOOM_MCP_TOKEN}" }
    }
  }
}
```

`claude mcp list` checks the client connection. Use `tests.smoke_mcp` to verify
a real prediction and the analysis resource.

Pass `--report results/checks/<run>/mcp.json` to record model and snapshot
versions, elapsed time and ranked terms. Use
`uv run pytest --junitxml=results/checks/<run>/python.xml` for a machine-readable
local test report. Keep these files outside Git. A research run writes its
own predictions, candidate provenance, progress journal and manifest in its
configured output directory. Resume with the same inputs and code, and run one
writer per experiment directory.

### Public access

Verify the workspace usage and default net spend limits in the Modal dashboard
before a public release. The workspace limit applies across apps. See the
[connector directory notes](claude-directory.md) for listing materials.

Deploy the same endpoint with the explicit public-release flag. The runtime secret
stays available for private mode.

```powershell
$env:PROTLOOM_MODAL_PUBLIC_RELEASE = "1"
uv run modal deploy deployment/modal_app.py
Remove-Item Env:PROTLOOM_MODAL_PUBLIC_RELEASE
uv run python -m tests.smoke_mcp --public --endpoint https://rauf-yanmaz--protloom-mcp.us-east.modal.run/mcp --accession A0A0C5B5G6 --snapshot swissprot-2026-04
```

Claude Code client setup:

```powershell
claude mcp add --transport http protloom https://rauf-yanmaz--protloom-mcp.us-east.modal.run/mcp
```

Public mode uses the reference snapshot and already stored embeddings. Live
providers, raw sequence input and generative enrichment are disabled. The
shared Modal Dict allows 12 inference invocations per UTC day across all callers.
A comparison uses one baseline invocation and a second when accepted assumptions
change the input. Dispatch consumes a slot even if the worker fails. Quota errors
block new inference.
To restore bearer-token access, deploy with the public-release flag unset.

## 4. Incidents

| Situation | Action |
|---|---|
| Bad snapshot published | `--action rollback` (re-activates the previous snapshot), then investigate. |
| Failed sync/build | Nothing to undo: staging is discarded and the pointer is untouched. Read the job log. |
| Credits exhausted / limit hit | Set `PROTLOOM_PREDICTION_ENABLED=0` in the secret and redeploy, or `uv run modal app stop protloom`. Tools then return `capacity_exhausted` without calling the worker. |
| UniProt/QuickGO down | Automatic: snapshot annotations are shown with a stale warning. "Unavailable" is never shown as "no annotations". |
| Model failure / OOM | Check worker memory, the snapshot digest and all classifier checksums. Missing or incompatible models return `not_ready`. |
| Embedding/data mismatch | `run_prediction` refuses to encode sequences unless the snapshot records a verified ProtT5 compatibility check. Rebuild or re-check (`providers.prott5 compat`). |
| Disable everything | `uv run modal app stop protloom`. No schedules exist to disable. |

## 5. Weekly release check (after approval only)

`uv run modal run deployment/modal_operations.py --action check-release` is a dry run: it
compares release identifiers and does not rebuild. To automate it, add
`schedule=modal.Period(days=7)` to a dedicated check function, and only after the budget
has been approved.

## 6. Privacy notes

Logs carry request IDs, snapshot IDs, timings and status categories, never sequences,
assumptions or tokens. User sequences are never sent to UniProt or QuickGO. They are
processed on Modal, and the AI host and Modal may retain inputs and outputs under their
own policies. Check Modal's current log and function-input retention before making any
privacy claim.

## Local demo

This example uses synthetic data and runs without model weights or live lookups.
Install Python 3.12, [uv](https://docs.astral.sh/uv/) and Node.js 22.13 or later
with npm. From the repository root, build the view and prepare the demo data.

```sh
uv sync --frozen
npm --prefix ui ci
npm --prefix ui run build
uv run python -m tests.snapshot_fixture --root data/demo-reference --publish
```

Start the MCP server in the same directory.

**PowerShell** (use `npm.cmd` above if PowerShell blocks `npm`)

```powershell
$env:PROTLOOM_REFERENCE_ROOT = "data/demo-reference"
$env:PROTLOOM_LIVE_PROVIDERS = "0"
uv run python -m protloom.mcp.server
```

**macOS or Linux**

```sh
PROTLOOM_REFERENCE_ROOT=data/demo-reference PROTLOOM_LIVE_PROVIDERS=0 uv run python -m protloom.mcp.server
```

Connect an MCP client to `http://127.0.0.1:8000/mcp`. Call `analyze_protein`
with the following arguments to inspect a synthetic record.

```json
{ "accession": "X0S000" }
```

For predictions, continue with the reference setup below.

## Local prediction setup

Stored embeddings require only the core dependencies. Run `uv sync --frozen`
from the repository root. The public worker runs on CPU and has no TabICL
or PyTorch dependency.

Use an existing real snapshot or prepare a small yeast reference. The download still
retrieves the reviewed Swiss-Prot embedding file and selects the yeast accessions from it.

```powershell
uv run python -m protloom.data.preparation download --dest data/sources --subset yeast
uv run python -m protloom.data.preparation files --root data/local-reference --sources data/sources --publish
```

Train once for this local snapshot, or use a previously verified matching
bundle. The training step uses PyTorch. Inference uses the core dependencies.

```powershell
uv run --extra model python -m protloom.training data/local-reference data/models
```

Set the reference root to the directory containing the snapshot's `active_version.json`.
Keep live lookups off to use the pinned reference throughout the session.

```powershell
$env:PROTLOOM_REFERENCE_ROOT = "data/local-reference"
$env:PROTLOOM_MODEL_DIR = "data/models"
$env:PROTLOOM_LIVE_PROVIDERS = "0"
$env:PROTLOOM_PREDICTION_ENABLED = "1"
uv run python -m protloom.mcp.server
```

Connect an MCP client to `http://127.0.0.1:8000/mcp` and use an accession with a stored
embedding in the active snapshot.


For novel sequences, install the optional model dependencies and configure
`PROTLOOM_MODEL_DIR` with a compatible ProtT5 encoder under `prott5/`.
The [encoder utilities](../src/protloom/providers/prott5.py) check compatibility
against the snapshot.

## Research checkpoint

The [TabICL comparison](../benchmarks/ablation) requires the pinned checkpoint.
The downloader verifies the SHA-256 digest.

```powershell
uv sync --extra model
uv run python -c "from pathlib import Path; from protloom.config import MethodConfig; from protloom.engine.predictor import download_checkpoint; model = MethodConfig().model; download_checkpoint(Path('models'), model.checkpoint, model.checkpoint_sha256)"
```
