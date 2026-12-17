# ProtLoom

ProtLoom ranks [Gene Ontology (GO)](https://geneontology.org/) terms that may be
missing from a protein's annotations. It reports molecular function (MF), biological
process (BP) and cellular component (CC) separately. Each result distinguishes
recorded annotations, user assumptions and predictions.

The research question is how the choice of examples affects the ranking. For each
protein and GO aspect, ProtLoom selects reference examples and supplies them to
a pretrained tabular model, **TabICLv2**. The examples change with the query.
The model weights stay fixed.

## How it works

![A protein query and a reference snapshot feed the same engine. It retrieves GO terms, selects examples, builds feature tables and scores candidates with TabICLv2.](docs/protloom-architecture.svg)

**Input.** Enter a UniProt accession or a protein or gene name. Add the organism to
resolve ambiguous names. Deployments with sequence input enabled also accept one
amino acid sequence as plain text or FASTA. An exact sequence match can reuse a
stored ProtT5 vector. New sequences require a compatible runtime encoder.

**Reference data.** Each request uses one versioned snapshot. DuckDB stores reviewed
UniProtKB/Swiss-Prot records and GO annotations. FAISS indexes ProtT5 vectors for
cosine similarity search. The GO graph connects terms to their ancestors. When live
lookup is enabled, UniProt and QuickGO can supply current records for public
identifiers. ProtLoom never sends user sequences to these providers.

### From a protein to a ranked list

1. **Find candidate terms.** Combine rankings from similar proteins, term prototypes
   (mean protein vectors) and annotation patterns using reciprocal rank fusion.
   Include more specific terms from the GO graph and filter out terms already
   implied by known annotations.
2. **Select examples.** Choose protein–term pairs from sequence neighbors, proteins
   with shared annotations and examples for individual candidates. By default,
   positive examples require experimental evidence. Selected unlabeled pairs serve
   as provisional negatives. Explicit GO `NOT` annotations are excluded.
3. **Build matching tables.** Compute the same sequence, neighborhood and GO
   features for examples and candidates. Hide each example's target annotation
   and exclude the query, context proteins and exact sequence matches from
   shared target statistics.
4. **Score and report.** TabICLv2 scores candidates using the labeled examples.
   A scored ancestor inherits a higher descendant score where applicable.
   Results include supporting evidence and the snapshot ID. Scores express
   relative priority and are uncalibrated.

The [method guide](docs/method.md) describes selection rules, leakage controls and
[two optional evidence sources](docs/method.md#optional-evidence). Structural
matches and generative evidence are disabled by default. No approved generative
catalog ships with the project.

## Use ProtLoom

The service exposes four tools over Model Context Protocol (MCP) Streamable HTTP. Compatible
clients can also display the embedded React analysis view.

| Tool | Purpose |
| --- | --- |
| `search_proteins` | Find reviewed protein records by name and optional organism. |
| `analyze_protein` | Inspect the resolved protein and its recorded annotations. |
| `predict_functions` | Rank additional GO terms and inspect supporting evidence. |
| `compare_predictions` | Compare rankings after adding GO assumptions. |

The [hosted endpoint on Modal](https://rauf-yanmaz--protloom-mcp.us-east.modal.run/mcp)
is configured for reviewed UniProt accessions and protein names. Public predictions reuse
stored embeddings and share a quota of 12 model runs per UTC day. A comparison uses one
baseline run and a second run when accepted assumptions change the input. See the
[client setup and public access settings](docs/runbook.md#public-access).

### Run locally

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

The demo supports search and annotation lookup. For local prediction,
install the `model` extra, prepare a real reference snapshot, obtain the pinned TabICLv2
checkpoint, and enable `PROTLOOM_PREDICTION_ENABLED`. Follow the
[local prediction setup](docs/runbook.md#local-prediction-setup).

## Evaluation

We tested ProtLoom with its eight production estimators on **250 proteins**
from human, mouse, rat and budding yeast. We froze the reference on 4 November
2026 and evaluated experimental annotations added by 2 December. Each target
already had annotations in the GO aspect being evaluated.

| GO aspect | Targets | ProtLoom Fmax | ProtT5 10-NN Fmax | Frequency Fmax |
| --- | ---: | ---: | ---: | ---: |
| Molecular function | 109 | 0.550 | 0.562 | 0.722 |
| Biological process | 85 | 0.126 | 0.126 | 0.069 |
| Cellular component | 80 | 0.313 | 0.286 | 0.202 |

ProtLoom returned predictions for all 274 protein–aspect pairs. Its mean average
precision was higher than 10-NN in all three aspects. The paired 95% intervals
for both metrics included zero in every aspect, so the results do not establish
an advantage over 10-NN. The molecular function ranking was sensitive to one
publication that contributed annotations for 65 of 109 targets.

On CPU, median prediction time per protein and aspect was 19.7–36.0 seconds
for ProtLoom and 24–56 milliseconds for 10-NN with precomputed embeddings.
For biological process, ProtLoom missed every new term for 21 of 85 proteins.
An exploratory average of both methods' scores raised MAP in all three aspects
but lowered cellular component Fmax relative to ProtLoom.
The [study report](benchmarks/temporal) explains these findings and the limits
of the four-week observation window.
The [earlier CAFA5 comparison](benchmarks/cafa5) used a single estimator.

## Repository map

| Path | Contents |
| --- | --- |
| [`src/protloom/`](src/protloom) | [Service](src/protloom/service.py), [result formatting](src/protloom/results.py), prediction engine and reference preparation |
| [`ui/`](ui) | Embedded React and TypeScript view |
| [`research/`](research) | Temporal datasets, baselines and [evaluation](docs/evaluation.md) |
| [`deployment/`](deployment) | Modal serving and owner-run maintenance jobs |
| [`tests/`](tests) | Synthetic fixtures and verification suites |

See the [operations runbook](docs/runbook.md) for deployment and reference maintenance and the
[provenance notes](docs/provenance.md) for artifact licenses and project licensing status.
