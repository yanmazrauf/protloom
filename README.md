# ProtLoom

ProtLoom ranks additional [Gene Ontology (GO) terms](https://geneontology.org/) for a single
protein. It uses the protein sequence, available annotations, and a versioned reference
collection to propose terms in Molecular Function, Biological Process, and Cellular Component.
The results list known annotations separately from predictions and show the evidence behind
each prediction.

ProtLoom asks whether a frozen tabular model can rank missing annotations more effectively
when its examples are chosen for the protein and the terms under consideration. For each GO
aspect, it selects a small set of reference protein–term pairs based on the annotations already
available and the similarity of nearby proteins. TabICLv2 scores the candidates using those
examples without updating its pretrained weights.

## System architecture

![An MCP client turns a natural-language request into a structured protein query. The ProtLoom engine retrieves GO candidates, selects context adaptively, and scores feature tables with frozen TabICLv2. DuckDB, FAISS, and the GO graph are built from separate reference sources.](docs/protloom-architecture.svg)

## How it works

1. **Resolve the query.** Use a UniProt accession, a protein or gene name (with organism
   when needed), or, on deployments that accept sequence input, one amino-acid sequence in
   plain text or single-record FASTA. ProtLoom reuses a stored ProtT5 embedding for an exact
   sequence match when available. Encoding a new sequence requires an enabled runtime ProtT5
   encoder verified against the reference embeddings. Users can supply GO terms as assumptions
   and compare the rankings before and after adding them.
2. **Retrieve candidate GO terms.** FAISS finds neighbors by cosine similarity between ProtT5
   embeddings. Other candidates come from GO-term prototypes (average embeddings of reference
   proteins with the term), annotation co-occurrence, and more specific terms in the GO graph.
   Reciprocal rank fusion combines the source rankings. The candidate list excludes terms
   already implied by the query's annotations and applies taxon constraints where available.
3. **Select examples for the query.** The engine builds context pools from sequence neighbors,
   proteins with shared annotations, and examples for each candidate term. It divides a fixed
   row budget among the pools using annotation coverage and nearest-neighbor similarity. Reference
   positives require experimental evidence by default. Unannotated pairs remain unlabeled.
   Eligible unlabeled pairs can serve as provisional negatives during inference. Explicit GO
   `NOT` annotations are excluded from the learning context.
4. **Build features and rank predictions.** Context and query rows use the same features,
   including sequence composition, PCA coordinates of ProtT5 embeddings, neighbor support, and
   GO statistics. The engine hides annotations that imply a reference row's target and holds
   out the query, selected context proteins, and their exact sequence matches from shared target
   statistics. TabICLv2 takes the context labels separately from the features. The engine then
   propagates scores to scored GO ancestors and returns ranked terms with evidence and snapshot
   identifiers. The scores are intended for research prioritization and are uncalibrated.

### Reference data

A reference snapshot combines reviewed UniProtKB/Swiss-Prot proteins and published ProtT5
embeddings, GO annotation files, and the GO ontology. DuckDB stores protein records and
annotations. FAISS indexes the vectors for similarity search. Each request pins one snapshot,
whose manifest records the source releases, checksums, and build settings. Deployments with
live lookup enabled can use UniProt and QuickGO for public identifiers and current annotations.
User sequences are never sent to those providers.

Optional evidence channels are off by default. Structural evidence uses precomputed Foldseek
matches from AlphaFold DB models with exact sequence identity to the corresponding reference
protein. The experimental generative evidence channel requires an eligible, vetted catalog and
ships without one. The engine records channel availability and continues when optional evidence
is unavailable. See the [method notes](docs/method.md#multi-evidence-boundary-addendum-v12) and
[data and model provenance](docs/provenance.md).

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
stored embeddings and share a quota of 12 model runs per UTC day. A full comparison can use
two model runs. See the
[client setup and public access settings](docs/runbook.md#public-access).

### Run locally

Install Python 3.12, [uv](https://docs.astral.sh/uv/), and Node.js with npm. Run these commands
from the repository root in PowerShell. On macOS or Linux, use `npm` and export the same
environment variables.

```powershell
uv sync
npm.cmd --prefix ui ci
npm.cmd --prefix ui run build

uv run python -m tests.snapshot_fixture --root data/demo-reference --publish
$env:PROTLOOM_REFERENCE_ROOT = "data/demo-reference"
$env:PROTLOOM_LIVE_PROVIDERS = "0"
uv run python -m protloom.mcp.server
```

Connect an MCP client to `http://127.0.0.1:8000/mcp`. Try `analyze_protein` with the synthetic
accession `X0S000`. Search and annotation lookup work with prediction disabled. For local prediction,
install the `model` extra, prepare a real reference snapshot, obtain the pinned TabICLv2
checkpoint, and enable `PROTLOOM_PREDICTION_ENABLED`. Follow the
[local prediction setup](docs/runbook.md#local-prediction-setup).

## Research

The MCP service and the research runner use the same [prediction engine](src/protloom/engine).
Research runs take an explicit research snapshot and run offline with respect to biological
providers. Temporal experiments use time-filtered reference annotations and later annotations
as evaluation targets. The runner compares context-selection policies and baselines, records
candidate provenance and run settings, and can invoke the pinned CAFA evaluator.

See the [research configurations](research/configs) and [method notes](docs/method.md).

## Repository map

| Path | Contents |
| --- | --- |
| [`src/protloom/`](src/protloom) | Science engine, reference preparation, and MCP service |
| [`ui/`](ui) | Embedded React and TypeScript view |
| [`research/`](research) | Temporal datasets, baselines, and evaluation runner |
| [`deployment/`](deployment) | Modal serving and owner-run maintenance jobs |
| [`tests/`](tests) | Synthetic fixtures and verification suites |

See the [operations runbook](docs/runbook.md) for deployment and reference maintenance and the
[provenance notes](docs/provenance.md) for artifact licenses and project licensing status.
