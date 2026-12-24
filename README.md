# ProtLoom

ProtLoom ranks [Gene Ontology (GO)](https://geneontology.org/) terms that may
be missing from a protein’s annotations. It combines label transfer from
similar proteins with a tabular model that selects its examples for each
query. The model weights remain fixed.

A query returns separate rankings for **molecular function** (MF), **biological
process** (BP) and **cellular component** (CC). Each result distinguishes recorded
annotations, user assumptions and predictions. A user can inspect which
reference proteins support a term and how much each scoring component contributed.

[Method](docs/method.md) · [Evaluation guide](docs/evaluation.md) · [Temporal validation](benchmarks/validation) ·
[Local demo](docs/runbook.md#local-demo) · [Public access](docs/runbook.md#public-access)

## How ProtLoom works

![A protein query and reference databases feed three scoring components. TabICLv2 inference, sequence and annotation support produce one GO ranking.](docs/protloom-architecture.svg)

### Inputs and reference data

The service resolves a reviewed UniProt accession or a protein or gene name.
An organism can disambiguate a name. Local deployments can also accept a
sequence as plain text or FASTA. Exact matches reuse stored embeddings.
A new sequence requires a compatible ProtT5 encoder.

Each request uses one versioned reference snapshot. The snapshot fixes the
mapping between a protein, its sequence vector and its annotation rows.

| Source | Stored representation | Role in prediction |
| --- | --- | --- |
| UniProtKB/Swiss-Prot and GOA | DuckDB tables for proteins, aliases, annotations and evidence | Resolve identifiers and distinguish observed positives from explicit negative assertions. |
| ProtT5 protein embeddings | FAISS index of normalized vectors | Retrieve neighbors by exact cosine similarity. |
| GO ontology | Terms, relations and sparse protein–term matrices | Propagate labels along `is_a` and `part_of` relations and exclude terms implied by known annotations. |
| Reference statistics | Term centroids, support counts and a PCA projection | Describe each candidate and its relationship to the query. |

### From reference examples to a score

**Candidate retrieval.** ProtLoom excludes the query and identical sequences
from the reference search. It retrieves terms from 128 neighboring proteins,
term prototypes and relationships among annotations. Reciprocal rank fusion
selects up to 128 candidates per aspect for tabular inference.

**Context selection.** The engine selects up to 256 protein–term examples
from three pools. One supplies sequence neighbors, another supplies proteins
with shared annotations, and the third supplies examples for individual
terms. Sequence similarity and prior knowledge determine the allocation.
An unlabeled pair can serve as a provisional negative only when the protein
has experimental evidence in that aspect.

**In-context inference.** Each example and candidate has 53 protein descriptors
and 22 pair features. ProtLoom hides each example’s target annotation and
computes shared statistics after excluding the query and context proteins
and their identical sequences. Two [TabICLv2](https://proceedings.mlr.press/v306/qu26a.html)
estimators score the candidate table. A scored ancestor inherits a higher
descendant score where applicable.

**Label transfer.** Two sets of reference proteins vote separately.
The first uses ProtT5 similarity, giving the closest matches more weight.
The second uses shared GO annotations across all three aspects. A shared
specific term carries more weight than a common one. Each set contributes
up to 128 proteins with experimental evidence in the requested aspect.

**Final ranking.** A term can enter the ranking through the model or either
set of neighbors. ProtLoom averages the model score and the two weighted
fractions of neighbors supporting that term. If the query lacks usable
annotations, the mean uses only the model and sequence support. The score
expresses relative priority for review.

The [method guide](docs/method.md) gives the equations, sampling rules,
exclusions, evidence policy and conditions under which ProtLoom abstains.

## Evaluation

We evaluated **259 proteins from ten species** with experimental GO annotations
on 11 October 2026. The task was to rank additional terms recorded by 2 December.
Each aspect contributed 96 targets. We excluded earlier evaluation targets,
close sequence matches and references sharing a recorded Pfam family with a
test protein. This left 43,646 proteins for local methods.

Each cell gives **Fmax / MAP**. Fmax summarizes precision and recall at the
best common threshold for each method and aspect. Mean average precision
(MAP) measures how early newly recorded terms appear in each ranking.
Higher values are better.

| Method | MF | BP | CC |
| --- | ---: | ---: | ---: |
| ProtLoom | 0.446 / 0.463 | 0.195 / 0.162 | 0.251 / 0.284 |
| Previous ProtLoom | 0.339 / 0.398 | 0.163 / 0.152 | 0.238 / 0.253 |
| ProtT5 10-NN | 0.309 / 0.344 | 0.142 / 0.127 | 0.194 / 0.183 |
| ProtT5 MLP | 0.363 / 0.384 | 0.152 / 0.140 | 0.262 / 0.317 |
| ProteInfer | 0.199 / 0.217 | 0.161 / 0.142 | 0.314 / 0.329 |

Compared with the previous implementation, ProtLoom scored more of the new
BP terms (83.2% versus 60.4%) and improved all six point estimates.
Only the two MF differences excluded zero after correction for multiple
comparisons. BP scores exceeded both neural comparators on this set.
ProteInfer led on CC.

Shared annotations helped prioritize new terms. Removing their vote reduced MAP in all three aspects. Removing the final
TabICLv2 score slightly increased MAP in all three, while BP Fmax fell
by 0.003. This study provides limited evidence for the additional cost
of tabular inference on partially annotated proteins.

**Computation.** Median CPU time per protein and aspect fell from 17.49 to
4.24 seconds (4.12× speedup). Both runs used five threads, precomputed
vectors and a loaded model. These measurements exclude sequence encoding,
network and service startup.

The [validation report](benchmarks/validation) includes paired uncertainty
intervals, component comparisons, stricter family exclusions and reproduction
commands. The results concern retrospective annotation completion. Performance
on proteins with no known terms remains an open question. See the
[evaluation guide](docs/evaluation.md) for earlier studies, including CAFA5.

## Use ProtLoom

Connect an MCP client over Streamable HTTP to
[the hosted endpoint](https://rauf-yanmaz--protloom-mcp.us-east.modal.run/mcp).
Search by protein or gene name and organism, or provide a reviewed UniProt
accession directly. The public service uses stored embeddings and shares a
daily quota of 12 model runs across callers.

| Tool | Purpose |
| --- | --- |
| `search_proteins` | Resolve names to reviewed UniProt records. |
| `analyze_protein` | Inspect the sequence and recorded annotations. |
| `predict_functions` | Rank additional GO terms with supporting evidence. |
| `compare_predictions` | Examine how explicit assumptions change the ranking. |

The [local demo](docs/runbook.md#local-demo) supports search and annotation lookup
with synthetic records. For predictions, follow the [model and reference setup](docs/runbook.md#local-prediction-setup).
Local deployments can also accept a sequence in plain text or FASTA format.

## Repository

- [Prediction engine](src/protloom/engine), [reference data](src/protloom/data) and [method settings](configs/method.toml)
- [Study design and software checks](docs/evaluation.md), [experiments](research) and [tests](tests)
- [MCP service](src/protloom/mcp), [analysis view](ui) and [deployment](deployment)
- [Data sources, model provenance and licensing](docs/provenance.md)
