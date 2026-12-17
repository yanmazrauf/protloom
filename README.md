# ProtLoom

ProtLoom ranks [Gene Ontology (GO)](https://geneontology.org/) terms that may
be missing from a protein’s annotations. It combines label transfer from
similar proteins with a tabular model that selects its examples for each
query. The model weights remain fixed.

A query returns separate rankings for **molecular function** (MF), **biological
process** (BP) and **cellular component** (CC). Each result distinguishes recorded
annotations, user assumptions and predictions. A user can inspect which
reference proteins support a term and how much each scoring component contributed.

[Method](docs/method.md) · [CAFA5 study](benchmarks/cafa5) ·
[Local demo](docs/runbook.md#local-demo) · [Public access](docs/runbook.md#public-access)

## How ProtLoom works

![A protein query and reference databases feed two scoring components. Query-specific TabICLv2 inference and weighted neighbor votes produce one GO ranking.](docs/protloom-architecture.svg)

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

**Context selection.** The engine selects up to 512 protein–term examples
from three pools. One supplies sequence neighbors, another supplies proteins
with shared annotations, and the third supplies examples for individual
terms. Sequence similarity and prior knowledge determine the allocation.
An unlabeled pair can serve as a provisional negative only when the protein
has experimental evidence in that aspect.

**In-context inference.** Each example and candidate has 53 protein descriptors
and 22 pair features. ProtLoom hides each example’s target annotation and
computes shared statistics after excluding the query and context proteins
and their identical sequences. Eight [TabICLv2](https://proceedings.mlr.press/v306/qu26a.html)
estimators score the candidate table. A scored ancestor inherits a higher
descendant score where applicable.

**Label transfer.** The ten closest eligible neighbors vote for their
propagated GO terms. A term’s support is the share of total positive cosine
weight carried by neighbors annotated with that term.

**Final ranking.** The engine takes the union of eligible terms from both
components. Each component contributes half the final score. Missing
components contribute zero. For example, a tabular score of 0.70 and neighbor
support of 0.40 give a ranking score of 0.55. This number expresses relative
priority. It has no calibrated probability interpretation.

The [method guide](docs/method.md) gives the equations, sampling rules,
exclusions, evidence policy and conditions under which ProtLoom abstains.

## Evaluation

We asked whether adding query-specific tabular inference improves on
nearest-neighbor transfer when both methods have access to the same reference.
We fixed the scoring rule after a [four-organism development study](benchmarks/temporal)
and evaluated it on a separate sample of **165 previously unused yeast
proteins** from the [CAFA5 partial-knowledge task](https://doi.org/10.5281/zenodo.22381862).

Each aspect contains 64 targets with prior knowledge in that aspect and at
least one newly recorded term. Some proteins qualify in multiple aspects.
We excluded previous evaluation targets and exact sequence matches. The
192 protein–aspect pairs were identical across methods.

### Ranking and threshold performance

Each cell reports **Fmax / MAP**. Fmax summarizes precision and recall at
the best common threshold within an aspect. Mean average precision (MAP)
measures the ordering of new terms within each protein. Higher is better
for both metrics.

| Method | MF | BP | CC |
| --- | ---: | ---: | ---: |
| ProtLoom | 0.166 / 0.143 | 0.160 / 0.159 | 0.178 / 0.192 |
| Local ProtT5 10-NN | 0.135 / 0.118 | 0.166 / 0.151 | 0.196 / 0.178 |
| TabICLv2 component | 0.182 / 0.158 | 0.170 / 0.129 | 0.176 / 0.186 |
| Term frequency | 0.107 / 0.110 | 0.114 / 0.109 | 0.091 / 0.109 |
| CAFA5 BLAST | 0.133 / 0.137 | 0.085 / 0.045 | 0.104 / 0.117 |
| CAFA5 ProtT5 5-NN | 0.146 / 0.085 | 0.118 / 0.041 | 0.140 / 0.117 |
| CAFA5 non-experimental | 0.078 / 0.020 | 0.096 / 0.029 | 0.215 / 0.130 |

**Primary comparison.** ProtLoom had higher observed MAP than local 10-NN in
all three aspects. Fmax increased by 0.032 in MF and decreased by 0.006 in
BP and 0.018 in CC. The paired intervals for all six differences included
zero. These results do not establish a consistent gain over 10-NN.

![Paired Fmax differences between ProtLoom and local 10-NN. The 95% interval crosses zero for each aspect.](benchmarks/cafa5/effects.svg)

**Contribution of each component.** Adding the neighbor votes to TabICLv2
increased BP MAP from 0.129 to 0.159, while MF MAP fell from 0.158 to 0.143.
The component row uses the same inference calls. It isolates the effect of
the averaging step.

**External comparison.** ProtLoom outscored the published BLAST predictions
on BP Fmax by 0.075 (paired 95% interval 0.026 to 0.136). The non-experimental
baseline had the highest CC Fmax but covered only 38 of 64 targets.
External methods had different reference data. These contrasts are exploratory.

**Computational cost.** Median local inference time per target and aspect
was 18.9–28.4 seconds for ProtLoom and 7–11 milliseconds for 10-NN on CPU
with precomputed embeddings. The results leave the additional cost difficult
to justify for bulk ranking on this cohort.

The study uses the CAFA5 ontology, terms of interest, known-term exclusions
and information accretion weights. The [full report](benchmarks/cafa5)
includes weighted Fmax, minimum semantic distance (Smin), coverage,
per-protein results, paired uncertainty estimates and reproduction commands.

**Scope.** This is a retrospective evaluation of partial knowledge in one
organism. The reference uses later sequence and annotation releases filtered
against historical knowledge. The results do not establish performance on a
blind CAFA round or on proteins without prior annotations.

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
