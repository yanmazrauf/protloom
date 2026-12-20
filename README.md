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

Does query-specific tabular inference improve on transfer from similar
proteins? We fixed the scoring rule after a [development study](benchmarks/temporal)
and evaluated **652 previously unused proteins** from the
[CAFA5 partial-knowledge task](https://doi.org/10.5281/zenodo.22381862).
Each GO aspect includes 64 human, 64 mouse, 64 rat and 64 yeast proteins.
Some proteins qualify in several aspects, giving 768 protein–aspect pairs.

Each target had known annotations at the CAFA5 submission deadline and
acquired at least one additional term by March 2025. We removed known terms
and their ancestors from scoring. All seven methods faced the same targets
and 4,292 new protein–term pairs after ontology propagation.

### Performance on held-out proteins

Each cell gives **Fmax / MAP**. Fmax measures precision and recall at the
best shared threshold for each method and aspect. Mean average precision
(MAP) measures how early newly recorded terms appear in each protein’s
ranking. Higher values are better for both metrics.

| Method | MF | BP | CC |
| --- | ---: | ---: | ---: |
| ProtLoom | 0.156 / 0.203 | 0.149 / 0.155 | 0.261 / 0.291 |
| Local ProtT5 10-NN | 0.144 / 0.159 | 0.113 / 0.109 | 0.225 / 0.203 |
| TabICLv2 component | 0.155 / 0.197 | 0.146 / 0.153 | 0.235 / 0.267 |
| Term frequency | 0.085 / 0.102 | 0.119 / 0.119 | 0.167 / 0.169 |
| CAFA5 BLAST | 0.148 / 0.138 | 0.076 / 0.056 | 0.223 / 0.179 |
| CAFA5 ProtT5 5-NN | 0.155 / 0.102 | 0.089 / 0.044 | 0.227 / 0.149 |
| CAFA5 non-experimental | 0.174 / 0.087 | 0.120 / 0.038 | 0.262 / 0.129 |

**Comparison with local 10-NN.** Both methods used the same reference data.
ProtLoom improved MAP by 0.045 in MF, 0.046 in BP and 0.088 in CC. The
observed difference was positive in all [12 organism–aspect groups](benchmarks/cafa5/species.csv).
Fmax also increased in all three pooled comparisons. Only the BP interval
excluded zero after correction for the three primary comparisons.

![Fmax differences between ProtLoom and local 10-NN with paired 98.33% bootstrap intervals. Only the BP interval excludes zero.](benchmarks/cafa5/effects.svg)

**Contribution of the two components.** The TabICLv2 scores alone came
close to the final ranking in MF and BP. Adding the neighbor votes had its
largest effect in CC, where MAP rose from 0.267 to 0.291. This comparison
isolates the final averaging step. The tabular features already encode
sequence similarity.

**Published baselines.** ProtLoom had the highest observed MAP in this
comparison. The CAFA5 non-experimental baseline had the highest MF and CC
Fmax and covered about 74% of targets in each. The published methods used
different sources of prior knowledge.

**Cost.** With precomputed embeddings, median CPU time per protein and
aspect ranged from 17.6 to 33.1 seconds for ProtLoom and 28 to 55 milliseconds
for local 10-NN. This cost matters for large screens.

**Scope.** We excluded earlier targets and identical sequences. The
evaluation reuses the CAFA5 archive and reconstructs past knowledge from
later releases. Related proteins can occur across the split. Generalization
to new families, future releases and proteins without prior annotations
remains untested.

The [full report](benchmarks/cafa5) gives results by organism, uncertainty
estimates, information-weighted metrics, coverage and reproduction commands.
A separate [encoder comparison](benchmarks/cafa5#sequence-encoder-check)
examines ProtT5 and EmbeddingGemma 2 on the same 652 sequences.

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
