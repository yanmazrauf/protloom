# ProtLoom

ProtLoom ranks [Gene Ontology (GO)](https://geneontology.org/) terms that
may be missing from a protein's annotations. It uses experimental
evidence from proteins with similar ProtT5 embeddings. When the query
already has annotations in the requested GO aspect, ProtLoom also looks
for proteins that share informative GO terms.

The service returns separate rankings for **molecular function** (MF),
**biological process** (BP) and **cellular component** (CC). Each prediction
lists supporting reference proteins, evidence codes and the contribution
of each available source. Users can add a term as a hypothesis and compare
the resulting rankings. Recorded annotations remain distinct from assumptions.

[Method](docs/method.md) · [Evaluation](#evaluation) ·
[Local demo](docs/runbook.md#local-demo) · [Public access](docs/runbook.md#public-access)

## How ProtLoom works

![ProtLoom uses a reference snapshot to transfer labels by sequence and shared annotations.](docs/protloom-architecture.svg)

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
| Reference statistics | Annotation counts and taxonomic constraints | Weight shared terms by information content and filter incompatible predictions where constraints are available. |

### From evidence to a ranking

ProtLoom excludes the query and exact sequence matches, then checks each
GO aspect separately.

- **No terms in the requested aspect.** ProtLoom selects reference proteins
  with experimental evidence in that aspect. It centers and rescales their
  embeddings to reduce the influence of directions that vary widely across
  the reference. The same transformation applies to the query. Up to 128
  neighbors vote for terms in proportion to their similarity weights.
- **Terms already known in that aspect.** ProtLoom combines two votes.
  One uses the original ProtT5 vectors. The other uses the overlap between
  known terms across all three aspects, weighted by their information
  content with [simGIC](https://doi.org/10.1186/1471-2105-9-S5-S4).

Each vote is the fraction of neighbor weight supporting a term. ProtLoom
averages the available votes and removes known terms, roots and incompatible
predictions. The scores are uncalibrated. The [method guide](docs/method.md)
gives the equations and filtering rules.

## Evaluation

### Does an MLP improve ProtLoom?

We held out **4,471 proteins from six additional species** for the
[MLP study](benchmarks/fusion). None of those species contributed labels
to the four-species reference. We compared ProtLoom, a supervised ProtT5
multilayer perceptron (MLP) and a reranker. The reranker retains only terms
supported by ProtLoom neighbors, then combines 25% transfer support with
75% neural score. We selected this weight on 437 separate proteins.

Each cell reports **Fmax / MAP**. Fmax summarizes precision and recall at
the best threshold within an aspect. Mean average precision (MAP) rewards
ranking new terms early. The overall row weights all nine combinations of
knowledge level and GO aspect equally.

| Prior knowledge | Queries | ProtLoom | MLP | Reranker |
| --- | ---: | ---: | ---: | ---: |
| None (NK) | 764 | 0.471 / 0.493 | 0.492 / 0.514 | 0.495 / 0.520 |
| Other aspects only (LK) | 765 | 0.500 / 0.540 | 0.516 / 0.551 | 0.516 / 0.559 |
| Same aspect (PK) | 4,242 | 0.217 / 0.256 | 0.220 / 0.253 | 0.224 / 0.260 |
| **Overall** | **5,771** | **0.396 / 0.430** | **0.409 / 0.439** | **0.412 / 0.446** |

The reranker improved overall MAP by **0.0166** over ProtLoom and
**0.0073** over the MLP. Both adjusted 97.5% intervals excluded zero.
Allowing the network to add terms without neighbor support raised MAP by
a further 0.0007. The supported ranking retains an evidence trail for
each candidate. It does not explain the neural part of the score.
Recall at 20 rose from 54.8% for ProtLoom to 56.7% for the reranker.

Median CPU scoring time was 16.9 ms for ProtLoom, 1.4 ms for the MLP and
20.0 ms for the reranker with cached embeddings. Training the three MLPs
took 531 seconds. The [report](benchmarks/fusion) covers memory, first
queries, subgroup results and the evaluation protocol.

**Method choice.** The reranker is the preferred research method for
balanced ranking accuracy with supporting evidence. The hosted service
continues to use label transfer. The measured advantage varied by species,
and the fitted weights belong to the historical research reference.
The earlier test also showed a loss for same-aspect predictions.

### How the retrieval rule changed

The [retrieval study](benchmarks/transfer) compared the current rule
with its predecessor on 50,993 reference vectors. All study proteins
and exact copies were excluded before fitting classifiers and indices.

#### Previously unused proteins

We identified 394 additional proteins in the [CAFA5 archive](https://doi.org/10.5281/zenodo.22381862)
after screening against earlier targets. Only two queries concerned
molecular function. We therefore evaluated biological process and cellular
component on 459 queries from 392 proteins, mostly mouse and human.

| Prior knowledge | Queries | Previous rule | ProtLoom | ProtT5 MLP |
| --- | ---: | ---: | ---: | ---: |
| None (NK) | 193 | 0.422 / 0.447 | **0.442 / 0.467** | 0.465 / 0.478 |
| Other aspects only (LK) | 266 | 0.532 / 0.563 | **0.527 / 0.565** | 0.539 / 0.561 |

For NK, ProtLoom improved MAP over the previous rule by **0.020**
(adjusted interval +0.007 to +0.035). For LK, the difference was
+0.002 (−0.013 to +0.019) and Fmax decreased by 0.005. The MLP had
higher Fmax in both groups. Neither MAP comparison with the MLP
established a clear advantage for either method.

#### Original test cohort

The original 819 test proteins motivated the revision. These results
describe the change across all three GO aspects on that familiar cohort.

| Prior knowledge | Queries | Previous rule | ProtLoom | ProtT5 MLP |
| --- | ---: | ---: | ---: | ---: |
| None (NK) | 307 | 0.515 / 0.543 | **0.532 / 0.562** | 0.538 / 0.565 |
| Other aspects only (LK) | 340 | 0.504 / 0.517 | **0.509 / 0.557** | 0.515 / 0.548 |
| Same aspect (PK) | 352 | 0.185 / 0.222 | **0.185 / 0.222** | 0.176 / 0.200 |

The largest LK gain came from molecular function, where MAP rose from
0.470 to 0.574. The additional cohort was too small in that aspect to
verify this result. ProtLoom retained the same PK scores on every query.
The contribution of shared annotations on PK was +0.026 MAP relative
to the sequence vote alone.

The [retrieval study](benchmarks/transfer) reports matched controls,
candidate coverage, uncertainty and reproduction steps. Both cohorts use
the same historical release and allow nonidentical reference homologs.
The [earlier external comparison](benchmarks/comparison) covers ProteInfer,
ESM–GRU, INGA and other methods. The [TabICL study](benchmarks/ablation)
documents the decision to use CPU label transfer. Those studies evaluated
the earlier rule with different reference exclusions.

## Use ProtLoom

Connect an MCP client over Streamable HTTP to
[the hosted endpoint](https://rauf-yanmaz--protloom-mcp.us-east.modal.run/mcp).
Search by protein or gene name and organism, or provide a reviewed UniProt
accession directly. The public service uses stored embeddings and shares a
daily quota of 12 prediction runs across callers.

| Tool | Purpose |
| --- | --- |
| `search_proteins` | Resolve names to reviewed UniProt records. |
| `analyze_protein` | Inspect the sequence and recorded annotations. |
| `predict_functions` | Rank additional GO terms with supporting evidence. |
| `compare_predictions` | Examine how explicit assumptions change the ranking. |

The [local demo](docs/runbook.md#local-demo) supports search and annotation lookup
with synthetic records. For predictions, follow the [reference setup](docs/runbook.md#local-prediction-setup).
Local deployments can also accept a sequence in plain text or FASTA format.

## Repository

- [Prediction engine](src/protloom/engine), [reference data](src/protloom/data) and [method settings](configs/method.toml)
- [Study design and software checks](docs/evaluation.md), [experiments](research) and [tests](tests)
- [MCP service](src/protloom/mcp), [analysis view](ui) and [deployment](deployment)
- [Data sources, model provenance and licensing](docs/provenance.md)
