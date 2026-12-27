# ProtLoom

ProtLoom ranks [Gene Ontology (GO)](https://geneontology.org/) terms that
may be missing from a protein's annotations. It finds candidate terms in
the experimental annotations of similar proteins, then ranks them using
**25% neighbor support and 75% neural score**. A multilayer perceptron
(MLP) estimates the neural score from the query's ProtT5 embedding.
Only terms with reference support enter the ranking.

The service returns separate rankings for **molecular function** (MF),
**biological process** (BP) and **cellular component** (CC). Each prediction
lists supporting reference proteins, evidence codes and the contribution
of each available source. Users can add a term as a hypothesis and compare
the resulting rankings. Recorded annotations remain distinct from assumptions.

[Method](docs/method.md) · [Evaluation](#evaluation) ·
[Local demo](docs/runbook.md#local-demo) · [Public access](docs/runbook.md#public-access)

## How ProtLoom works

![From protein query and Swiss-Prot records to two retrieval paths, sequence-held-out MLP inference and GO rankings.](docs/protloom-architecture.svg)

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
| [Swiss-Prot classifiers](deployment/model-manifest.json) | MLP weights, standardization statistics and GO output IDs per aspect | Score the query with a model trained without its sequence. |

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

For each term, the transfer score is the mean of the available votes.
ProtLoom filters out known, negated and incompatible terms and excludes
GO roots. The MLP assigns scores to terms in its vocabulary. Each ancestor
inherits the highest score among itself and its descendants. An eligible
term outside the model vocabulary keeps only its weighted transfer contribution.

For example, a sequence vote of 0.60 and an annotation vote of 0.20 give
transfer support of 0.40. An MLP score of 0.80 yields a final score of
**0.70**. Supporting proteins explain the transfer vote. The final score
is an uncalibrated ranking statistic. See the [equations](docs/method.md).

### Models used by the service

The hosted service uses UniProtKB/Swiss-Prot **2026_04**. For each aspect,
one model uses all eligible rows and five models each omit a different
group of sequences. If a query sequence contributed labels in that aspect,
ProtLoom selects the model that excluded its group. Identical sequences
share a group even when their accessions differ. Otherwise the full model
applies. All 18 models run on CPU using stored embeddings.

| Full model | Training proteins | GO outputs |
| --- | ---: | ---: |
| Molecular function | 33,340 | 6,665 |
| Biological process | 24,591 | 13,569 |
| Cellular component | 30,288 | 2,295 |

The [training manifest](deployment/model-manifest.json) records the exact
reference, encoder, per-model counts and checksums. Each response identifies
the model bundle and the classifier used for each aspect.

## Evaluation

### Does neural reranking improve label transfer?

We held out **4,471 proteins from six additional species** for the
[CAFA5 study](benchmarks/fusion). None of those species contributed labels
to the four-species reference. We compared transfer alone, an MLP alone
and the complete ProtLoom ranking. We selected the 75% MLP weight on 437
separate proteins. Each query pairs one protein with one GO aspect.

Each cell reports **Fmax / MAP**. Fmax summarizes precision and recall at
the best threshold within an aspect. Mean average precision (MAP) rewards
ranking new terms early. The overall row weights all nine combinations of
knowledge level and GO aspect equally.

| Prior knowledge | Queries | Transfer | MLP | ProtLoom |
| --- | ---: | ---: | ---: | ---: |
| None (NK) | 764 | 0.471 / 0.493 | 0.492 / 0.514 | 0.495 / 0.520 |
| Other aspects only (LK) | 765 | 0.500 / 0.540 | 0.516 / 0.551 | 0.516 / 0.559 |
| Same aspect (PK) | 4,242 | 0.217 / 0.256 | 0.220 / 0.253 | 0.224 / 0.260 |
| **Overall** | **5,771** | **0.396 / 0.430** | **0.409 / 0.439** | **0.412 / 0.446** |

ProtLoom improved overall MAP by **0.0166** over transfer and
**0.0073** over the MLP. Both adjusted 97.5% intervals excluded zero.
Allowing the network to add terms without neighbor support raised MAP by
a further 0.0007. The supported ranking retains an evidence trail for
each candidate. It does not explain the neural part of the score.
Recall at 20 rose from 54.8% for transfer to 56.7% for ProtLoom.

Median CPU scoring time was 16.9 ms for transfer, 1.4 ms for the MLP and
20.0 ms for ProtLoom with cached embeddings. Training the three MLPs
took 531 seconds. The [report](benchmarks/fusion) covers memory, first
queries, subgroup results and the evaluation protocol.

**Scope.** These results measure the ranking method on a historical
reference. The service uses independently fitted Swiss-Prot weights.
Its accuracy and end-to-end latency require separate evaluation. Gains
varied by species, and the earlier cohort showed a loss for same-aspect
predictions.

### How the retrieval rule changed

The [retrieval study](benchmarks/transfer) compared the transfer component
with its predecessor on 50,993 reference vectors. All study proteins
and exact copies were excluded before fitting classifiers and indices.

#### Previously unused proteins

We identified 394 additional proteins in the [CAFA5 archive](https://doi.org/10.5281/zenodo.22381862)
after screening against earlier targets. Only two queries concerned
molecular function. We therefore evaluated biological process and cellular
component on 459 queries from 392 proteins, mostly mouse and human.

| Prior knowledge | Queries | Previous rule | Transfer | ProtT5 MLP |
| --- | ---: | ---: | ---: | ---: |
| None (NK) | 193 | 0.422 / 0.447 | **0.442 / 0.467** | 0.465 / 0.478 |
| Other aspects only (LK) | 266 | 0.532 / 0.563 | **0.527 / 0.565** | 0.539 / 0.561 |

For NK, transfer improved MAP over the previous rule by **0.020**
(adjusted interval +0.007 to +0.035). For LK, the difference was
+0.002 (−0.013 to +0.019) and Fmax decreased by 0.005. The MLP had
higher Fmax in both groups. Neither MAP comparison with the MLP
established a clear advantage for either method.

#### Original test cohort

The original 819 test proteins motivated the revision. These results
describe the change across all three GO aspects on that familiar cohort.

| Prior knowledge | Queries | Previous rule | Transfer | ProtT5 MLP |
| --- | ---: | ---: | ---: | ---: |
| None (NK) | 307 | 0.515 / 0.543 | **0.532 / 0.562** | 0.538 / 0.565 |
| Other aspects only (LK) | 340 | 0.504 / 0.517 | **0.509 / 0.557** | 0.515 / 0.548 |
| Same aspect (PK) | 352 | 0.185 / 0.222 | **0.185 / 0.222** | 0.176 / 0.200 |

The largest LK gain came from molecular function, where MAP rose from
0.470 to 0.574. The additional cohort was too small in that aspect to
verify this result. Transfer retained the same PK scores on every query.
The contribution of shared annotations on PK was +0.026 MAP relative
to the sequence vote alone.

The [retrieval study](benchmarks/transfer) reports matched controls,
candidate coverage, uncertainty and reproduction steps. Both cohorts use
the same historical release and allow nonidentical reference homologs.
The [earlier external comparison](benchmarks/comparison) covers ProteInfer,
ESM–GRU, INGA and other methods. The [TabICL study](benchmarks/ablation)
documents the choice of transfer over TabICL. Those studies evaluated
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

- [MLP training](src/protloom/training.py) and [model selection and inference](src/protloom/mlp.py)
- [Prediction engine](src/protloom/engine), [reference data](src/protloom/data) and [method settings](configs/method.toml)
- [Study design and software checks](docs/evaluation.md), [experiments](research) and [tests](tests)
- [MCP service](src/protloom/mcp), [analysis view](ui) and [deployment](deployment)
- [Data sources, model provenance and licensing](docs/provenance.md)
