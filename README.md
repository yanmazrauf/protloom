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
applies. The service runs one of six models per requested aspect on CPU, using stored embeddings.

| Full model | Training proteins | GO outputs |
| --- | ---: | ---: |
| Molecular function | 33,340 | 6,665 |
| Biological process | 24,591 | 13,569 |
| Cellular component | 30,288 | 2,295 |

The [training manifest](deployment/model-manifest.json) records the exact
reference, encoder, per-model counts and checksums. Each response identifies
the model bundle and the classifier used for each aspect.

## Evaluation

### Frozen models on later experimental annotations

We evaluated the deployed weights without refitting. The main comparison
used **354 proteins from 11 species**, including 121 human and 107 mouse
proteins. These yielded 438 protein–aspect queries and 4,236 new GO
associations after propagation. We excluded prior study targets and
sequences with more than one vector in the reference.

We compared the July and December 2026 [GOA releases](https://www.ebi.ac.uk/GOA/downloads)
and retained new experimental annotations dated 6 August through 1 December.
The training labels for these species end on 28 April. **This is a
retrospective comparison.** The Swiss-Prot sequence collection and training
labels for another species overlap the observation window. The complete
reference was frozen on 3 December and the MLPs were fitted on 27 December.

| Method | MAP | Fmax | Recall at 20 | CPU ms per protein |
| --- | ---: | ---: | ---: | ---: |
| **ProtLoom** | **0.3977** | **0.4230** | **50.2%** | 328.4 |
| Transfer alone | 0.3976 | 0.4076 | 49.1% | 271.1 |
| ProtT5 MLP alone | 0.2991 | 0.3456 | 48.1% | 36.7 |
| [ProteInfer](https://pmc.ncbi.nlm.nih.gov/articles/PMC10063232/) | 0.2922 | 0.3427 | 42.8% | 327.2 |
| [DIAMOND](https://doi.org/10.1038/s41592-021-01101-x) label transfer | 0.2856 | 0.3754 | 39.0% | 40.6 |

Mean average precision (MAP) measures how early new terms appear in the
ranking. Recall at 20 measures the fraction recovered in the first 20
positions. Both average over queries. Fmax averages the best protein-level
F1 in each GO aspect. All methods use the same mask for previously known
terms. Without masking terms known only to external sources, ProtLoom’s
top 20 recovered **47.4%** of new terms.

ProtLoom gained 0.0986 MAP over the MLP, 0.1055 over ProteInfer and 0.1121
over DIAMOND. All three adjusted paired intervals excluded zero.
**The gain over transfer alone was inconclusive** (ΔMAP +0.0001,
98.75% interval −0.0174 to +0.0167). Neural reranking increased mean CPU
time by 21% and improved recall at 20 by 1.1 percentage points.

Times cover all 360 proteins across both studies on one CPU with three
threads. ProtT5 methods reuse stored embeddings. The two transfer methods
also assemble supporting evidence. These are single-run scoring times,
excluding training, network calls and service startup.

### How much was known about each protein?

The table reports MAP. We determined prior knowledge from both the
reference and earlier experimental records. A protein missing from the
service’s annotation table may already have been studied elsewhere.

| Prior experimental knowledge | Queries | ProtLoom | Transfer | MLP | ProteInfer | DIAMOND |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None (NK) | 115 | **0.4990** | 0.4793 | 0.3763 | 0.3228 | 0.2906 |
| Other GO aspects only (LK) | 107 | **0.5863** | 0.5753 | 0.4422 | 0.4537 | 0.4211 |
| Same GO aspect (PK) | 216 | 0.2503 | **0.2661** | 0.1871 | 0.1959 | 0.2159 |

Of the 245 proteins without experimental labels in the service reference,
**84** also lacked experimental labels in the baseline sources. ProtLoom
had higher MAP than transfer alone in NK and LK, and lower MAP in PK.
These subgroup comparisons are descriptive.

### Annotations after the reference freeze

The [29 December PomBase release](https://www.pombase.org/data/annotations/Gene_ontology/)
yielded six eligible *Schizosaccharomyces pombe* proteins with 57 new
biological process associations after 3 December. ProteInfer reached
0.3341 MAP, transfer 0.3018, ProtLoom 0.2699, DIAMOND 0.2037 and the MLP
0.2014. All six lacked labels in the service reference but had prior
experimental records in PomBase. This sample is too small to establish
a ranking. No eligible label in either panel postdated model fitting.
Prospective validation of the deployed models remains open.

[Protocol and reproduction](benchmarks) · [Results by species and aspect](benchmarks/results/scores.csv) · [Query-level data](benchmarks/results/queries.csv) · [Runtime](benchmarks/results/runtime.csv)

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
- [Evaluation protocol](benchmarks), [results](benchmarks/results) and [software tests](tests)
- [MCP service](src/protloom/mcp), [analysis view](ui) and [deployment](deployment)
- [Data sources, model provenance and licensing](docs/provenance.md)
