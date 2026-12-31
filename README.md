# ProtLoom

ProtLoom ranks [Gene Ontology (GO)](https://geneontology.org/) terms that
may be missing from a protein's annotations. It finds candidate terms in
the experimental annotations of similar proteins. The ranking depends
on the evidence available for each GO aspect. When an aspect has no known
terms, a neural network refines the ranking.
When terms are known, ProtLoom combines evidence from sequence similarity
and shared annotations.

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
  One uses the 128 nearest original ProtT5 vectors among proteins with
  experimental evidence in that aspect. The other uses the overlap between
  known terms across all three aspects, weighted by their information
  content with [simGIC](https://doi.org/10.1186/1471-2105-9-S5-S4).

For each term, the transfer score is the mean of the available votes.
ProtLoom filters out known, negated and incompatible terms and excludes
GO roots. Only terms supported by reference proteins can appear.

- **Without known terms in the aspect**, the final score is 25% sequence
  support and 75% output from a multilayer perceptron (MLP) trained on
  ProtT5 embeddings. Each ancestor inherits the highest score among itself
  and its descendants. A term outside the model vocabulary keeps only its
  weighted sequence contribution.
- **With known terms in the aspect**, the transfer score is final.
  A sequence vote of 0.60 and an annotation vote of 0.20 yield a score
  of 0.40. This path skips the MLP.

Supporting proteins explain the transfer votes. The scores rank hypotheses
and have no calibrated probability interpretation. See the [equations](docs/method.md).

### Models used by the service

The hosted service uses UniProtKB/Swiss-Prot **2026_04**. For each aspect,
one model uses all eligible rows and five models each omit a different
group of sequences. When neural scoring is needed, ProtLoom checks
whether the query sequence contributed labels in that aspect. If so,
it selects the model that excluded its group. Identical sequences
share a group even when their accessions differ. Otherwise the full model
applies. Neural inference uses stored embeddings on CPU.

| Full model | Training proteins | GO outputs |
| --- | ---: | ---: |
| Molecular function | 33,340 | 6,665 |
| Biological process | 24,591 | 13,569 |
| Cellular component | 30,288 | 2,295 |

The [training manifest](deployment/model-manifest.json) records the exact
reference, encoder, per-model counts and checksums. Each response identifies
the model bundle. In this release, `selection_policy` is
`aspect_aware_reranking`. A null `mlp_head` indicates that the classifier
was skipped. Check these fields when comparing a hosted response with
the evaluation below.

## Evaluation

### Predicting later experimental annotations

The main [GOA](https://www.ebi.ac.uk/GOA/downloads) panel contains
**354 proteins from 11 species**, including 121 human and 107 mouse
proteins. We evaluated 438 protein–aspect pairs with 4,236 newly recorded
associations after GO propagation. We excluded earlier study targets,
duplicate sequences and terms already known at baseline.

The labels for these species in the reference end on 28 April 2026.
We compared July and December releases for experimental annotations
dated 6 August through 1 December. The reference was assembled on
3 December and the classifiers were fitted on 27 December. **This is a
retrospective development comparison.** We used earlier results on this
panel to decide when to skip the MLP. The weights stayed fixed.

| Method | MAP | Fmax | Recall at 20 | CPU ms per protein |
| --- | ---: | ---: | ---: | ---: |
| **ProtLoom** | **0.4051** | **0.4302** | 50.2% | 343.2 |
| [Previous release](https://github.com/yanmazrauf/protloom/tree/e81a30d38df74ee219d92e5d74ea5c7ed6c880c6) | 0.3977 | 0.4230 | 50.2% | 437.8 |
| Transfer alone | 0.3981 | 0.4093 | 49.4% | 317.1 |
| ProtT5 MLP alone | 0.2991 | 0.3456 | 48.1% | 58.4 |
| [ProteInfer](https://pmc.ncbi.nlm.nih.gov/articles/PMC10063232/) | 0.2922 | 0.3427 | 42.8% | 537.1 |
| [DIAMOND](https://doi.org/10.1038/s41592-021-01101-x) label transfer | 0.2856 | 0.3754 | 39.0% | 84.6 |

Mean average precision (MAP) rewards ranking new terms early. Recall at
20 measures the fraction recovered in the first 20 positions. Both average
over queries. Fmax averages the best protein-level F1 in each GO aspect.
All methods use the same prior-term mask. Before removing terms known
only to external sources, ProtLoom recovered 47.3% in its top 20.

**What changed?** In the 101 queries with visible terms in the requested
aspect, MAP rose from 0.2335 to 0.2657. We now search only annotated
neighbors in that aspect and skip the MLP. The other 337 rankings were
unchanged. Overall recall at 20 fell by 0.08 percentage points.
The paired 99% intervals for the MAP differences include zero against
both the previous release (+0.0074, −0.0013 to +0.0180) and transfer
alone (+0.0070, −0.0076 to +0.0207). The intervals against the standalone
MLP, ProteInfer and DIAMOND were entirely positive.

**Computing cost.** Scoring the same 368 proteins across all three dated
panels took 126.3 seconds, down from 161.1 seconds (**21.6% less wall
time**). Transfer alone took 116.7 seconds. We timed one run per method
on a Ryzen 5 4600H with three numerical threads. ProtT5 methods reused
stored vectors. ProtLoom and transfer also assembled evidence.
These figures exclude training, network calls and service startup.

### Prior knowledge

The table gives MAP by prior experimental evidence across the reference
and external baseline records. Only 84 of the 245 proteins without
snapshot labels also lacked experimental annotations in the baseline.
The ranking rule uses only information visible in the request.

| Prior evidence | Queries | ProtLoom | Transfer | MLP | ProteInfer | DIAMOND |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None (NK) | 115 | 0.4990 | 0.4793 | 0.3763 | 0.3228 | 0.2906 |
| Other aspects only (LK) | 107 | 0.5863 | 0.5753 | 0.4422 | 0.4537 | 0.4211 |
| Same aspect (PK) | 216 | 0.2654 | 0.2671 | 0.1871 | 0.1959 | 0.2159 |

### Remote homologs

We searched 45,620 experimentally annotated reference proteins using
DIAMOND in very-sensitive mode. After excluding self hits, we required
E ≤ 0.001 and alignment coverage of at least 70% of both sequences.
We used the highest qualifying sequence identity per protein as a proxy
for relatedness. This screen can miss shared domains. It does not
establish independence at the protein-family level.

| GOA alignment group | Proteins | Queries | ProtLoom MAP | Previous | Transfer | MLP | ProteInfer | DIAMOND |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Remote (<30%) | 20 | 28 | 0.4169 | 0.4200 | 0.4021 | 0.3227 | 0.4292 | 0.2088 |
| Closer (≥30%) | 264 | 317 | 0.3736 | 0.3640 | 0.3725 | 0.2762 | 0.2637 | 0.2986 |
| Partial matches only | 46 | 60 | 0.4877 | 0.4839 | 0.4670 | 0.3615 | 0.3356 | 0.4102 |
| No significant hit | 24 | 33 | 0.5472 | 0.5459 | 0.5155 | 0.3854 | 0.3715 | 0.0000 |

ProteInfer had the highest observed MAP in the remote group. The
ProtLoom difference was −0.0123 (99% interval −0.2176 to +0.1558).
Only four remote queries used the revised scoring path. This sample
cannot establish a gain for remote homologs.

### Recovering hidden annotations

To test the revised path on different proteins, we hid one experimental
term per protein while keeping another term in the same aspect visible.
We scored the hidden term and its ancestors after removing anything
implied by the remaining annotations. None of these 224 proteins appeared
in the dated panels or earlier target lists. This test measures recovery
of known functions under masking.

| Alignment group | Proteins | Previous MAP | ProtLoom MAP | Previous recall at 20 | ProtLoom recall at 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Remote | 96 | 0.4847 | 0.4845 | 70.6% | 65.7% |
| Closer | 128 | 0.6141 | 0.6317 | 76.5% | 77.4% |

For remote matches, average precision barely changed and recall at 20
fell by 4.9 percentage points (paired 97.5% interval −11.2 to +0.4).
The MAP differences were uncertain in both groups. The clearest benefit
of the revised path is lower measured computation time. The [masked
queries](benchmarks/results/masked.csv) show where it lost or gained hits.

### Additional dated panels

Screening 47 more organisms in [GOEX](https://ftp.ebi.ac.uk/pub/contrib/goa/goex/releases/)
yielded eight eligible proteins from frog and tomato. ProtLoom reached
0.4530 MAP and transfer 0.4253. All eight lacked visible annotations.
The [PomBase](https://www.pombase.org/data/annotations/Gene_ontology/)
panel contributed six fission yeast proteins annotated after the
reference freeze. ProtLoom reached 0.2699 MAP, transfer 0.3018 and
ProteInfer 0.3341. Neither small panel establishes a ranking.
**No eligible annotation postdates model fitting.**

[Protocol and reproduction](benchmarks) · [Results by species and aspect](benchmarks/results/scores.csv) · [Queries](benchmarks/results/queries.csv) · [Runtime](benchmarks/results/runtime.csv)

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
