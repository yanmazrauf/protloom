# ProtLoom

ProtLoom ranks [Gene Ontology (GO)](https://geneontology.org/) terms that
may be missing from a protein's annotations. For a protein with no known
functions, it transfers experimental annotations from proteins with similar
ProtT5 embeddings. When prior annotations are available, it also finds
proteins that share informative GO terms.

The service returns separate rankings for **molecular function** (MF),
**biological process** (BP) and **cellular component** (CC). Each prediction
lists supporting reference proteins, evidence codes and the contribution
of each available source. Users can add a term as a hypothesis and compare
the resulting rankings. Recorded annotations remain distinct from assumptions.

[Method](docs/method.md) · [Evaluation](benchmarks/ablation) ·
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

1. **Retrieve sequence neighbors.** Exclude the query and all identical
   sequences. Search the 128 closest ProtT5 vectors. Keep positive matches
   with experimental evidence in the requested aspect and give closer
   matches exponentially more weight.
2. **Find proteins with related annotations.** Compare known terms across
   all three aspects using [simGIC](https://doi.org/10.1186/1471-2105-9-S5-S4).
   Shared rare terms contribute more than common ones. Retain up to 128
   eligible proteins with positive overlap.
3. **Rank additional terms.** Each group votes for the GO terms its proteins
   carry, including their ancestors. The score is the mean of the available
   weighted vote fractions. A protein with no prior annotations receives
   only sequence votes. The engine excludes known terms, roots and terms
   contradicted by explicit negative evidence.

Scores express support among the retrieved proteins. They are uncalibrated.
The [method guide](docs/method.md) gives the equations and filtering rules.

## Evaluation

We compared the complete prediction pipeline with and without TabICLv2
on a new sample from the [CAFA5 evaluation archive](https://doi.org/10.5281/zenodo.22381862).
We used **437 proteins for method selection** and **819 separate proteins
for testing**. The test set covers human, mouse, rat and yeast proteins
and contains 999 protein–aspect pairs with 10,664 new associations.

Each cell reports **Fmax / MAP**, averaged equally over MF, BP and CC.
Fmax summarizes precision and recall at the best shared threshold within an
aspect. MAP measures how early new terms appear in each protein's ranking.

| Knowledge at the prediction deadline | Queries | ProtLoom | With TabICLv2 | ProtT5 10-NN |
| --- | ---: | ---: | ---: | ---: |
| No experimental annotation in any aspect | 307 | 0.514 / 0.544 | 0.517 / 0.538 | 0.444 / 0.412 |
| Annotations only in other aspects | 340 | 0.504 / 0.517 | 0.502 / 0.519 | 0.475 / 0.444 |
| Annotations in the requested aspect | 352 | 0.184 / 0.222 | 0.197 / 0.226 | 0.146 / 0.140 |

The selection rule favored label transfer alone in all three groups.
In the test set, TabICLv2 added little to the group averages, though it
improved MAP for partially annotated CC targets from 0.272 to 0.292.
All six adjusted intervals for group differences included zero. The study
does not establish equivalence.

**Computation.** Removing context construction and TabICLv2 reduced median
time per test query from 3.911 to 0.118 seconds on five CPU threads.
Total process CPU time fell by 95.6%. Both methods used precomputed vectors.
The measurements exclude sequence encoding, network latency and service startup.

The [study report](benchmarks/ablation) includes individual aspects,
paired confidence intervals, runtime distributions and reproduction commands.
This retrospective study uses new targets from a previously used release.
The [evaluation guide](docs/evaluation.md) describes the earlier studies.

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
