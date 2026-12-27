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

[Method](docs/method.md) · [Evaluation](benchmarks/comparison) ·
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

We asked whether transferring labels from proteins with similar annotations
improves on sequence similarity alone. We also compared ProtLoom with a
supervised ProtT5 classifier, [ProteInfer](https://elifesciences.org/articles/80942)
and published predictions for the same [CAFA5 targets](https://doi.org/10.5281/zenodo.22381862).

### Study design

The held-out set comprised **819 proteins** from human, mouse, rat and
yeast. They contributed 999 protein–aspect queries and 10,664 new GO
associations. The 437 proteins used for method selection were excluded.
We removed all test proteins and exact sequence matches together from the
local reference, leaving 51,844 records. We reran the production algorithm
without changing its parameters.

Each cell reports **Fmax / MAP**, averaged equally across molecular function,
biological process and cellular component. Fmax measures precision and
recall at the best shared threshold within each aspect. Mean average
precision (MAP) rewards ranking newly recorded terms early. The three
groups reflect experimental knowledge at the prediction deadline.

| Method | None (NK, 307 queries) | Other aspects only (LK, 340) | Same aspect (PK, 352) |
| --- | ---: | ---: | ---: |
| **ProtLoom** | **0.514 / 0.543** | **0.504 / 0.517** | **0.185 / 0.221** |
| ProtLoom without annotation votes | 0.514 / 0.543 | 0.500 / 0.540 | 0.171 / 0.196 |
| ProtT5 10-NN | 0.443 / 0.411 | 0.477 / 0.443 | 0.143 / 0.140 |
| ProtT5 MLP | 0.548 / 0.573 | 0.521 / 0.550 | 0.174 / 0.195 |
| ProteInfer | 0.461 / 0.416 | 0.489 / 0.456 | 0.172 / 0.165 |
| ESM–GRU submission | 0.517 / 0.529 | 0.491 / 0.519 | 0.215 / 0.214 |
| INGA predictions | 0.478 / 0.390 | 0.492 / 0.424 | 0.165 / 0.151 |
| CAFA5 BLAST | 0.423 / 0.351 | 0.419 / 0.351 | 0.135 / 0.115 |

ProtLoom and the first three controls used the same local reference.
We ran ProteInfer with its published weights and rescored archived predictions
for ESM–GRU, INGA and BLAST. Missing predictions remain in the evaluation.
Training overlap cannot be ruled out for external methods. The
[full report](benchmarks/comparison) includes results by species and GO
aspect, coverage, SPROF-GO and additional controls.

### What prior annotations contribute

For the **208 proteins with no experimental annotations**, the ProtT5 MLP
ranked new terms highest on average. ProtLoom exceeded 10-NN by 0.133 MAP
and trailed the MLP by 0.029. Only sequence evidence was available to
ProtLoom in this group. The MLP also led when only other aspects were
annotated. Both findings held across three training seeds and, for the
primary MLP run, in each of the four species.

**Annotation transfer helped when the target aspect already had evidence.**
Adding the annotation vote increased MAP by 0.025, with the largest observed
gain in biological process (+0.040). When prior terms belonged only to
other aspects, the same vote reduced MAP by 0.023. The largest drop was
in molecular function (−0.076).

![Paired MAP differences between ProtLoom and the sequence-only or supervised controls, with multiplicity-adjusted bootstrap intervals.](benchmarks/comparison/effects.svg)

The figure shows ProtLoom minus each control. Intervals use 5,000 paired
protein bootstrap samples and a Bonferroni correction for 11 MAP comparisons.
ProtLoom had higher MAP than ProteInfer and 10-NN in all three groups,
with adjusted intervals above zero. With same-aspect knowledge, ProtLoom's
MAP advantage over the MLP was uncertain (+0.026, adjusted interval −0.003
to +0.059). ESM–GRU achieved the highest Fmax in that group (0.215).

This retrospective comparison reuses the [TabICL study's test proteins](benchmarks/ablation).
That study excluded each query individually and measured the computational
cost of tabular inference. The present comparison applies a stricter shared
reference exclusion. Neither study establishes prospective performance
on unseen protein families.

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
