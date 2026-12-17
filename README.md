# ProtLoom

ProtLoom ranks [Gene Ontology (GO)](https://geneontology.org/) terms that may be
missing from a protein's annotations. It uses the protein's sequence and known
functions to select examples for a pretrained tabular model. Each prediction
includes supporting evidence and the reference data version.

[Method](docs/method.md) · [Results and reproduction](benchmarks/temporal) ·
[Local demo](docs/runbook.md#local-demo) · [Hosted service](docs/runbook.md#public-access)

## Method

![ProtLoom retrieves candidate terms, selects reference examples, constructs matching feature tables and scores the candidates with TabICLv2.](docs/protloom-architecture.svg)

For each protein and GO aspect, ProtLoom retrieves up to 128 candidate terms
from ProtT5 sequence neighbors, term prototypes and annotation patterns.
It removes terms implied by existing annotations.

The model receives up to 512 reference protein–term pairs. The balance of
examples depends on sequence similarity and how much is known about the query.
ProtLoom hides the target annotation of each example and computes the same
75 features for examples and candidates. Eight TabICLv2 estimators score the
candidates with frozen weights. Scores indicate relative priority and are
uncalibrated.

## Evaluation

We asked whether ProtLoom could recover newly recorded experimental annotations
for proteins with prior annotations in the same GO aspect. We froze the reference
on 4 November 2026 and evaluated additions through 2 December. The study included
**250 proteins** from human, mouse, rat and budding yeast. Some proteins
contributed to more than one aspect.

Each cell reports **Fmax / MAP**. Fmax measures precision and recall at the best
shared threshold for an aspect. Mean average precision (MAP) measures how well
each protein's new terms rank. Higher values are better for both metrics.

| GO aspect | Proteins | ProtLoom | ProtT5 10-NN | Term frequency |
| --- | ---: | ---: | ---: | ---: |
| Molecular function (MF) | 109 | 0.550 / 0.649 | 0.562 / 0.619 | 0.722 / 0.629 |
| Biological process (BP) | 85 | 0.126 / 0.134 | 0.126 / 0.119 | 0.069 / 0.046 |
| Cellular component (CC) | 80 | 0.313 / 0.323 | 0.286 / 0.292 | 0.202 / 0.180 |

ProtLoom had higher observed MAP than 10-NN in all three aspects. **The study
did not establish a consistent advantage.** All six paired 95% intervals
included zero. One publication contributed annotations for 65 of the 109 MF
targets, which made the MF results sensitive to the composition of the sample.

With precomputed embeddings, median CPU time per protein and aspect ranged from
19.7 to 36.0 seconds for ProtLoom and from 24 to 56 milliseconds for 10-NN.
The [study report](benchmarks/temporal) includes paired intervals, results by
organism, sensitivity analyses and commands to reproduce the tables.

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
