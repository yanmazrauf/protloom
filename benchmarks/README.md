# Evaluation of the deployed Swiss-Prot models

[Rankings and uncertainty](results/scores.csv) · [Query-level results](results/queries.csv) · [Runtime](results/runtime.csv) · [Input checksums](sources.json)

We evaluated the [frozen model bundle](../deployment/model-manifest.json)
using the weights, vocabulary, transfer rule and ontology from the hosted
service. We made no changes to the model or its 75% neural weight during
evaluation. The [original weight selection](https://github.com/yanmazrauf/protloom/tree/00dcddc97851a96fd7f9acdeb23b889f16a6885e/benchmarks/fusion)
used a separate historical reference.

## Two observation windows

The reference was assembled on 3 December 2026. Its most recent annotation
is dated 1 December for *Saccharomyces cerevisiae* and 28 April for all
other species. The GO graph is from the 5 August release. The sequence
and embedding collection is UniProtKB/Swiss-Prot 2026_04, released on
4 November. The classifiers were fitted on 27 December.

| Panel | Baseline | Follow-up | Eligible observations |
| --- | --- | --- | --- |
| [EBI GOA](https://www.ebi.ac.uk/GOA/downloads) | 28 July | 2 December | Annotations dated 6 August through 1 December, after the graph release and the last training labels for these species |
| [PomBase](https://www.pombase.org/data/releases/) | 1 December | 29 December | Annotations dated 4–29 December, after the entire reference was assembled |

We screened 12 GOA species. Eleven contributed qualifying queries,
including humans and mice. No Dictyostelium query survived the filters. It is retrospective. The embedding collection and the
yeast training labels overlap this observation window. We excluded
*S. cerevisiae* from both panels. PomBase covers *Schizosaccharomyces
pombe*, a different yeast. Only six biological process queries remained
in that panel. Their labels predate model fitting. Neither panel estimates
prospective accuracy after deployment. The last eligible PomBase
annotation is dated 10 December.

## Eligibility and label masking

1. Match a canonical accession and taxon to a stored vector. For PomBase
   use its [UniProt mapping](https://www.pombase.org/data/names_and_identifiers/PomBase2UniProt.tsv)
   and allow species 4896 to match reference strain 284812. Exclude
   sequences with multiple vector rows and [7,791 accessions](excluded.txt)
   from previous target and exclusion lists. The lists come from the
   [study archive](https://github.com/yanmazrauf/protloom/tree/00dcddc97851a96fd7f9acdeb23b889f16a6885e/benchmarks).
2. Retain positive [experimental annotations](../src/protloom/ontology.py)
   with a valid aspect and a term resolvable in the frozen ontology.
   Use [GAF field 14](https://geneontology.org/docs/go-annotation-file-gaf-format-2.1/)
   as the annotation date. It can reflect curation of older publications.
3. Combine baseline experimental terms with the snapshot positives and
   any backdated terms in the follow-up file. Propagate over `is_a` and
   `part_of`, excluding GO roots. Subtract this prior closure from the
   follow-up closure. Retain every protein–aspect pair with a remaining
   positive, including terms outside the model vocabulary.
4. Classify each pair as **NK** if there was no experimental knowledge,
   **LK** if only other aspects were annotated or **PK** if the target
   aspect was annotated. A protein can contribute more than one pair.
   These categories describe prior experimental evidence across the
   checked sources. They make no claim about all databases or evidence codes.
5. Give the predictors only the original service inputs. Apply the same
   prior-term mask to all methods at evaluation time. The query table
   records both knowledge states. The `service_r20` column also measures
   recall before removing terms known only to external sources.

The GOA panel contains 438 queries. Of these, 308 have no experimental
labels in the service snapshot. Only 115 also lack experimental labels
in the baseline sources. The other 193 have prior experimental knowledge
not visible to the service.

The study holds out new associations and earlier study targets. Reference
homologs can remain. The service excludes the query sequence from retrieval
and selects an MLP that did not train on it for the requested aspect.
Pretraining overlap and the training history of the external model remain
sources of uncertainty.

## Comparators and statistics

- **ProtLoom** uses the production engine with the output limit removed
  for evaluation. We also run transfer alone and the same routed MLP
  alone. Both use the service’s support, taxon and negative-assertion filters.
  The standalone neural baselines use their full mapped output vocabulary.
  DIAMOND requires an alignment hit. All methods share the evaluation mask.
- **[ProteInfer](https://pmc.ncbi.nlm.nih.gov/articles/PMC10063232/)** uses the
  published Swiss-Prot GO CNN 13703706 on full sequences. Canonicalize
  its outputs and propagate the maximum score to GO ancestors.
- **[DIAMOND](https://doi.org/10.1038/s41592-021-01101-x)** searches 45,620
  experimentally annotated references with version 2.2.9, sensitive mode,
  E ≤ 0.001 and no hit cap. Remove self hits and keep the best bit score
  per subject. Each term receives the fraction of total bit score carried
  by subjects annotated with it among hits labeled in that aspect.

The primary endpoint is mean average precision (MAP) across eligible
protein–aspect pairs. Equal scores enter precision together. Unreturned
positives receive zero credit. Recall at 20 uses GO identifiers to break
ties. Coverage is the fraction of queries with a positive score after
masking. For Fmax we scan thresholds 0.001 through 0.999 by 0.001,
average precision over covered queries and recall over all queries,
then average the aspect-specific maxima equally. This is an evaluation
statistic, not a production decision threshold.

We bootstrap 5,000 paired samples of GOA proteins with replacement
(seed 0), keeping each protein’s queries together. The reported differences
are ProtLoom MAP minus comparator MAP. We report 98.75% percentile
intervals with a Bonferroni correction for four comparisons. These
intervals condition on fitted weights and do not capture dependence
between homologs or shared studies. Subgroups, single species and the
PMID-only sensitivity analysis are descriptive. No thresholds or weights
were selected on this cohort. Incomplete curation can penalize correct
predictions that have not yet been recorded.

## Computing cost

We ran each method separately on the same AMD Ryzen 5 4600H CPU with
three numerical threads, in accession order. The timing covers scoring
all eligible aspects for each protein, including reference retrieval
and evidence assembly for the two transfer methods. Timing includes
lazy classifier loading, alignment and vote aggregation for DIAMOND,
and sequence encoding, CNN inference and GO projection for ProteInfer.
DIAMOND searches all sequences in a batch. The other methods score one
protein at a time. We divide elapsed scoring time by 360 proteins.

The [training manifest](../deployment/model-manifest.json) records 95.9 s
summed across 18 training and export steps on an NVIDIA L4. The resulting
files occupy 295.1 MiB. These offline costs are separate from CPU inference.

The comparison excludes installation, dataset preparation, standalone
index construction, process startup, network calls and metric computation.
ProtT5 methods use stored vectors. These single-run measurements describe
local throughput, not request latency, training cost or a Modal invoice.

## Reproduction

Use Python 3.12 and the repository lockfile. All large files stay under
`data/prospective/`. Exact inference requires the original Swiss-Prot
snapshot and weights on the owner’s Modal volume. The repository includes
checksums, per-query scores and outcome terms for public inspection.
Retraining can change the weights.

- Copy `snapshots/swissprot-2026-04/` and the corresponding
  `models/fusion/swissprot-2026-04/<manifest_sha256>/` from the volume.
- Place the [July GOA archives](https://ftp.ebi.ac.uk/pub/databases/GO/goa/old/)
  and [December GOA files](https://ftp.ebi.ac.uk/pub/databases/GO/goa/) in
  `gaf/`. Use the local names in [sources.json](sources.json). Each
  `<organism>.gaf.gz` is the December `goa_<organism>.gaf.gz`. For later
  reproductions use the archived version matching the checksum.
- In the same directory save [baseline](https://www.pombase.org/data/releases/pombase-2026-12-01/pombase-2026-12-01.gaf.gz),
  [follow-up](https://www.pombase.org/data/annotations/Gene_ontology/gene_association.pombase.gz)
  and [mapping](https://www.pombase.org/data/names_and_identifiers/PomBase2UniProt.tsv)
  as `pom0.gz`, `pom.gz` and `pom.tsv`. The upstream daily files change.
  Preserve the original copies with the snapshot.
- Install [DIAMOND 2.2.9](https://github.com/bbuchfink/diamond/releases/tag/v2.2.9)
  on the executable path and save the [ProteInfer checkpoint](https://storage.googleapis.com/brain-genomics-public/research/proteins/proteinfer/models/zipped_models/noxpd2_cnn_swissprot_go_random_swiss-cnn_for_swissprot_go_random-13703706.tar.gz)
  as `data/prospective/proteinfer.tar.gz`.

```bash
uv sync --frozen
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
uv run --frozen python -m benchmarks.cohort
uv run --isolated --no-project --python 3.12 --with tensorflow==2.20.0 python benchmarks/proteinfer.py
for method in proteinfer diamond mlp protloom transfer
do
    uv run --frozen python -m benchmarks.predict "$method" || exit 1
done
uv run --frozen python -m benchmarks.report
uv run --frozen pytest tests/test_evaluation.py tests/test_benchmark_metrics.py
```
