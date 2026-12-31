# Evaluation of Swiss-Prot function predictions

[Rankings and uncertainty](results/scores.csv) · [Query-level results](results/queries.csv) · [Runtime](results/runtime.csv) · [Input checksums](sources.json)

The [Swiss-Prot weights](../deployment/model-manifest.json) and
[original mixing weight](https://github.com/yanmazrauf/protloom/tree/00dcddc97851a96fd7f9acdeb23b889f16a6885e/benchmarks/fusion)
were fixed. We used earlier GOA results to decide when to skip the MLP
and to change neighbor selection for partially annotated proteins.
The main GOA comparison therefore describes development performance.
We evaluated the rule separately on [hidden annotations](results/masked.csv).
The [previous implementation](https://github.com/yanmazrauf/protloom/tree/e81a30d38df74ee219d92e5d74ea5c7ed6c880c6)
runs directly from Git history. No second production mode is required.

## Dated panels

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
including humans and mice. No Dictyostelium query survived the filters.
The analysis is retrospective. The embedding collection and the
yeast training labels overlap this observation window. We excluded
*S. cerevisiae* from all panels. PomBase covers *Schizosaccharomyces
pombe*, a different yeast. Only six biological process queries remained
in that panel. Their labels predate model fitting. These data cannot estimate
prospective accuracy after deployment. The last eligible PomBase
annotation is dated 10 December.

For an additional species check, we screened 47 [GOEX](https://ftp.ebi.ac.uk/pub/contrib/goa/goex/releases/)
organism files from 27 July and 1 December under the same date limits as
GOA. Seven *Xenopus laevis* proteins and one tomato protein passed.
All eight lack snapshot labels, so this panel cannot test the change for
annotated aspects.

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

We excluded earlier study targets and held out new associations. Reference
homologs can remain. The service excludes the query sequence from retrieval
and, when needed, selects an MLP trained without that sequence.
Pretraining overlap and the training history of the external model remain
sources of uncertainty.

## Sequence similarity and hidden annotations

We used a separate [DIAMOND search](https://github.com/bbuchfink/diamond/wiki/3.-Command-line-options)
in very-sensitive mode against the same 45,620 annotated proteins, with
E ≤ 0.001 and no hit cap. Exclude self hits. Retain alignments covering
at least 70% of **both** sequences, then take the largest reported percent
identity. We use **remote** for values below 30% and **close** otherwise.
A significant match covering too little of either sequence is **partial**
if there is no qualifying alignment. **No hit** means no significant
nonself alignment. The latter two groups remain separate. These are
operational sequence strata. Short conserved domains and remote relatives
in the reference can remain. This design does not hold out whole families.

We tested partial knowledge separately. From unique sequences outside
the dated panels and earlier target lists, select the first 2,048 proteins
in SHA-256 accession order with at least two nonredundant experimental
terms in one aspect. Hide one such term per protein by taking the smallest
SHA-256 digest of accession followed by term ID. Retain the other terms
and check that none implies the hidden one. The targets are the hidden
term and its ancestors minus roots and the remaining known closure.

Of these 2,048 proteins, 96 were remote, 1,250 close, 442 partial and 260
had no hit. Use up to 128 proteins per qualifying stratum in the same
hash order. Both implementations exclude the query from neighbor searches
and statistics. The previous classifier omits its sequence fold.
This comparison measures recovery of masked knowledge in the frozen
reference. Its sampling proportions and targets differ from the dated
panels. We report the two strata separately.

## Comparators and statistics

- **ProtLoom** runs without an output limit. The previous release always
  used neural reranking and searched the full sequence index before
  filtering for evidence in known aspects. Both releases and transfer
  alone use support, taxon and negative-assertion filters. Transfer alone
  uses the current retrieval rule and skips the MLP everywhere.
- **MLP alone** uses the full mapped output vocabulary and selects a
  classifier trained without the query sequence. All methods share the
  same evaluation mask.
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
are ProtLoom MAP minus comparator MAP. We report 99% percentile
intervals with a Bonferroni correction for five comparisons within each
reported group. For the two masked comparisons we use the same
procedure with 97.5% intervals within each metric. All intervals
condition on fitted weights and do not capture dependence
between homologs or shared studies. Subgroups, single species and the
PMID-only sensitivity analysis are descriptive. Incomplete curation
can penalize correct predictions that have not yet been recorded.

## Computing cost

We ran each method separately on the same AMD Ryzen 5 4600H CPU with
three numerical threads, in accession order. The timing covers scoring
all eligible aspects for each protein, including reference retrieval
and evidence assembly for methods that return supporting proteins. Timing includes
lazy classifier loading, alignment and vote aggregation for DIAMOND,
and sequence encoding, CNN inference and GO projection for ProteInfer.
DIAMOND searches all sequences in a batch. The other methods score one
protein at a time. We divide elapsed scoring time by 368 proteins.

The [training manifest](../deployment/model-manifest.json) records 95.9 s
summed across 18 training and export steps on an NVIDIA L4. The resulting
files occupy 295.1 MiB. These offline costs are separate from CPU inference.

The comparison excludes installation, dataset preparation, offline
index construction, process startup, network calls and metric computation.
ProtT5 methods use stored vectors. Lazy in-process index builds are timed.
The separate similarity search and masking study are outside the timing.
These single runs measure local throughput. Costs on a hosted service
will also depend on startup, concurrency and resource allocation.

## Checking the masked comparison without model files

From the repository root, the following command prints group size,
metric, previous mean, current mean, paired difference and interval.

```bash
uv run --frozen python -c 'import csv; from benchmarks.masking import summarize; summarize(list(csv.DictReader(open("benchmarks/results/masked.csv"))))'
```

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
- Download each [GOEX release](https://ftp.ebi.ac.uk/pub/contrib/goa/goex/releases/)
  file from `<date>/uniprot-centric/gaf/<species>-uniprot.gaf.gz`
  as `gaf/<species>-<date>.gz`. The species codes are listed in
  [cohort.py](cohort.py).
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
# Extract only the prior Python package. Both runs use the current evaluation code.
base=data/prospective/base
mkdir -p "$base"
git archive e81a30d38df74ee219d92e5d74ea5c7ed6c880c6 src | tar -x -C "$base"
PYTHONPATH="$base/src" uv run --frozen python -m benchmarks.predict protloom
mv data/prospective/{protloom,previous}.json
for method in protloom transfer mlp diamond proteinfer
do
    uv run --frozen python -m benchmarks.predict "$method" || exit 1
done
uv run --frozen python -m benchmarks.similarity
uv run --frozen python -m benchmarks.masking prepare
PYTHONPATH="$base/src" uv run --frozen python -m benchmarks.masking previous
uv run --frozen python -m benchmarks.masking protloom
uv run --frozen python -m benchmarks.report
uv run --frozen pytest tests/test_evaluation.py tests/test_benchmark_metrics.py
```
