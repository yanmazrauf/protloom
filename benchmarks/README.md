# Evaluation of Swiss-Prot function predictions

[Rankings and uncertainty](results/scores.csv) · [Query-level results](results/queries.csv) · [Runtime](results/runtime.csv) · [Input checksums](sources.json)

We kept the [Swiss-Prot classifiers](../deployment/model-manifest.json),
the 75% neural weight for unannotated aspects and the 128-neighbor
limit fixed. The [preceding version](https://github.com/yanmazrauf/protloom/tree/e33449bdf1750a37569b4b3234051940730415b7)
weighted annotation neighbors by simGIC. The current version raises that
similarity to the fourth power before normalizing. This changes how much
each annotation neighbor contributes. Sequence votes, candidate eligibility
and MLP routing are unchanged.

We examined the dated GOA panel and the preceding masked panel during
development. We explored different sequence temperatures, score fusion
rules and powers of the annotation similarity (1, 2, 4, 8). We retained
the existing sequence temperature and chose the fourth power to improve
remote recovery while preserving performance on closer masked matches.
These development comparisons informed the rule. The separate
[masked test](results/masked.csv) uses previously unscreened accessions
and tests the fixed rule against its predecessor.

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

We tested partial knowledge separately. Order unique sequences outside
the dated panels and earlier target lists by the SHA-256 digest of each
accession. Require at least two nonredundant experimental terms in the
same aspect. Skip the first 2,048 eligible proteins screened during
development and take the next 4,096. Hide one eligible term per protein
using the smallest digest of accession followed by term ID. Retain the
other terms and check that none implies the hidden one. Targets include
the hidden term and its ancestors minus roots and the remaining known
closure.

The new screen found 194 remote, 2,417 closer and 923 partial matches
and 562 proteins without a hit. We selected the first 192 proteins per
qualifying stratum in the same hash order. Both releases exclude the
query from retrieval and counts. Neither runs the MLP in a partially
annotated aspect. This test isolates the revised vote on the same
reference. It measures recovery of masked annotations rather than future
discoveries. The task and sampling fractions differ from the dated panels.

## Comparators and statistics

- **ProtLoom** runs without an output limit. The previous release is
  evaluated from its Git commit. Both releases and transfer
  alone use support, taxon and negative-assertion filters. Transfer alone
  uses the current retrieval rule and skips the MLP everywhere.
  `supported_targets` counts the target terms in ProtLoom’s full eligible
  output, before applying the top-20 cutoff.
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
The current and previous versions and transfer were timed again on the
same cohort. The standalone MLP, ProteInfer and DIAMOND entries reuse
unchanged scores and timings from the prior evaluation on these inputs.
The worker now caches distinct positive GO terms and evidence codes
per annotated vector row. The first request builds this in-memory lookup.
This trades resident memory for fewer database scans on later requests.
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
base=data/prospective/e334
mkdir -p "$base"
git archive e33449bdf1750a37569b4b3234051940730415b7 src | tar -x -C "$base"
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
