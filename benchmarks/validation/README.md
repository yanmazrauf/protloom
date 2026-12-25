# Temporal validation with protein families held out

This historical comparison used the [TabICLv2 implementation at 1efa384](https://github.com/yanmazrauf/protloom/tree/1efa384fc99fb1756e9260c7b0c8b1864ee8b45e).
Use that revision for reproduction. See the [current comparison](../ablation)
for the deployed method.


We tested whether ProtLoom can rank additional functions when closely related
proteins and proteins with matching Pfam families are absent from its reference.
This study uses archived GOA releases. The [CAFA5 comparison](../cafa5) uses
a different target set, ontology and scoring protocol. Scores should be compared
within each study.

## Results

Across 288 protein–aspect pairs, the 259 targets acquired 1,851 new
protein–term pairs after propagation. Both implementations returned a
ranking for every query. Each cell reports Fmax / MAP.

| Method | MF | BP | CC |
| --- | ---: | ---: | ---: |
| ProtLoom | 0.446 / 0.463 | 0.195 / 0.162 | 0.251 / 0.284 |
| Previous ProtLoom | 0.339 / 0.398 | 0.163 / 0.152 | 0.238 / 0.253 |
| ProtT5 10-NN | 0.309 / 0.344 | 0.142 / 0.127 | 0.194 / 0.183 |
| ProtT5 MLP | 0.363 / 0.384 | 0.152 / 0.140 | 0.262 / 0.317 |
| ProteInfer | 0.199 / 0.217 | 0.161 / 0.142 | 0.314 / 0.329 |

### Paired differences from the previous implementation

| Aspect | Δ Fmax [99.17% CI] | Δ MAP [99.17% CI] | New terms scored, previous → current |
| --- | ---: | ---: | ---: |
| MF | +0.107 [+0.025, +0.191] | +0.065 [+0.008, +0.137] | 81.5% → 87.5% |
| BP | +0.032 [−0.002, +0.065] | +0.011 [−0.008, +0.028] | 60.4% → 83.2% |
| CC | +0.014 [−0.056, +0.088] | +0.031 [−0.018, +0.097] | 85.5% → 91.6% |

MF improved on both measures after adjustment. The estimates for BP and
CC favor the current method, with uncertainty spanning zero. BP showed
the largest expansion in coverage of new terms. On CC, both neural
comparators ranked new terms higher on average.

### Coverage and ranking

On the [development holdout](https://github.com/yanmazrauf/protloom/tree/806a83f482bcc921f291a12336989a334bd1fafb/benchmarks/validation),
the earlier method assigned a positive score to 744 of 1,333 new BP
associations and 243 of 290 CC associations. BP therefore had more room
to improve by retrieving additional terms. The revised method uses
[separate similarities for different evidence sources](https://pmc.ncbi.nlm.nih.gov/articles/PMC3584913/)
and [information-weighted overlap](https://doi.org/10.1186/1471-2105-9-S5-S4)
to exploit prior annotations beyond sequence similarity.

We repeated the ranking analysis on the new holdout after setting scores
outside a fixed list to zero. All new terms remained in the denominator.
The [score table](scores.csv) reports both restrictions as
`map_on_previous_terms` and `map_on_current_terms`.

- **BP.** Restricting the new method to terms scored by the previous method
  reduced MAP from 0.162 to 0.159. The previous method scored 0.152.
  Many newly reachable terms therefore contributed little at high ranks.
- **CC.** On the current method's terms, MLP and ProteInfer achieved MAP
  of 0.318 and 0.338 against ProtLoom's 0.284. The gap persisted even with
  the same candidate restriction. A larger term list alone is unlikely to
  resolve the ranking deficit.

These are post hoc diagnostics. Restriction can remove both false positives
and true positives. It does not isolate the causal effect of retrieval.

### Which scores help?

| Method | MF | BP | CC |
| --- | ---: | ---: | ---: |
| Without TabICLv2 score | 0.482 / 0.480 | 0.192 / 0.171 | 0.267 / 0.290 |
| Without annotation vote | 0.378 / 0.424 | 0.179 / 0.150 | 0.246 / 0.251 |
| Without sequence vote | 0.414 / 0.475 | 0.208 / 0.156 | 0.221 / 0.289 |
| TabICLv2 score alone | 0.283 / 0.375 | 0.177 / 0.124 | 0.207 / 0.216 |

These exploratory comparisons recombine the component scores before
evaluation. Removing a vote leaves the corresponding features in the
tabular model. Removing the tabular score keeps the same eligibility
filters. Component scores use the API's six-decimal precision.

Removing the annotation vote reduced MAP by 0.039, 0.012 and 0.033 in
MF, BP and CC. Removing the tabular score increased MAP by 0.017, 0.009
and 0.005. Only the MF increase had a pointwise 95% interval excluding
zero. A standalone transfer system would need a separate runtime test
and independent evaluation, particularly on queries without annotations.

### CPU inference time

| Aspect | Previous median (s) | Current median (s) | Current 95th percentile (s) |
| --- | ---: | ---: | ---: |
| MF | 16.86 | 4.16 | 4.49 |
| BP | 18.79 | 4.76 | 5.27 |
| CC | 17.32 | 4.04 | 4.48 |
| All | 17.49 | 4.24 | 5.13 |

We timed one call to `Engine.predict` per target and aspect in the same
order on one machine, running the earlier revision first. Both runs
used five CPU threads. Elapsed time includes retrieval, context selection,
scoring and evidence assembly. It excludes model loading, embedding,
snapshot construction and network latency. The ratio of medians is 4.12.
These are single-run local measurements. They do not estimate cloud charges
or isolate the effect of each optimization.

### Stricter subset

The same rankings were evaluated on 116 targets with recorded domains
absent from prior evaluation proteins (49 MF, 37 BP and 39 CC queries).

| Method | MF | BP | CC |
| --- | ---: | ---: | ---: |
| ProtLoom | 0.550 / 0.543 | 0.233 / 0.209 | 0.315 / 0.345 |
| Previous ProtLoom | 0.385 / 0.445 | 0.200 / 0.201 | 0.282 / 0.296 |
| ProtT5 10-NN | 0.335 / 0.392 | 0.196 / 0.175 | 0.228 / 0.201 |
| ProtT5 MLP | 0.396 / 0.423 | 0.198 / 0.180 | 0.292 / 0.347 |
| ProteInfer | 0.233 / 0.246 | 0.209 / 0.183 | 0.299 / 0.363 |
| Without TabICLv2 score | 0.563 / 0.549 | 0.240 / 0.218 | 0.321 / 0.349 |
| Without annotation vote | 0.446 / 0.490 | 0.206 / 0.194 | 0.258 / 0.292 |
| Without sequence vote | 0.519 / 0.593 | 0.248 / 0.193 | 0.289 / 0.342 |
| TabICLv2 score alone | 0.390 / 0.441 | 0.195 / 0.146 | 0.299 / 0.269 |

The direction of the changes from the previous implementation persisted
across all six estimates. The CC comparison with ProteInfer changed with
the subset and metric. The smaller subset offers a sensitivity analysis
of the same experiment.

[Scores and reach](scores.csv) · [Paired differences](contrasts.csv) ·
[Per-target AP and times](targets.csv) · [Input checksums](manifest.json)

## Study population

We used [Swiss-Prot 2026_02](https://www.uniprot.org/release-notes/2026-06-10-release)
sequences and Pfam assignments released on 10 June 2026. The GO graph is
dated 26 July. We restricted the population to reviewed proteins with
experimental annotations in both the 28 July and 11 October GOA releases.
The October annotations supplied the reference and each query's visible
terms. We evaluated only aspects with prior experimental evidence.

Targets gained experimental terms dated 12 October through 2 December
in the [December GOA release](https://www.ebi.ac.uk/GOA/downloads).
We propagated these terms through the frozen ontology and removed roots
and anything implied by either earlier release. Dates describe curation.
The underlying experiments may predate the cutoff.

| Organism | Proteins | MF | BP | CC | Stricter subset |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human | 106 | 27 | 31 | 55 | 51 |
| Budding yeast | 53 | 41 | 3 | 10 | 33 |
| Mouse | 38 | 11 | 31 | 6 | 12 |
| *Arabidopsis thaliana* | 30 | 7 | 9 | 21 | 10 |
| Fruit fly | 16 | 5 | 11 | 3 | 6 |
| Rat | 6 | 4 | 2 | 0 | 0 |
| *Caenorhabditis elegans* | 3 | 1 | 2 | 0 | 2 |
| *Dictyostelium discoideum* | 3 | 0 | 3 | 1 | 0 |
| Zebrafish | 3 | 0 | 3 | 0 | 2 |
| Cattle | 1 | 0 | 1 | 0 | 0 |
| **Total** | **259** | **96** | **96** | **96** | **116** |

The reference panel also included chicken, dog and pig. The pooled scores
weight each protein equally within an aspect. Species composition varies
substantially, precluding direct comparisons of difficulty across aspects.

## Separating targets and references

1. We excluded 1,411 earlier evaluation accessions. For the remaining 551
   candidates, [DIAMOND](https://doi.org/10.1038/s41592-021-01101-x) 2.2.9
   searched the protein pool and prior targets in very sensitive mode.
   The screen blocked exact matches and alignments with at least 30%
   identity, at least 70% coverage of both sequences and E ≤ 0.001.
2. Within each aspect we visited taxa in numeric order, taking one eligible
   accession at a time in descending seeded SHA-256 order until reaching 96.
   We skipped sequences matching earlier targets or another selected protein.
   Removing targets and matches left 60,063 of 61,855 reference proteins.
3. We excluded references sharing a recorded Pfam family with any target.
   Of 43,732 remaining proteins, 43,646 met the 4,000-residue limit.
   These exclusions preceded reference statistics and MLP training.
4. The stricter subset requires a recorded Pfam family and no shared
   family with any earlier evaluation target. Seven test proteins had
   no assignment. Remote homologs and incomplete family records remain
   possible. The December release also appeared in a [development
   study](../temporal) on different proteins. The holdout separates
   accessions and reference dates but uses retrospective data.

## Methods and uncertainty

- **ProtLoom** uses the [current method](../../docs/method.md) with prior
  experimental annotations. Live lookups and optional evidence are disabled.
  The previous implementation used eight estimators, 512 context examples
  and an equal blend of the tabular score and 10-neighbor transfer.
- **10-NN** transfers terms by positive cosine weight from the ten closest
  ProtT5 vectors on the same reference.
- **ProtT5 MLP** uses a 512-unit hidden layer, layer normalization, ReLU
  and dropout (0.3). For each aspect, we standardized vectors of annotated
  reference proteins and fitted all supported terms using propagated labels.
  The training counts were 31,551 for MF, 31,069 for BP and 33,179 for CC.
  We initialized the output bias from smoothed training prevalence and minimized
  binary cross-entropy with AdamW for 20 epochs (learning rate 0.001, batch
  size 256, seed 0).
- **[ProteInfer](https://elifesciences.org/articles/80942)** uses the published
  GO convolutional network 13703706 on full sequences. Its training data
  may include related proteins or the targets. Both neural comparisons use
  sequence alone at inference. The methods differ in access to prior knowledge.

We reused later UniProt vectors only for identical archived accessions and
sequences. We encoded 12 other sequences locally with the pinned ProtT5
checkpoint in half precision. Protein sequences and GO outcomes were
separated by date. Model pretraining has its own provenance.

All methods use the same ontology. Ancestors inherit maximum descendant
scores. Known terms and roots are then removed. [Fmax](../metrics.py) uses
thresholds 0.001 through 0.999 in steps of 0.001. Precision averages over
covered proteins and recall over all targets. MAP averages protein-level
average precision, grouping ties and retaining unscored positives in the
denominator. Coverage counts targets with a score of at least 0.001.
Reach counts the fraction of new protein–term pairs with a positive score.
Unrecorded functions can be real positives.

We resampled groups of proteins linked by shared Pfam domains within each
aspect 5,000 times, treating unassigned proteins as singletons. Each paired
draw reused the same groups across methods and reselected Fmax thresholds.
The six primary contrasts against the earlier implementation (three aspects
and two metrics) use Bonferroni-adjusted 99.17% percentile intervals.
Other intervals are exploratory and pointwise at 95%.

## Reproduction

Run from the repository root with Python 3.12. Use the [model setup](../../docs/runbook.md#local-prediction-setup)
and the [temporal study inputs](../temporal#reproduction) for the UniProt
vector cache, matching FASTA, GO graph and taxonomy. Compare source checksums
with the [manifest](manifest.json). Use clean `data/refresh` and `results/refresh` directories.

- Extract `uniprot_sprot.fasta.gz` and `uniprot_sprot.dat.gz` from
  [UniProt’s June archive](https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-2026_02/knowledgebase/uniprot_sprot-only2026_02.tar.gz)
  to `data/validation/history/`. Rename the FASTA file to `proteins.fasta.gz`.
- From the [GOA archive](https://ftp.ebi.ac.uk/pub/databases/GO/goa/old/),
  save `SPECIES/goa_species.gaf.RELEASE.gz` as `species-before.gaf.gz`
  and `species-after.gaf.gz` under `history/`. Use the July and October releases below.
  Store the 2 December files under `data/temporal/sources/` for human, mouse,
  rat and yeast and `data/validation/sources/` for other species. Name each
  file `species-after.gaf.gz`. Check the generation date and SHA-256 because
  the latest GOA release changes.
- Put [DIAMOND 2.2.9](https://github.com/bbuchfink/diamond/releases/tag/v2.2.9)
  on the executable path. Save the [ProteInfer GO model](https://storage.googleapis.com/brain-genomics-public/research/proteins/proteinfer/models/zipped_models/noxpd2_cnn_swissprot_go_random_swiss-cnn_for_swissprot_go_random-13703706.tar.gz)
  as `data/validation/proteinfer.tar.gz`. Its checksum is verified before extraction.

| GOA directory names | July | October |
| --- | ---: | ---: |
| human | 238 | 247 |
| mouse, rat | 224 | 233 |
| arabidopsis, zebrafish | 211 | 220 |
| chicken | 208 | 217 |
| cow | 201 | 210 |
| dog | 138 | 147 |
| dicty, fly, pig, worm, yeast | 139 | 148 |

Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 5.
Run each step sequentially. The previous engine uses the same prediction
harness with its own source tree first on the module path.

```sh
uv sync --frozen --extra model
uv run --no-sync python -m benchmarks.validation.cohort
git archive -o data/refresh/base.zip 806a83f482bcc921f291a12336989a334bd1fafb src/protloom research
uv run --no-sync python -m zipfile -e data/refresh/base.zip data/refresh/base
PYTHONPATH=data/refresh/base/src:data/refresh/base uv run --no-sync python -m benchmarks.validation.predict --output results/refresh/previous
uv run --no-sync python -m benchmarks.validation.predict
uv run --no-sync python -m benchmarks.validation.mlp
uv run --isolated --no-project --python 3.12 --with tensorflow==2.20.0 python benchmarks/validation/proteinfer.py
uv run --no-sync python -m benchmarks.validation.report
```

The archive command requires the referenced commit in local Git history.
The prediction step resumes only with matching input hashes. The report
checks the two method fingerprints and input identity, recomputes family
exclusions and checks 10-NN scores across revisions.
