# Temporal validation with protein families held out

We tested whether ProtLoom can rank additional functions when closely related
proteins and proteins with matching Pfam families are absent from its reference.
This study uses archived GOA releases. The [CAFA5 comparison](../cafa5) uses
a different target set, ontology and scoring protocol. Scores should be compared
within each study.

## Results

The 230 protein–aspect pairs yielded 1,956 new protein–term pairs after
propagation. ProtLoom returned a ranking for every protein in each evaluated
aspect. Each cell gives Fmax / MAP. Higher values are better.

| Method | MF | BP | CC |
| --- | ---: | ---: | ---: |
| ProtLoom | 0.330 / 0.322 | 0.135 / 0.094 | 0.298 / 0.301 |
| Local ProtT5 10-NN | 0.261 / 0.276 | 0.114 / 0.069 | 0.272 / 0.245 |
| ProtT5 MLP | 0.302 / 0.319 | 0.137 / 0.115 | 0.342 / 0.370 |
| ProteInfer | 0.293 / 0.261 | 0.148 / 0.136 | 0.311 / 0.304 |

Against local 10-NN, all six observed differences were positive. The Fmax
intervals included zero after correction for three comparisons. The
secondary MAP intervals were above zero. Differences use unrounded values.

| Aspect | Targets | Pfam groups | New pairs | Δ Fmax [98.33% CI] | Δ MAP [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Molecular function (MF) | 75 | 64 | 333 | +0.069 [−0.008, +0.133] | +0.045 [+0.005, +0.086] |
| Biological process (BP) | 103 | 88 | 1,333 | +0.021 [−0.015, +0.062] | +0.025 [+0.009, +0.040] |
| Cellular component (CC) | 52 | 46 | 290 | +0.027 [−0.019, +0.081] | +0.056 [+0.023, +0.091] |

ProtLoom and the supervised MLP were close in MF (MAP difference +0.003, 95% CI −0.054 to +0.057).
In BP, ProteInfer led ProtLoom by 0.043 MAP (95% CI 0.003 to 0.085).
In CC, the MLP led by 0.070 MAP (95% CI 0.011 to 0.132). These comparisons
are exploratory. No Fmax difference between ProtLoom and either neural
control excluded zero at the pointwise 95% level in the full sample.

### Sensitivity to family overlap with earlier studies

We repeated scoring on 96 targets whose recorded Pfam families were also
absent from earlier evaluation targets. There were 36 MF, 53 BP and 28 CC
observations. The table again gives Fmax / MAP.

| Method | MF | BP | CC |
| --- | ---: | ---: | ---: |
| ProtLoom | 0.357 / 0.295 | 0.165 / 0.104 | 0.306 / 0.290 |
| Local ProtT5 10-NN | 0.251 / 0.216 | 0.144 / 0.088 | 0.301 / 0.274 |
| ProtT5 MLP | 0.335 / 0.327 | 0.149 / 0.123 | 0.392 / 0.409 |
| ProteInfer | 0.282 / 0.219 | 0.159 / 0.142 | 0.397 / 0.372 |

On these targets, the MF MAP difference against 10-NN was +0.079
(95% CI +0.026 to +0.145). The BP and CC differences were smaller and their
intervals included zero. In CC, the MLP led ProtLoom by 0.119 MAP. This
subset reuses the full study’s predictions, so it provides a sensitivity
analysis of the original comparison.

[All scores and coverage](scores.csv) · [Paired contrasts](contrasts.csv) ·
[Per-protein average precision](targets.csv) · [Input checksums](manifest.json)

## Study population

We used reviewed sequences and Pfam assignments from [Swiss-Prot 2026_02](https://www.uniprot.org/release-notes/2026-06-10-release),
released on 10 June 2026. The reference uses [GOA](https://www.ebi.ac.uk/GOA/downloads)
from 28 July and the GO graph dated 26 July in the 5 August archive.
We fixed 5 August as the cutoff. The outcome file was the 11 October release.

Within a GO aspect, each protein needed experimental evidence in July and
at least one new experimental term dated 6 August through 11 October.
We propagated labels in the frozen graph, removed roots and subtracted the
July closure. A change of date alone could not create a positive. Annotation
dates describe curation. The underlying experiments may be older.

| Organism | Distinct proteins | MF | BP | CC | Distinct proteins in stricter subset |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human | 62 | 35 | 28 | 13 | 29 |
| Budding yeast | 39 | 8 | 21 | 18 | 16 |
| Mouse | 26 | 9 | 18 | 6 | 13 |
| Rat | 18 | 9 | 9 | 3 | 11 |
| *Arabidopsis thaliana* | 15 | 7 | 3 | 9 | 8 |
| *Dictyostelium discoideum* | 10 | 0 | 10 | 0 | 4 |
| Fruit fly | 10 | 3 | 5 | 3 | 6 |
| Zebrafish | 8 | 0 | 8 | 0 | 6 |
| *Caenorhabditis elegans* | 4 | 3 | 1 | 0 | 2 |
| Cattle | 1 | 1 | 0 | 0 | 1 |
| **Total** | **193** | **75** | **103** | **52** | **96** |

Chicken, dog and pig contributed reference proteins but no eligible targets.
A protein can enter multiple aspects. We pool targets within each aspect.
The sparse groups do not support separate conclusions by species.

## Separating targets and references

1. We excluded 1,218 prior evaluation accessions. For the remaining 245
   candidates, [DIAMOND](https://doi.org/10.1038/s41592-021-01101-x) 2.2.9
   searched the protein pool and prior targets in very sensitive mode.
   We excluded exact matches and alignments with at least 30% identity,
   at least 70% coverage of both sequences and E ≤ 0.001. These thresholds
   define an operational screen. Remote homologs can still pass.
2. Within each aspect we visited taxa in numeric order, taking one eligible
   accession at a time in descending SHA-256 order. We skipped sequences
   matching earlier targets or another selected protein. The limit of 128
   per aspect was never reached. Removing the 193 targets and their matches
   left 60,845 of the original 61,875 experimentally annotated proteins.
3. We removed every reference protein sharing any of the 295 recorded Pfam
   families of the test proteins. Of the 47,013 remaining proteins, 46,897
   met the 4,000-residue limit. We built all reference statistics and trained
   the supervised control only after these exclusions. No query was truncated.
4. The **stricter subset** requires at least one Pfam assignment and no
   shared family with any prior evaluation target. It contains 96 proteins
   from the same test set. Three of the 193 proteins had no recorded Pfam
   assignment. Missing assignments do not demonstrate family novelty.

## Models and evaluation

| Method | Inputs and training |
| --- | --- |
| ProtLoom | The production score with eight TabICLv2 estimators, the archived sequence vector and prior experimental annotations. Live lookups and optional evidence were disabled. |
| Local 10-NN | Cosine-weighted transfer using the same ProtT5 vectors and filtered reference. This is the primary control. |
| ProtT5 MLP | A supervised classifier for each aspect. We fitted a 512-unit hidden layer with layer normalization, ReLU and dropout (0.3) on standardized vectors of reference proteins annotated in that aspect. |
| [ProteInfer](https://elifesciences.org/articles/80942) | The authors’ single pretrained GO convolutional network, checkpoint 13703706. We supplied full amino acid sequences. Its original training data may include related proteins or the targets themselves. |

The MLP used 33,931 MF, 33,450 BP and 35,391 CC training proteins.
It predicts all supported terms from propagated labels. We initialized
the output bias from smoothed training prevalence and minimized binary
cross-entropy for 20 epochs with AdamW, learning rate 0.001, batch size
256 and seed 0. The architecture and training schedule were fixed before
scoring. MLP and ProteInfer use sequence information alone during inference.
ProtLoom can also condition on known terms, so this comparison evaluates
the complete prediction systems.

We used only sequences present in June. Where a later UniProt ProtT5 cache
contained exactly the same accession and sequence, we reused its vector.
For 15 other sequences we ran the pinned ProtT5 encoder locally in half
precision. No later
sequence replaced an archived sequence. The study is retrospective, with
historically separated reference annotations and outcomes. The sequence
cache and the pretrained models have separate provenance.

For this study we used a common scoring implementation. We mapped scores
to the frozen GO graph, propagated the maximum descendant
score to each ancestor and removed known terms and roots for all methods.
[Shared metrics](../metrics.py) give protein-level Fmax over thresholds
0.001–0.999 and mean average precision (MAP) over the full positive ranking.
Coverage is the fraction with at least one prediction at 0.001.
Unrecorded functions can be true positives that curators have yet to report.

Within each aspect, proteins linked through a shared Pfam assignment form
one resampling group. Proteins without assignments form singletons. We
resampled groups 5,000 times with replacement, used the same draws for all
methods and reselected each Fmax threshold within each draw. The three
primary Fmax contrasts against 10-NN use Bonferroni-adjusted 98.33%
percentile intervals. Other intervals are exploratory and pointwise at 95%.
The stricter subset reuses the same predictions.

## Reproduction

Run from the repository root with Python 3.12. Use the [model setup](../../docs/runbook.md#local-prediction-setup)
and the [temporal study inputs](../temporal#reproduction) for the UniProt
vector cache, matching FASTA, GO graph and taxonomy. Compare source checksums
with the [manifest](manifest.json). Use a fresh `data/validation` directory.

- Extract `uniprot_sprot.fasta.gz` and `uniprot_sprot.dat.gz` from
  [UniProt’s June archive](https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-2026_02/knowledgebase/uniprot_sprot-only2026_02.tar.gz)
  to `data/validation/history/`. Rename the FASTA file to `proteins.fasta.gz`.
- From the [GOA archive](https://ftp.ebi.ac.uk/pub/databases/GO/goa/old/),
  save `SPECIES/goa_species.gaf.RELEASE.gz` as `species-before.gaf.gz`
  and `species-after.gaf.gz` under `history/`. The release numbers follow below.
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

```sh
uv sync --frozen --extra model
uv run --no-sync python -m benchmarks.validation.cohort
uv run --no-sync python -m benchmarks.validation.predict
uv run --no-sync python -m benchmarks.validation.mlp
uv run --isolated --no-project --python 3.12 --with tensorflow==2.20.0 python benchmarks/validation/proteinfer.py
uv run --no-sync python -m benchmarks.validation.report
```

We set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to
five for the local models. For the vector cache, use the 2026_04 release
paired with its FASTA. Raw predictions remain under `results/validation/`
and `data/validation/`. The prediction step can resume with identical inputs.
