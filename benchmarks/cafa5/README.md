# CAFA5 evaluation on held-out proteins

**Question.** Does ProtLoom recover more newly recorded functions than
cosine-weighted ProtT5 10-NN when the reference proteins and known annotations
are identical? We compare the production score with each of its components,
term frequency and three published CAFA5 baselines.

## Results

The primary Fmax differences from local 10-NN were positive in MF and
negative in BP and CC. All adjusted intervals included zero.

| Aspect | ProtLoom Fmax | 10-NN Fmax | Difference [98.33% interval] | ProtLoom MAP | 10-NN MAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| MF | 0.166 | 0.135 | +0.032 [−0.038, +0.098] | 0.143 | 0.118 |
| BP | 0.160 | 0.166 | −0.006 [−0.053, +0.060] | 0.159 | 0.151 |
| CC | 0.178 | 0.196 | −0.018 [−0.058, +0.033] | 0.192 | 0.178 |

![Paired differences in Fmax between ProtLoom and 10-NN, with pointwise 95% bootstrap intervals.](effects.svg)

The [full results](scores.csv) include weighted and unweighted metrics,
coverage and local timing. [Paired differences](contrasts.csv) compare
ProtLoom with each control. The [per-protein table](targets.csv) gives the
evaluated accessions, annotation counts, hits and average precision.

### Information content and coverage

| Aspect | Weighted Fmax, ProtLoom / 10-NN | Weighted Smin, ProtLoom / 10-NN | Hits, ProtLoom / 10-NN | New pairs |
| --- | ---: | ---: | ---: | ---: |
| MF | 0.150 / 0.126 | 5.683 / 5.747 | 91 / 46 | 137 |
| BP | 0.162 / 0.139 | 8.475 / 8.387 | 302 / 215 | 547 |
| CC | 0.157 / 0.170 | 7.106 / 7.148 | 139 / 81 | 198 |

ProtLoom returned scores for all 192 targets across the three aspects.
In BP it recovered 87 more observed pairs than 10-NN across the full
ranking. At a shared threshold this wider coverage did not translate into
higher Fmax. Weighting terms by information content reversed the BP Fmax
ordering. Semantic distance still favored 10-NN in BP.

### Contribution of label transfer

Relative to the extracted TabICLv2 component, the final score changed MAP by
−0.015 in MF, +0.029 in BP and +0.005 in CC. The corresponding Fmax changes
were −0.016, −0.010 and +0.001. All six paired 95% intervals include zero.
This comparison tests the final averaging step. TabICLv2 also receives
neighbor features, so the component itself still uses sequence similarity.

### Published controls

The largest BP Fmax advantage over the published sequence-based controls
was against BLAST (+0.075, paired 95% interval +0.026 to +0.136).
The non-experimental baseline had the highest CC Fmax (0.215) and covered
38 of 64 targets. Its MAP was 0.130. These exploratory comparisons depend
on access to different sources of prior knowledge.

## Cohort and exclusions

We used the partial-knowledge task from the [CAFA5 evaluation archive](https://doi.org/10.5281/zenodo.22381862)
and the [CAFA5 study protocol](https://doi.org/10.64898/2026.04.27.716980).
The reference covers reviewed *Saccharomyces cerevisiae* S288C proteins
(taxon 559292). For a given GO aspect, a target needed an annotation in
`known_t0.tsv` at the submission deadline of 14 August 2023 and at least
one new non-root term of interest in `eval_terms_partial_2025_03.tsv` after
propagation and removal of known terms.

We excluded 215 yeast accessions linked by accession or identical sequence
to earlier pilot, temporal and CAFA5 targets. The [exclusion list](excluded.txt)
is fixed. It includes exact sequence matches, without clustering more distant
homologs. We sorted eligible identifiers by SHA-256 of
`protloom-independent-pk:<accession>` and took the first 64 per aspect.
The sample size reflects the available CPU budget. The 192 protein–aspect
pairs represent 165 distinct proteins.

| Aspect | Eligible after exclusions | Evaluated |
| --- | ---: | ---: |
| Molecular function | 678 | 64 |
| Biological process | 1,447 | 64 |
| Cellular component | 365 | 64 |

Across the 165 unique sequences, none matched any of the 398 earlier targets by
accession or exact sequence.

The reference contains 6,733 vectors from Swiss-Prot 2026_04 and uses the
CAFA5 GO graph dated 1 January 2023. We intersected yeast GOA annotations
with the known CAFA5 protein–term pairs, rejected negative assertions and
restricted reference annotations to records dated through 1 January 2023.
The resulting snapshot contains 50,134 annotation rows, of which 43,971
qualify as positives. Each query excludes itself and exact sequence matches.
Optional evidence, live lookups and taxon filtering were disabled.

This is a retrospective test on proteins held out from method development.
The earlier CAFA5 subset and this cohort use the same archive. Sequence and
annotation sources postdate the challenge. Filtering cannot eliminate
survivorship and revision bias. The design does not establish prospective
performance or generalization to other organisms or remote homologs.

## Comparators

| Method | Inputs and role |
| --- | --- |
| ProtLoom | Eight TabICLv2 estimators, 512 context rows at most, and cosine-weighted transfer from ten neighbors. Equal weights were fixed before this run. |
| Local 10-NN | Same query vector, eligible proteins and propagated reference labels. This is the primary comparison. |
| TabICLv2 component | Scores from the same prediction call before adding neighbor votes. This ablation isolates the contribution of the final scoring step. |
| Frequency | Term prevalence among reference proteins annotated in the same aspect. |
| CAFA5 BLAST | Published sequence alignment baseline. |
| CAFA5 ProtT5 5-NN | Published cosine embedding baseline with five neighbors. |
| CAFA5 non-experimental | Published transfer of annotations supported by non-experimental evidence. |

The [external predictions](https://doi.org/10.5281/zenodo.20186533) use the
same evaluation targets, ontology, exclusions and threshold grid. They have
different reference data and evidence access. Their results are descriptive.
We make no comparison to a global leaderboard score from a different population.

## Metrics and uncertainty

The pinned [CAFA-evaluator-PK](https://github.com/claradepaolis/CAFA-evaluator-PK/tree/e386b085e204ccfbd75a4f52c1a8b25987d8b465)
uses the official terms of interest, information accretion table, known-term
exclusions, fill propagation and orphan removal. It sweeps thresholds from
0.001 to 0.999 in steps of 0.001.

- **Fmax** maximizes the harmonic mean of mean precision over covered proteins
  and mean recall over all targets. A shared threshold is selected per method
  and aspect. It describes the curve and does not specify a deployment threshold.
  We recompute Fmax from propagated matrices and check agreement with the
  evaluator within rounding tolerance.
- **MAP** averages per-protein precision weighted by successive recall gains.
  Ties enter together. Missing positives remain in the denominator.
- **Weighted Fmax and Smin** use the supplied information accretion weights.
  Smin minimizes the semantic distance between remaining uncertainty and
  misinformation over thresholds. Lower Smin is better.
- **Coverage** is the largest fraction of targets receiving a prediction
  across the threshold grid. Hits count observed protein–term pairs assigned
  a positive score after propagation. Unobserved annotations may be incomplete.
- **Paired uncertainty** uses 5,000 bootstrap draws of exact-sequence groups
  within each aspect. All methods share each draw. Each Fmax threshold is
  reselected within the draw. We report percentile intervals at 95% and,
  for the three primary Fmax contrasts, Bonferroni-adjusted intervals at
  98.33%. Other contrasts are exploratory. Related proteins and shared
  publications can produce additional dependence.
- **Runtime** is elapsed CPU-host time per target and aspect, measured by the
  runner. It excludes snapshot construction, shared query resolution and
  evaluation. Other checks ran on the same machine. A resumed run also
  incurred model startup costs. These timings are descriptive. External
  submissions and the extracted ablation have no independent timing.

## Reproduction

Use Python 3.12 and `uv sync --frozen --extra model`. Run from the repository root.
The [evaluated source](https://github.com/yanmazrauf/protloom/commit/e5071ab4fa80876193f94fc83e6681eb3d14be53)
fixes the inference code and cohort selection. The current reporting scripts
include the evaluation checks. Keep inputs and raw outputs outside Git. Match the hashes in the [manifest](manifest.json) before
comparing runs. Live upstream files change.

| Location | Input |
| --- | --- |
| `data/verification/cafa5-official-22381862/` | `full_evaluation.tar.gz` from Zenodo |
| `data/cafa5/` | `baselines.tar.gz` from Zenodo record 20186533 |
| `data/sources/swissprot-curated/` | Swiss-Prot `proteins.fasta.gz`, `per-protein.h5`, `reldate.txt` and UniProt yeast `yeast.gaf.gz` |
| `models/` | Pinned TabICLv2 checkpoint from the [runbook](../../docs/runbook.md#local-prediction-setup) |

```sh
uv run --no-sync python -m research.cafa5 prepare
uv run --no-sync python -m research.cafa5 MF
uv run --no-sync python -m research.cafa5 BP
uv run --no-sync python -m research.cafa5 CC
uv run --no-sync python -m benchmarks.cafa5.score extract
uv run --no-sync python -m benchmarks.cafa5.score internal
uv run --no-sync python -m benchmarks.cafa5.score external
uv run --no-sync python -m benchmarks.cafa5.report
```

Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 5 for
prediction and 1 for scoring. Preparation requires a fresh snapshot directory.
Predictions resume from `results/holdout/` on matching inputs. Scoring accepts
`--aspect MF`, `--aspect BP` or `--aspect CC` to process one aspect.
