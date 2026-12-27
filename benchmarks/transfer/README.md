# Predicting terms in an unannotated GO aspect

Here “ProtLoom” denotes the transfer component in isolation. The
[combined method](../fusion) adds neural reranking after retrieval.

We asked why a supervised classifier ranked new terms above the original
ProtLoom rule when the requested aspect lacked annotations. We tested a
single change in how ProtLoom handles these queries. The revised rule
retrieves proteins with evidence in the requested aspect using regularized
whitening of ProtT5 embeddings. It uses a second vote from shared GO terms
only if the query already has evidence in that aspect.

The design follows the distinction between prior knowledge settings in
[CAFA5](https://pmc.ncbi.nlm.nih.gov/articles/PMC13142333/).
[DeepGOPlus](https://pmc.ncbi.nlm.nih.gov/articles/PMC9883727/) combines
sequence transfer with a neural classifier. Here we tested whether a
different similarity metric could close part of the gap while retaining
direct links to supporting proteins. A [study of embedding similarity](https://academic.oup.com/bioinformatics/article/40/8/btae445/7710550)
examined learned representations for transfer. Our transformation estimates
the covariance of the reference without fine-tuning the encoder.

## Results on previously unused proteins

NK indicates no experimental GO terms at the deadline. LK indicates terms
only in other aspects. Each cell gives **Fmax / MAP**. The main comparison
averages biological process (BP) and cellular component (CC) equally.

| Task | Aspect | Queries | Previous rule | ProtLoom | MLP |
| --- | --- | ---: | ---: | ---: | ---: |
| NK | BP | 98 | 0.253 / 0.218 | 0.268 / 0.235 | 0.284 / 0.229 |
| NK | CC | 95 | 0.591 / 0.677 | 0.616 / 0.699 | 0.646 / 0.727 |
| NK | Mean | 193 | 0.422 / 0.447 | 0.442 / 0.467 | 0.465 / 0.478 |
| LK | BP | 141 | 0.344 / 0.339 | 0.339 / 0.342 | 0.359 / 0.342 |
| LK | CC | 125 | 0.720 / 0.786 | 0.715 / 0.788 | 0.720 / 0.781 |
| LK | Mean | 266 | 0.532 / 0.563 | 0.527 / 0.565 | 0.539 / 0.561 |

The differences below use unrounded MAP estimates. Positive values favor
ProtLoom. Intervals account for the four comparisons.

| Task | ProtLoom − previous rule [98.75% CI] | ProtLoom − MLP [98.75% CI] |
| --- | ---: | ---: |
| NK | +0.020 [+0.007, +0.035] | −0.011 [−0.031, +0.008] |
| LK | +0.002 [−0.013, +0.019] | +0.004 [−0.017, +0.026] |

For NK the revision improved both metrics in both aspects. Its remaining
MAP deficit relative to the MLP was concentrated in CC. For LK the
change in MAP was uncertain and Fmax declined in both aspects. The
intervals do not establish equivalence or superiority over the MLP.

## Where did the gap come from?

The MLP fits a score for every supported output term from the complete
training set. Retrieval first selects proteins, then ranks the terms
they carry. These steps constrain both the set of possible predictions
and their ordering. We examined them separately.

### Candidate coverage and ordering

We restricted the MLP to the previous rule's candidate terms after
ontology propagation. We kept the original denominator, including all
missed positives. This diagnostic measures what happens to the same
classifier when the available terms change. It does not identify a
causal mechanism for an individual prediction.

| Cohort | Task | Previous MAP | MLP on previous candidates | MLP on all terms | Current MAP | MLP on current candidates |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original test | NK | 0.543 | 0.557 | 0.565 | 0.562 | 0.564 |
| Original test | LK | 0.517 | 0.547 | 0.548 | 0.557 | 0.547 |
| Reserve | NK | 0.447 | 0.470 | 0.478 | 0.467 | 0.477 |
| Reserve | LK | 0.563 | 0.559 | 0.561 | 0.565 | 0.561 |

On reserve NK, the MLP gained about 0.023 MAP over the previous rule
while restricted to the same candidates. Restoring its full vocabulary
added about 0.008. The revised rule increased mean candidate recall from
83.4% to 90.8%. The MLP still ranked the new candidates about 0.010 MAP
better on average. Candidate coverage alone cannot explain the difference.

### Retrieval and annotation overlap

The previous rule filtered by experimental evidence **after** choosing
128 neighbors. In the original NK and LK test queries, an average of
68.5 neighbors could vote for MF, 68.0 for BP and 65.1 for CC. In each
aspect, ten principal directions accounted for about 41% of reference
variance. After regularized whitening their share was below 3.8% before
row normalization. These [statistics](geometry.csv) describe embedding
geometry. Predictive value is assessed by the controls below.

| Cohort | Task | Previous | Sequence only | Filter first | ProtLoom |
| --- | --- | ---: | ---: | ---: | ---: |
| Selection | NK | 0.513 | 0.513 | 0.519 | 0.536 |
| Selection | LK | 0.485 | 0.506 | 0.505 | 0.528 |
| Original test | NK | 0.543 | 0.543 | 0.542 | 0.562 |
| Original test | LK | 0.517 | 0.540 | 0.540 | 0.557 |
| Reserve | NK | 0.447 | 0.447 | 0.454 | 0.467 |
| Reserve | LK | 0.563 | 0.552 | 0.555 | 0.565 |

All cells give MAP. **Sequence only** removes the original annotation
vote. **Filter first** retrieves the nearest 128 experimentally annotated
proteins using the original cosine metric and temperature. **ProtLoom**
also changes the geometry and temperature, so the last contrast estimates
their joint effect.

For LK, annotations in other aspects sometimes supplied useful context.
Removing that vote increased MAP on the original test but reduced it on
the reserve. In the original cohort, removing the vote improved MF from
0.470 to 0.544. In reserve BP, it lowered MAP from 0.339 to 0.315. This
difference matters because the reserve has virtually no MF queries.

### What remains unchanged

For queries annotated in the requested aspect (PK), the original sequence
and information-weighted annotation votes remain active. All 540 PK
queries across selection and test retained identical rankings and scores.
On the original PK test, the annotation vote raised MAP from 0.196 to
0.222. This study contains no new PK replication.

The contribution evaluated here is a knowledge-dependent retrieval rule
that retains traceable supporting proteins without fitting a multilabel
classifier. The worker incurs a one-time index construction cost for each
eligible reference set and holds additional vectors in memory. We make
no claim of lower serving latency. See the [method](../../docs/method.md)
for the equations and the [earlier comparison](../comparison) for the
published prediction archives.

## Design

We started with the [CAFA5 protocol](../ablation#study-design) and its
[historical annotations](https://doi.org/10.5281/zenodo.22381862).
Reference annotations were restricted to 1 January 2023. Query annotations
reflect knowledge on 14 August 2023, with outcomes through March 2025.
The ontology and evaluated terms were fixed. Sequences, embeddings and
filtered GOA files were assembled retrospectively.

- **Selection.** Only the 371 NK and LK queries in the original selection
  split informed the new retrieval settings. Exploratory runs varied the
  number of neighbors, temperature, reference eligibility and embedding
  transformation. We also tried centering and linear ridge prediction.
  We selected regularized whitening on eligible references with 128
  neighbors, a ridge of 0.0004 and a temperature of 0.125. The parameter
  search was exploratory. No reserve scores informed these choices.
- **Original test.** The previous 819 proteins contributed 999 queries.
  Their earlier results motivated the change, so this comparison describes
  the observed gap on a familiar cohort.
- **Reserve.** We screened remaining NK and LK proteins of at most 4,000
  residues from the same four species. We removed all previous study
  accessions, exact sequence matches and DIAMOND hits to earlier targets.
  We also screened candidates against one another, retaining the first
  eligible sequence in a deterministic hash order. The thresholds were
  30% identity, 70% coverage of both sequences and E ≤ 0.001. Of 785
  candidates, 394 remained. Only two queries involved molecular function,
  both LK. We retained them in [the query file](targets.csv) and limited
  reserve comparisons to BP and CC before viewing scores. This left
  392 proteins (205 mouse, 175 human and 12 yeast), 459 queries and
  8,538 new protein–term associations.

We withheld all 1,650 study proteins and their exact copies together,
leaving 50,993 reference vectors. Nonidentical homologs in the reference
remained eligible. This exclusion also applies to fitting each whitening
transform and to [MLP training](../validation/mlp.py). We fitted the fixed
512-unit MLP from scratch with seed 0 and the same schedule as the
[previous comparison](../comparison). The broader exclusion changes the
reference and MLP vocabulary. Compare scores within this study.

## Scoring

We used the [production ranking code](../../src/protloom/engine/ranking.py)
and the [same evaluator](../comparison/report.py) for all methods. We
propagated maximum scores to ancestors, then removed roots, known terms
and terms outside the evaluation set. Average precision groups ties and
counts unreturned positives in the denominator. Candidate recall measures
the fraction of true terms with positive score. Fmax uses thresholds from
0.001 to 0.999 in steps of 0.001. We averaged aspect scores equally.

We resampled proteins within species 5,000 times, keeping all their
queries and model predictions paired. We reselected the Fmax threshold
in each draw. We report percentile intervals for the MAP difference
between current ProtLoom and each control. Four reserve comparisons
(NK and LK against the previous rule and MLP) use 98.75% intervals
with a Bonferroni adjustment. The remaining 95% intervals are descriptive.
They condition on the fitted models, reference and observed annotations.

## Reproduction

Use Python 3.12 and follow the [original cohort instructions](../ablation#reproduction)
through `python -m benchmarks.ablation.cohort` with the current checkout.
Only the reference, sequence screening inputs and cases are required.
Start with an empty `data/transfer` directory. We used five CPU threads.
In a nine-query check, using three threads preserved the sets of terms
and changed some reported scores by 0.000001. Near ties can be sensitive
to floating-point rounding.

```sh
uv sync --frozen --extra model
export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
uv run --no-sync python -m benchmarks.transfer.cohort
uv run --no-sync python -m benchmarks.transfer.train
uv run --no-sync python -m benchmarks.transfer.predict
uv run --no-sync python -m benchmarks.transfer.geometry
uv run --no-sync python -m benchmarks.transfer.report
```

[Scores and intervals](scores.csv) · [Per-query AP and recall](targets.csv) ·
[Embedding statistics](geometry.csv) · [Run manifest](manifest.json)
