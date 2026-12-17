# Temporal evaluation of ProtLoom

We measured how well ProtLoom ranked newly recorded experimental GO terms
for proteins with prior annotations in the same GO aspect. The evaluation
used one [production configuration](../../configs/method.toml) with eight
TabICLv2 estimators. All methods used the same reference proteins, targets
and known terms.

## Results

| Aspect | Targets | ProtLoom Fmax | 10-NN Fmax | ProtLoom MAP | 10-NN MAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Molecular function (MF) | 109 | 0.550 | 0.562 | 0.649 | 0.619 |
| Biological process (BP) | 85 | 0.126 | 0.126 | 0.134 | 0.119 |
| Cellular component (CC) | 80 | 0.313 | 0.286 | 0.323 | 0.292 |

ProtLoom had higher mean average precision (MAP) in all three aspects.
The largest observed Fmax gain was 0.027 in CC. All six paired intervals
included zero, so the data remain compatible with gains and losses.

![ProtLoom minus 10-NN for Fmax and MAP in each aspect. All six paired 95% intervals cross zero.](effects.svg)

Points show the [paired differences](paired.csv) between ProtLoom and
cosine-weighted ProtT5 10-NN. Lines show 95% bootstrap intervals.
The [complete scores](scores.csv) include the term frequency baseline,
which ranks terms by prevalence among annotated reference proteins.

### Which terms did the model miss?

ProtLoom returned a ranking for all 274 protein–aspect pairs. A hit means
that a newly recorded term received a positive score anywhere in the
ranking after propagation. The counts below include inferred ancestors.

| Aspect | Recovered protein–term pairs | Targets with no hits |
| --- | ---: | ---: |
| MF | 243 / 261 | 4 / 109 |
| BP | 409 / 771 | 21 / 85 |
| CC | 271 / 294 | 3 / 80 |

In BP, reordering the existing output cannot recover the 362 missing pairs.
In CC, the ranking contained most positives, but many appeared below other
terms. The number of hits alone therefore gives an incomplete picture.

### How sensitive are the results to the sample?

The pooled MF advantage in MAP came from yeast. In the three mammalian
groups, 10-NN had higher MF MAP. The [organism counts](species.csv) are
small, especially for rat.

In a [post hoc analysis](sensitivity.csv), we excluded targets linked to the
most frequent evidence reference in each aspect. Removing 65 MF targets
linked to [one publication](https://pubmed.ncbi.nlm.nih.gov/41935050/)
reduced frequency Fmax from 0.722 to 0.127. On the remaining 44 targets,
10-NN scored 0.423 and ProtLoom 0.372. Exclusion also changed the species mix.
The order of the methods by Fmax in BP and CC was unchanged.

### Computation

With precomputed embeddings, median wall time per protein and aspect was
19.7–36.0 seconds for ProtLoom and 24–56 milliseconds for 10-NN on CPU.
These measurements exclude reference preparation, shared query resolution
and network calls. A host interruption affected one CC observation
(72,948 seconds). We excluded that time using a post hoc one-hour limit
and retained its prediction. The `timed` column gives the denominator.

## Data split

We froze the reference on **4 November 2026**. It contains 52,686 reviewed
Swiss-Prot proteins, including 52,682 with ProtT5 vectors. The 2026_04 sequences
and vectors were available on the cutoff date. We used the August GO archive
(graph dated 26 July), its taxon constraints and the 1 July NCBI taxonomy.

The reference contains 727,000 experimental assertions and 3,378 negative
annotations. The latest annotation date is 3 November. Only the reference
builder reads the earlier files. A separate step reads the 2 December GOA files
and selects experimental assertions dated 5 November through 2 December.
It removes terms already implied by prior experimental knowledge and evaluates
only terms resolvable in the frozen graph.

| Organism | Earlier GOA release | Distinct targets | MF | BP | CC |
| --- | --- | ---: | ---: | ---: | ---: |
| Human | 247, 11 Oct | 122 | 30 | 39 | 64 |
| Mouse | 234, 4 Nov | 53 | 10 | 40 | 12 |
| Rat | 234, 4 Nov | 11 | 5 | 6 | 4 |
| Budding yeast | 149, 4 Nov | 64 | 64 | 0 | 0 |
| **Total** | | **250** | **109** | **85** | **80** |

The sampling rule keeps up to 64 targets per organism and aspect in a fixed
SHA-256 order. It selected 64 of 328 eligible yeast MF targets and 64 of 108
human CC targets. All other eligible targets were retained. A protein can appear
in more than one aspect. All selected proteins had embeddings.

## Scoring and uncertainty

We evaluated full offline rankings with live lookups, user assumptions and
optional evidence disabled. The model had a budget of 512 context rows per
aspect. We used the [CAFA partial-knowledge evaluator](https://github.com/claradepaolis/CAFA-evaluator-PK)
to propagate annotations and fill missing ancestor scores. We excluded known
terms and orphans.

- **Fmax** is the largest harmonic mean of precision and recall over thresholds
  from 0.001 to 0.999 in steps of 0.001. Precision averages over proteins
  with predictions at the threshold. Recall averages over all targets.
- **MAP** averages per-protein average precision. Tied scores enter together.
  Missed positives remain in the denominator.
- **Paired intervals** use 5,000 bootstrap samples of identical-sequence groups
  within each aspect. Both methods use the same draws. Each replicate selects
  its own Fmax threshold. We report the 2.5th and 97.5th percentiles.

The four-week study is retrospective. Annotation dates reflect curation and
can include older experiments. Shared publications and related sequences
can induce further dependence. Intervals are pointwise without correction
for multiple comparisons. Empty organism–aspect groups were unevaluated.

## Reproduction

Use Python 3.12 and run from the repository root. The [manifest](manifest.json)
records hashes and software versions. Match the archived inputs before rerunning.

- Place Swiss-Prot 2026_04 FASTA, release notes and the per-protein HDF5 file
  from [UniProt](https://www.uniprot.org/release-notes/downloads) in
  `data/sources/swissprot-curated/` as `proteins.fasta.gz`, `reldate.txt` and
  `per-protein.h5`. Include `go-basic.obo` and the [taxonomy files](../../docs/method.md#implementation-boundaries).
- Under `data/temporal/sources/`, use `{human,mouse,rat,yeast}-before.gaf.gz`
  for the [archived GOA releases](https://ftp.ebi.ac.uk/pub/databases/GO/goa/old/)
  above. Use the same prefixes with `-after.gaf.gz` for the 2 December
  [GOA release](https://ftp.ebi.ac.uk/pub/databases/GO/goa/). Current URLs change.
- Use the pinned [model checkpoint](../../docs/runbook.md#local-prediction-setup).
  Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 5 for
  inference. Run the three aspects sequentially on machines with limited memory.

```sh
uv sync --frozen --extra model
uv run --no-sync python -m research.temporal prepare
uv run --no-sync python -m research.temporal cohort
uv run --no-sync python -m research.temporal BP
uv run --no-sync python -m research.temporal MF
uv run --no-sync python -m research.temporal CC
uv run --no-sync python -m benchmarks.temporal.report
```

Preparation expects a fresh snapshot directory. Prediction can resume from
`results/temporal/` with identical inputs and code.
