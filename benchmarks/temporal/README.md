# Temporal evaluation across four organisms

We asked whether ProtLoom could rank newly recorded experimental GO terms for
proteins with prior annotations in the same GO aspect. The primary comparison
uses cosine-weighted ProtT5 10-NN on the same reference proteins. Term frequency
provides a second baseline. All methods receive the same targets and known terms.

## Findings

ProtLoom returned predictions for every target. Its mean average precision (MAP)
was higher than 10-NN in the pooled results for each aspect. The paired intervals
for both metrics include zero. These data do not establish a consistent gain.

| Aspect | ProtLoom Fmax | Fmax difference vs 10-NN [95% interval] | ProtLoom MAP | 10-NN MAP |
| --- | ---: | ---: | ---: | ---: |
| Molecular function | 0.550 | −0.012 [−0.082, +0.046] | 0.649 | 0.619 |
| Biological process | 0.126 | +0.0004 [−0.031, +0.045] | 0.134 | 0.119 |
| Cellular component | 0.313 | +0.027 [−0.049, +0.084] | 0.323 | 0.292 |

In a [post hoc sensitivity check](sensitivity.csv), we removed targets linked to
the most frequent evidence reference in each aspect and recalculated Fmax.
Removing the 65 MF targets linked to [one publication](https://pubmed.ncbi.nlm.nih.gov/41935050/)
reduced frequency Fmax from 0.722 to 0.127. On the remaining 44 targets,
10-NN scored 0.423 and ProtLoom 0.372. The ordering of methods in BP and CC
did not change. Removing a reference also changes the species mix.

Median wall time per target and aspect on CPU ranged from 19.7 to 36.0 seconds for
ProtLoom and 24 to 56 milliseconds for 10-NN. The extra computation had no
clear benefit over 10-NN in this sample.

## Where predictions fail

The [diagnostics](diagnostics.csv) count positive protein–term pairs after
ancestor propagation and removal of known terms. A hit requires a positive
score anywhere in the full output. The MAP ceiling is the mean fraction of
new terms returned per protein. It assumes a perfect ordering of the same
output, with every returned positive first.

| Aspect | Hits / positives | Targets with no hits | MAP ceiling | Extra hits from 10-NN |
| --- | ---: | ---: | ---: | ---: |
| MF | 243 / 261 | 4 / 109 | 0.932 | 4 |
| BP | 409 / 771 | 21 / 85 | 0.466 | 86 |
| CC | 271 / 294 | 3 / 80 | 0.918 | 2 |

BP loses many terms before ranking can help. CC returns most positives,
yet its MAP is only 0.323. The order of the returned terms matters here.
The pooled MF gain over 10-NN comes from yeast. In each mammalian group,
10-NN had higher MAP, although mouse and rat had only 10 and 5 targets.

## Exploratory score combination

Following the general approach of [DeepGOPlus](https://doi.org/10.1093/bioinformatics/btz595),
we tested whether similarity scores add information to the model ranking.
We averaged the two archived score matrices after propagation, assigning zero
to missing entries. We used equal weights for every aspect without fitting.

| Aspect | 10-NN MAP | ProtLoom MAP | Combined MAP | Combined Fmax |
| --- | ---: | ---: | ---: | ---: |
| MF | 0.619 | 0.649 | 0.660 | 0.628 |
| BP | 0.119 | 0.134 | 0.150 | 0.144 |
| CC | 0.292 | 0.323 | 0.363 | 0.291 |

MAP measures ordering within each protein. Fmax uses a shared threshold
across proteins in each aspect. The combination improved CC ordering on
average while reducing CC Fmax from 0.313 to 0.291. These scores have
different scales and neither is calibrated as a probability.

The paired 95% intervals for the MAP gain over 10-NN excluded zero in all
three aspects. Against ProtLoom alone, only CC excluded zero (+0.007 to
+0.075). We chose this comparison after inspecting the original results. Its paired
intervals are descriptive and do not account for method selection or shared
publications. The production model remains unchanged. A new time window
should test the frozen combination against both inputs and separately measure
the effect of the context selector on identical targets.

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

## Interpretation

The experiment uses the [production settings](../../configs/method.toml),
including eight TabICLv2 estimators and a 512-row context budget. It scores the
full ranking offline. Live lookups, user assumptions and optional evidence are
disabled. Prediction times exclude data preparation, startup and network calls.
One CC wall time included an interruption (72,948 seconds). We excluded that
duration using a post hoc one-hour limit and retained its prediction. The
`timed` column reports the number of observations used for latency.

[Scores](scores.csv) include Fmax, MAP, coverage and timing. The
[paired contrasts](paired.csv) subtract 10-NN scores from ProtLoom scores.
[Per-organism MAP](species.csv) shows how the pooled
results depend on the species mix.

We use the [CAFA partial-knowledge evaluator](https://github.com/claradepaolis/CAFA-evaluator-PK)
to propagate annotations and fill missing ancestor scores. The evaluation
excludes orphans and known terms. We compute the maximum harmonic mean of
precision over covered proteins and recall over all targets at thresholds
0.001 through 0.999 in steps of 0.001. MAP groups ties and retains missed
positives in the denominator. The 95% percentile intervals use 5,000 paired
bootstrap samples of identical-sequence groups within each aspect. Each
replicate selects its own Fmax threshold.

These dates separate the data releases. The analysis was run retrospectively,
so it cannot establish prospective performance. Annotation dates track curation
and can include older experiments. The short window and uneven species mix
limit generalization. Related proteins and shared publications can induce
correlation beyond exact sequence identity. Intervals are pointwise and do not
correct for multiple comparisons. Empty species-aspect groups are unevaluated.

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
