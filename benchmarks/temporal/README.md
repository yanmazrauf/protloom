# Temporal development cohort

This study evaluated an [earlier scoring rule](https://github.com/yanmazrauf/protloom/tree/806a83f482bcc921f291a12336989a334bd1fafb/benchmarks/temporal). Use that revision for reproduction. See the [current validation](../validation) for the deployed method.


We used 250 proteins from four organisms to examine why the tabular
rankings and nearest-neighbor predictions differed. An exploratory average
of the two score matrices improved observed MAP in all three GO aspects
but lowered cellular component Fmax relative to the tabular component.
The averaging rule was chosen after inspecting these outcomes.

The [archived development analysis](https://github.com/yanmazrauf/protloom/tree/1d02ad680fc8ae4e2bfa94fe7d1c0f4b82a08388/benchmarks/temporal)
preserves the original figures, input digests and post hoc comparison.
Use that revision to reproduce the historical results. The commands below
run the current algorithm on the same cohort in a fresh workspace.
The [CAFA5 evaluation](../cafa5) excludes these targets.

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

Use Python 3.12 and run from the repository root. The report generates a manifest
with file hashes and software versions. Match the archived inputs before rerunning.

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
