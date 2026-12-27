# Does tabular inference improve protein function prediction?

We evaluated the additional predictive value and computational cost of
TabICLv2 on 1,256 previously unused proteins. We ran each implementation
in a separate process. Both received the same ProtT5 vectors, reference
annotations and query information. We selected the method on 437 proteins
and reserved 819 other proteins for testing.

## Test results

The [CAFA5 archive](https://doi.org/10.5281/zenodo.22381862) defines three
tasks according to experimental knowledge at the prediction deadline.

- **NK** means the protein had no recorded experimental GO term in any
  aspect. We used the official no-knowledge labels without masking.
- **LK** means the protein had known terms only in other aspects.
- **PK** means the protein already had terms in the evaluated aspect.
  We scored only additional terms.

Cells report Fmax / mean average precision (MAP). We average the three
aspects equally after scoring each separately. Query counts refer to
protein–aspect pairs. The 999 test queries represent 224 human, 250 mouse,
142 rat and 203 yeast proteins. They contain 10,664 new protein–term
associations after propagation and filtering. Both methods returned a
ranking for every query.

| Prior knowledge | Aspect | Queries | ProtLoom | With TabICLv2 | 10-NN |
| --- | --- | ---: | ---: | ---: | ---: |
| NK | mean | 307 | 0.514 / 0.544 | 0.517 / 0.538 | 0.444 / 0.412 |
| LK | mean | 340 | 0.504 / 0.517 | 0.502 / 0.519 | 0.475 / 0.444 |
| PK | mean | 352 | 0.184 / 0.222 | 0.197 / 0.226 | 0.146 / 0.140 |

### Effect of adding TabICLv2

Positive differences favor the tabular model. Intervals are paired 99.17%
bootstrap intervals adjusted for the six group-level comparisons.

| Task | Δ Fmax [CI] | Δ MAP [CI] |
| --- | ---: | ---: |
| NK | +0.003 [−0.019, +0.018] | −0.005 [−0.017, +0.007] |
| LK | −0.002 [−0.014, +0.014] | +0.001 [−0.007, +0.009] |
| PK | +0.013 [−0.008, +0.034] | +0.004 [−0.012, +0.021] |

All six intervals include zero. In PK the intervals allow advantages
larger than the practical thresholds used during selection. These
comparisons provide no formal evidence of equivalence.

| Prior knowledge | Aspect | Queries | ProtLoom | With TabICLv2 | 10-NN |
| --- | --- | ---: | ---: | ---: | ---: |
| NK | MF | 71 | 0.578 / 0.593 | 0.574 / 0.589 | 0.475 / 0.467 |
| NK | BP | 123 | 0.299 / 0.300 | 0.314 / 0.293 | 0.274 / 0.205 |
| NK | CC | 113 | 0.666 / 0.738 | 0.664 / 0.732 | 0.582 / 0.564 |
| LK | MF | 116 | 0.486 / 0.472 | 0.484 / 0.480 | 0.476 / 0.442 |
| LK | BP | 118 | 0.388 / 0.373 | 0.390 / 0.371 | 0.349 / 0.284 |
| LK | CC | 106 | 0.638 / 0.707 | 0.633 / 0.705 | 0.601 / 0.606 |
| PK | MF | 111 | 0.195 / 0.222 | 0.192 / 0.216 | 0.149 / 0.140 |
| PK | BP | 122 | 0.146 / 0.173 | 0.169 / 0.172 | 0.101 / 0.095 |
| PK | CC | 119 | 0.209 / 0.272 | 0.230 / 0.292 | 0.188 / 0.185 |

In PK, the tabular model increased BP Fmax by 0.022 and CC MAP by 0.020.
The latter had an exploratory 95% interval of [+0.002, +0.039]. This
aspect-level comparison was one of several and has no multiplicity
adjustment. It warrants further evaluation on independently collected data.

The sequence-only NK result exceeded the local 10-NN control on both
averaged metrics. The methods differ in neighborhood size, weighting and
eligibility. The comparison cannot identify the effect of any one change.

## Computational cost

Each row summarizes test queries only. Times are in seconds. The median
and 95th percentile are elapsed times per query. CPU time sums process
time across all threads and all queries.

| Task | Median with TabICL | Median without | 95th percentile with / without | Total CPU with / without |
| --- | ---: | ---: | ---: | ---: |
| NK | 2.890 | 0.105 | 3.480 / 0.199 | 4,204 / 181 |
| LK | 3.871 | 0.116 | 4.287 / 0.244 | 5,057 / 228 |
| PK | 4.409 | 0.131 | 5.222 / 0.355 | 5,662 / 253 |
| All | 3.911 | 0.118 | 4.951 / 0.268 | 14,923 / 662 |

Median latency fell by a factor of 33.3. Time summed over all 999
predictions fell from 3,806.7 to 140.1 seconds. Process CPU time fell
by 95.6%. The public service now uses a CPU worker with stored vectors.
These local measurements do not estimate the cloud bill.

We timed one full `Engine.predict` call per query on the same machine
with five CPU threads, the tabular run first. The interval includes
retrieval, scoring, sorting and supporting evidence for the full list.
Snapshot opening, vector lookup, service startup and output serialization
are excluded. The tabular scorer initialized in 6.78 seconds before
prediction. Its first call includes lazy weight loading. The transfer
process verified that no TabICL package, context or model score was used.
For one interrupted CC call (Q96EH8) we repeated inference after system
suspension and verified identical scores before replacing the timing.
Each measurement is a single run. Order and system load can affect it.

## Selection rule

We specified the thresholds before inspecting the scores. For each
knowledge group, keep TabICL if adding it increases mean MAP by at least
0.010 or increases mean Fmax by more than 0.020. These are engineering
thresholds for the accuracy–cost trade-off. We applied this rule to the
following 559 selection queries only.

| Prior knowledge | Aspect | Queries | ProtLoom | With TabICLv2 | 10-NN |
| --- | --- | ---: | ---: | ---: | ---: |
| NK | mean | 178 | 0.486 / 0.511 | 0.481 / 0.506 | 0.424 / 0.404 |
| LK | mean | 193 | 0.496 / 0.486 | 0.494 / 0.495 | 0.473 / 0.425 |
| PK | mean | 188 | 0.227 / 0.251 | 0.211 / 0.258 | 0.179 / 0.158 |

All three groups selected transfer. The same algorithm therefore serves
every query. The test results above had no role in setting the thresholds.

## Study design

1. **Reference.** We reused the [four-species CAFA5 reference](../cafa5#cohort-and-exclusions)
   with 52,682 stored vectors. Reference annotations were filtered by
   `known_t0.tsv`, a 1 January 2023 date cutoff and experimental evidence.
   The query used the published knowledge state at the submission deadline
   of 14 August 2023. Outcomes come from March 2025. The ontology and
   terms of interest were fixed across methods.
2. **Exclusions.** We removed 1,670 earlier evaluation accessions and
   sequences longer than 4,000 residues. We shortlisted up to 100 eligible
   proteins per species, aspect and task by a seeded hash. For the 2,149
   unique candidates, we screened exact matches and DIAMOND hits against
   previous targets and one another. The screen used 30% identity, 70%
   coverage of both sequences and E ≤ 0.001 in very sensitive mode.
3. **Sampling.** We sampled up to 180 queries per task and aspect, cycling
   through organisms. A protein could enter multiple aspects. Each accession
   went to selection if its SHA-256 integer was divisible by three and to
   testing otherwise. All aspects of one protein stayed together. At query
   time the engine excluded the target and all its exact sequence matches
   from both reference searches. Nonidentical reference homologs were allowed.
4. **Methods.** [ProtLoom](../../docs/method.md) averages available sequence
   and annotation votes. [The earlier engine](https://github.com/yanmazrauf/protloom/tree/1efa384fc99fb1756e9260c7b0c8b1864ee8b45e)
   also built up to 256 examples and scored up to 128 terms using two
   TabICLv2 estimators. The 10-NN control uses positive cosine weights
   among the ten closest reference vectors. We computed it outside the
   timing interval.
5. **Metrics.** We propagated the maximum descendant score, retained terms
   of interest and removed known terms and roots. [Fmax](../metrics.py)
   uses thresholds 0.001 through 0.999. Precision averages over proteins
   with predictions, recall over all proteins. MAP groups ties and counts
   missed positives in the denominator. We resampled proteins within
   organism 5,000 times, preserving paired predictions and repeated aspects.
   Each draw reselected the threshold. Individual aspect intervals are 95%.

**Scope.** This is a retrospective paired study with disjoint target
sequences under the stated screen. It shares the CAFA5 release with earlier
work. The source sequences, vector cache and filtered GOA records postdate
the challenge. Results are sensitive to curation, species composition and
pretraining history. They are not official challenge scores or evidence of
performance on unseen protein families.

## Reproduction

This study used the [earlier transfer implementation](https://github.com/yanmazrauf/protloom/tree/1157cf3197dacb76d9368b21df36646346756367).
Use that revision to reproduce these scores. See the
[current study](../transfer) for the revised retrieval rule.

Use Python 3.12 and a checkout with the comparator commit in its history.
Follow the [CAFA5 preparation instructions](../cafa5#reproduction) through
`python -m research.cafa5 prepare` if the reference is missing. The baseline
prediction archive is unnecessary. Also obtain the [June Swiss-Prot FASTA
and DIAMOND 2.2.9](../validation#reproduction) for sequence screening.
Install the [research checkpoint](../../docs/runbook.md#research-checkpoint).
Start with empty `data/ablation` and `results/ablation` directories.

```sh
uv sync --frozen --extra model
export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
uv run --no-sync python -m benchmarks.ablation.cohort
git archive -o data/ablation/base.zip 1efa384fc99fb1756e9260c7b0c8b1864ee8b45e src/protloom
uv run --no-sync python -m zipfile -e data/ablation/base.zip data/ablation/base
PYTHONPATH=data/ablation/base/src uv run --no-sync python -m benchmarks.ablation.predict tabicl
uv run --no-sync python -m benchmarks.ablation.predict transfer
uv run --no-sync python -m benchmarks.ablation.report
```

[Scores and paired intervals](scores.csv) · [Per-query results](targets.csv) ·
[Checksums and method identifiers](manifest.json)
