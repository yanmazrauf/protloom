# Does a supervised MLP improve ProtLoom's ranking?

**The MLP improved the ordering of terms supported by ProtLoom.** Across
4,471 previously unused proteins from six species, the reranker gained
0.0166 MAP over ProtLoom and 0.0073 over the MLP. It required 3.1 ms
more per query than ProtLoom at the median. The MLP alone was the fastest
scorer. The test included 5,771 protein–aspect queries and 42,295 new
associations after propagation and filtering.

## Accuracy

Each cell gives Fmax / mean average precision (MAP). NK proteins had no
experimental terms. LK proteins had annotations only in other aspects.
PK proteins had known terms in the requested aspect.

| Task | Aspect | Queries | ProtLoom | MLP | Reranker |
| --- | --- | ---: | ---: | ---: | ---: |
| NK | MF | 152 | 0.466 / 0.490 | 0.490 / 0.507 | 0.498 / 0.517 |
| NK | BP | 302 | 0.311 / 0.296 | 0.313 / 0.302 | 0.316 / 0.311 |
| NK | CC | 310 | 0.637 / 0.694 | 0.675 / 0.734 | 0.672 / 0.733 |
| **NK** | **Mean** | **764** | **0.471 / 0.493** | **0.492 / 0.514** | **0.495 / 0.520** |
| LK | MF | 217 | 0.454 / 0.495 | 0.466 / 0.514 | 0.467 / 0.524 |
| LK | BP | 343 | 0.401 / 0.416 | 0.411 / 0.410 | 0.416 / 0.423 |
| LK | CC | 205 | 0.646 / 0.709 | 0.671 / 0.727 | 0.666 / 0.730 |
| **LK** | **Mean** | **765** | **0.500 / 0.540** | **0.516 / 0.551** | **0.516 / 0.559** |
| PK | MF | 1,069 | 0.150 / 0.191 | 0.169 / 0.207 | 0.171 / 0.208 |
| PK | BP | 2,429 | 0.152 / 0.178 | 0.153 / 0.162 | 0.157 / 0.174 |
| PK | CC | 744 | 0.347 / 0.400 | 0.338 / 0.390 | 0.345 / 0.397 |
| **PK** | **Mean** | **4,242** | **0.217 / 0.256** | **0.220 / 0.253** | **0.224 / 0.260** |
| **All** | **Mean** | **5,771** | **0.396 / 0.430** | **0.409 / 0.439** | **0.412 / 0.446** |

| Paired difference | Overall ΔMAP | Adjusted 97.5% interval |
| --- | ---: | ---: |
| Reranker − ProtLoom | +0.0166 | +0.0117 to +0.0216 |
| Reranker − MLP | +0.0073 | +0.0048 to +0.0098 |

The gain over ProtLoom was largest for NK (+0.0273), followed by LK
(+0.0194). For PK the estimate was +0.0031 and the pointwise 95% interval
included zero (−0.0027 to +0.0090). ProtLoom alone ranked new biological
process and cellular component terms better on PK.

### Quality of the first 20 results

| Method | Precision at 20 | Recall at 20 |
| --- | ---: | ---: |
| ProtLoom | 0.2408 | 0.5476 |
| MLP | 0.2414 | 0.5544 |
| Supported reranker | 0.2467 | 0.5666 |
| Unrestricted blend | 0.2467 | 0.5665 |

We ranked positive scores among the evaluated terms, breaking ties by
GO identifier. Precision uses 20 slots even for short lists. Recall uses
all new terms per query. With the same nine-cell averaging, allowing
unsupported terms did not improve the first 20 results. These are
descriptive metrics on the evaluation vocabulary.

### What does retrieval contribute?

| Scoring rule | Overall MAP | Candidate recall |
| --- | ---: | ---: |
| ProtLoom | 0.4298 | 0.8806 |
| MLP | 0.4391 | 0.9471 |
| MLP restricted to retrieved terms | 0.4390 | 0.8806 |
| Reranker restricted to retrieved terms | 0.4464 | 0.8806 |
| Unrestricted weighted average | 0.4471 | 0.9471 |

On the same candidate terms, adding the transfer score to the neural
score raised MAP by 0.0074. A wider vocabulary yielded the highest
numerical MAP but only 0.0007 more than the supported reranker. The
restriction costs 6.6 percentage points of candidate recall. This is
a material trade-off for exhaustive annotation. For a short ranked list
with traceable evidence, we prefer the supported reranker.

### Sensitivity to species and prior knowledge

*Arabidopsis* and fission yeast supplied 3,943 of 5,771 queries. When
we first averaged over the available knowledge–aspect combinations in
each species and then weighted species equally, MAP was 0.4140 for
ProtLoom, 0.4064 for MLP and 0.4189 for the reranker. The reranker led in
four species. ProtLoom led in worm and zebrafish. Some combinations had
only one query and zebrafish lacked LK cellular component queries.

A different question is how well each method performs at the observed
mix of queries in each species. Weighting species equally but leaving
that mix intact yielded 0.2501, 0.2416 and 0.2499, respectively. Under
this weighting, ProtLoom and the reranker were nearly tied. These
[species estimates](species.csv) are descriptive.

We also applied the fixed weights to the [earlier cohorts](earlier.csv).
On the original test, MAP changed from 0.5618 to 0.5704 for NK, 0.5572
to 0.5560 for LK and 0.2217 to 0.2126 for PK. On the earlier BP/CC
reserve, NK rose from 0.4671 to 0.4806 and LK from 0.5650 to 0.5708.
These familiar cohorts provide sensitivity checks. A universal gain for
partially annotated proteins is unsupported.

## Computational cost

| Method | Setup (s) | First query (ms) | Median (ms) | P95 (ms) | CPU time per query (ms) | Peak process memory (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ProtLoom | 4.91 | 265.1 | 16.90 | 48.38 | 65.28 | 937 |
| MLP | 1.18 | 14.9 | 1.36 | 3.95 | 2.69 | 271 |
| Reranker | 5.18 | 163.6 | 19.96 | 51.51 | 70.60 | 1,019 |

We profiled each method in a fresh process on an AMD Ryzen 5 4600H
running Windows 11. We took 20 queries from each of the nine cells,
shuffled them once and used the same order for all methods. We measured
a single first call, warmed each process on all 180 queries and then
timed three passes (540 calls). First-call times are single observations
and depend on lazy initialization and filesystem caches. The
[measurements](cost.csv) cover scoring and sorting with cached ProtT5
vectors. They exclude embedding generation, evidence display, network
traffic and cloud startup. Process CPU time sums work across threads.

Training the three classifiers took 531.35 wall seconds and 2,500.31 CPU
seconds with five training threads. Peak process memory was 964 MiB.
The saved weights, term identifiers and standardization statistics occupied
48.4 MiB. The reranker and MLP share this one training cost per reference
fit. We do not infer a cloud bill from these local measurements.

**Recommendation.** Use the supported reranker for the accuracy-focused
study. Use the MLP alone if inference throughput takes priority over
reference evidence. The deployed transfer rule remains appropriate when
supervised training is unavailable. These weights were fitted to an
experimental reference and are not interchangeable with the live Swiss-Prot
snapshot. A deployment would require matching the training reference to the
service and protecting existing annotations from inclusion in their own
training examples.

## Study design

We used the [CAFA5 evaluation archive](https://doi.org/10.5281/zenodo.22381862)
and the [previously frozen four-species reference](../transfer). The reference
retained 50,993 vectors after excluding the earlier study proteins and exact
copies. Reference annotations were restricted to 1 January 2023. The query
knowledge state was taken at 14 August 2023 and the outcomes were recorded
through March 2025.

We selected six eukaryotes outside the reference species. We removed
earlier evaluation accessions, sequences longer than 4,000 residues and
exact sequence matches to the reference. We screened 6,996 candidates
against the 3,320 earlier study proteins and against one another using
[DIAMOND](../validation/cohort.py) in very sensitive mode. Hits required
at least 30% identity, 70% coverage of both sequences and E ≤ 0.001.
We retained the first eligible protein in deterministic hash order.
Nonidentical homologs in the training reference remained eligible.

| Organism | Proteins | NK queries | LK queries | PK queries |
| --- | ---: | ---: | ---: | ---: |
| *Arabidopsis thaliana* | 1,931 | 566 | 374 | 1,599 |
| *Schizosaccharomyces pombe* | 1,059 | 48 | 267 | 1,089 |
| *Drosophila melanogaster* | 740 | 58 | 72 | 864 |
| *Caenorhabditis elegans* | 402 | 39 | 38 | 380 |
| *Danio rerio* | 172 | 26 | 3 | 147 |
| *Dictyostelium discoideum* | 167 | 27 | 11 | 163 |

A protein may contribute several aspects. NK denotes no experimental
annotations in any aspect. LK denotes annotations only in other aspects.
PK denotes known terms in the requested aspect. Only new terms were scored.
The test targets and species were held out of classifier training and
weight selection. The historical source is shared with earlier studies.
Swiss-Prot sequences and embeddings were assembled later, and protein
language model pretraining may include these sequences. This retrospective
analysis does not establish performance on unseen families or future releases.

## Models

All methods used the same normalized ProtT5 vectors. **ProtLoom** used
the [current transfer rule](../../docs/method.md), including the whitening
step for NK and LK and the annotation vote for PK. **MLP** used three
separate classifiers with 512 hidden units, layer normalization, ReLU
and dropout of 0.3. We used the [fixed training schedule](../validation/mlp.py)
for 20 epochs with seed 0. Each model learned only from reference proteins
annotated in its aspect. The models had 4,675 MF, 14,645 BP and 1,907 CC
outputs. Dates, ontology, query masks and exclusion rules were shared.

Combining a neural predictor with similarity transfer has precedents such
as [DeepGOPlus](https://academic.oup.com/bioinformatics/article/36/2/422/5539866).
Here the primary question is whether neural scores improve the ordering
of terms for which ProtLoom can name supporting proteins. For transfer
support $T$ and MLP score $M$, the reranker uses

$$
S(q,t) = \mathbf{1}[T(q,t)>0] \big[(1-\alpha)T(q,t)+\alpha M(q,t)\big].
$$

The indicator preserves the set of supported candidates. Reference proteins
explain the transfer component and candidate inclusion. They cannot explain
the MLP contribution. Scores are uncalibrated.

We chose a single weight on the [original selection split](selection.json)
of 437 proteins and 559 queries. For MLP weights of 0.25, 0.50 and 0.75,
mean MAP was 0.4438, 0.4465 and 0.4476. We fixed 0.75 before scoring the
six-species test. Two diagnostics used the same inputs. The masked MLP
uses only neural scores on supported terms. The unrestricted blend admits
terms without a retrieved supporting protein.

## Analysis

We propagated scores to GO ancestors, removed roots and known terms and
restricted the evaluation to the CAFA5 terms of interest. True terms
outside the classifier vocabulary still count as missed positives.
[Average precision](../metrics.py) groups ties. Fmax maximizes protein-level
F1 over the same 999 thresholds in each knowledge group and aspect.
Each overall score gives equal weight to all nine group–aspect combinations.
This prevents the 2,429 PK biological process queries from dominating
the comparison. Individual proteins contribute equally within each cell.

We drew 5,000 paired bootstrap samples of proteins within species, preserving
all queries from each protein. The two overall MAP comparisons of the
reranker against ProtLoom and MLP use Bonferroni-adjusted 97.5% percentile
intervals. Other MAP intervals are descriptive 95% intervals. Fmax is
secondary. The intervals condition on a single fitted MLP and cannot
measure training-seed uncertainty. The [per-query table](targets.csv) gives
AP for each method. [All scores](scores.csv) include candidate recall and
differences calculated before rounding.

## Reproduction

Use Python 3.12 and the [retrieval study inputs and outputs](../transfer#reproduction)
including the frozen selection cases and component scores. The six-species
cohort also needs the full reviewed Swiss-Prot FASTA and published
per-protein HDF5 archive described in the [CAFA5 preparation](../cafa5#reproduction).
Run from the repository root with a clean `data/fusion` directory.

```sh
uv sync --frozen --extra model
export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
uv run --no-sync python -m benchmarks.fusion.select
uv run --no-sync python -m benchmarks.fusion.train
uv run --no-sync python -m benchmarks.fusion.cohort
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
uv run --no-sync python -m benchmarks.fusion.predict
for method in mlp protloom fusion
do
  uv run --no-sync python -m benchmarks.fusion.predict --profile "$method"
done
export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
uv run --no-sync python -m benchmarks.fusion.report
uv run --no-sync python -m benchmarks.fusion.sensitivity
```

The [manifest](manifest.json) records training times, model dimensions and
input hashes. Full weights and prediction arrays stay local. We checked
the NumPy scorer against saved PyTorch scores on 54 earlier proteins
(maximum absolute difference below 0.000001). Across nine earlier queries,
the transfer scorer returned the same candidate sets as the application
with score differences below 0.000002.
