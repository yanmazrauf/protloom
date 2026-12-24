# Prediction method

The MCP service and research runner share the engine in `src/protloom/engine`.
The [production settings](../configs/method.toml) define a single prediction method.
For each GO aspect, it selects reference examples according to the query's
annotations and sequence similarity. The two TabICLv2 estimators use the
same examples and candidate terms. The final ranking gives equal weight to
each available source of support from TabICLv2, protein sequences and known GO terms.

## Prediction workflow

1. **Request state** (`engine/request.py`). Each request pins one snapshot. *Excluded
   rows* are the query accession, every reference protein with an identical sequence, and
   in research mode the evaluated protein. They are never neighbors, context rows or
   contributors to any statistic.
2. **Knowledge** (`engine/knowledge.py`). Visible positives K come from policy-positive
   observed annotations plus user assumptions, closed under `is_a`/`part_of` with roots
   removed. The per-aspect category follows CAFA: NK, LK or PK.
   `k = min(1, log(1+n)/log(1+n_ref))·e`, where `n` counts non-redundant terms in the
   aspect, `n_ref` is the 90th percentile per annotated reference protein (from the
   snapshot calibration) and `e` is the mean evidence reliability.
   `s` is the top eligible-neighbor cosine rescaled between the reference 10th and 90th
   percentiles.
3. **Candidates** (`engine/candidates.py`). Three sources each contribute their top 64:
   similarity-weighted neighbor labels from 128 neighbors, leave-out prototype cosine, and
   smoothed co-occurrence with the 20 most specific visible terms plus ontology children of
   visible leaves. They are fused by RRF (k=60) with a per-source diversity quota, up to
   128 candidates. Known closure, roots and terms under a query NOT annotation are removed
   from the novel pool.
4. **Pools and labels** (`engine/context_pool.py`, `engine/labels.py`).
   - The *sequence* pool pairs query neighbors with candidates.
   - The *annotation* pool pairs proteins sharing the 8 most specific visible terms with
     candidates.
   - The *function* pool takes, per candidate, 8 positives (preferring non-neighbors) and
     8 unlabeled proteins studied in the aspect.

   Pairs are deduplicated by `(protein, term)`. Labels are POSITIVE (propagated policy
   positive), UNLABELED or EXPLICIT_NOT. EXPLICIT_NOT pairs and excluded rows are dropped.
   An unlabeled pair becomes a provisional negative only if its protein has a policy
   positive in the same aspect.
5. **Selection**. Quotas are allocated by largest remainder over budget B=256. Within each
   pool, rows are ranked by `R = w_s·S + w_a·A + w_f·F + w_e·E` with deterministic hash
   tie-breaks. Caps apply: at most 16 rows per protein (shared by identical sequences) and
   at most max(4, ⌈2B/|C|⌉) rows per term. A default 1:1 positive:negative target is
   backfilled across pools, and shortages are logged. The adaptive pool weights are
   `[0.2 + 0.8s, 0.9k, 0.4 + 0.7(1 − s)]`. The function pool has a 10% minimum
   share. Relevance weights normalize the three pool weights and an evidence
   weight of 0.3. S measures sequence similarity, A measures overlap in visible
   GO terms, F measures candidate suitability and E represents label evidence.
6. **Features** (`engine/features.py`). There are 53 protein descriptors (log length, 20
   amino-acid fractions, 32 PCA components fitted on reference vectors only) and 22 pair
   features: neighborhood, function, visible-knowledge and missingness flags. The builder
   is identical for context and query rows. Evidence presence is encoded the same way in
   both. Evidence reliability still informs adaptive selection through the knowledge scalar.
7. **Prediction** (`engine/predictor.py`). Candidate terms for one aspect are scored
   together using the selected context rows. The official `TabICLClassifier` is created
   fresh per fit. The scorer reuses the digest-verified weights within a worker and
   discards fit-specific preprocessing after each call. The positive class is
   identified through `classes_`. The default uses one context sample.
8. **Label transfer and ranking** ([ranking.py](../src/protloom/engine/ranking.py)).
   Before truncation, the engine takes the union of the TabICLv2 candidates and
   eligible terms supported by either set of reference proteins. A term can
   therefore appear even when it missed the 128-term model shortlist.
   The same exclusions for known terms, negative assertions and incompatible
   taxa apply. The engine abstains when it cannot construct a valid context.

### Score definition

Let $y_{it}$ indicate whether protein $i$ carries term $t$ after propagation.
Each transfer channel returns the fraction of its weight that supports $t$.

$$
V(q,t) = \frac{\sum_i w_i y_{it}}{\sum_i w_i}
$$

Both channels exclude the query and exact sequence matches. They use only
proteins with experimental annotations in the requested aspect.

- **Sequence.** Among the 128 nearest ProtT5 vectors, retain positive cosines
  $s_i$ and weight each eligible protein by $\exp((s_i-\max_j s_j)/0.04)$.
  Subtracting the maximum keeps the exponent bounded. The temperature
  concentrates weight on close matches while allowing a wider pool of terms.
- **Annotations.** Compare the query`s visible terms with each reference
  protein`s propagated annotations across all three aspects. Use the
  [simGIC](https://doi.org/10.1186/1471-2105-9-S5-S4) similarity as the
  weight for up to 128 proteins with the highest positive overlap.
  For sets $Q$ and $R_i$ the weight is
  $\sum_{u\in Q\cap R_i} I(u) / \sum_{u\in Q\cup R_i} I(u)$.
  Here $I(u)=\log_2((N+1)/(n_u+1))$, where $N$ counts annotated proteins
  in the aspect of $u$ and $n_u$ counts those carrying $u$. Both counts
  exclude query matches. Terms absent from the reference vocabulary are
  omitted. A zero denominator gives zero overlap.

The tabular score $T(q,t)$ is the largest model score for $t$ or a scored
descendant within the eligible union. Let $A$ denote the transfer channels
with positive total weight for this query and aspect. The final score is

$$
S(q,t) = \frac{T(q,t)+\sum_{a\in A}V_a(q,t)}{1+|A|}.
$$

An available channel gives zero to a term it does not support. A channel
with no eligible neighbors drops out for every term. The API reports
`tabicl_score`, `neighbor_score` (sequence), `annotation_score` and `score`.
The `raw_score` precedes ancestor propagation and `propagated` marks an
inherited tabular score. Ties break by GO identifier. These correlated
scores express ranking priority and have no probability calibration.

## Leakage controls (tested in `tests/test_engine.py`)

- The visible knowledge of a reference row hides every asserted annotation that entails
  the target. Its closure is then recomputed from what remains. The mask depends only on
  `(seed, protein, aspect)` and per-term hashes.
- The selected context proteins, their exact sequence matches and the request's excluded
  proteins are held out of a shared statistical reference per GO aspect. This reference
  supplies prototype sums and support, term frequencies, IC denominators and co-occurrence
  for every context bag and for the query. Per-row leave-one-out counts would otherwise give
  positives and unlabeled examples for a given term different counts purely because of their labels.
- `test_hidden_label_cannot_change_reference_features` builds two snapshots that differ
  only in one annotation. It asserts that the feature vector of that row is identical in
  both.
- `test_mixed_labels_and_query_share_target_statistics` verifies matching frequency,
  specificity and prototype support across all three row roles for the same term.
- Neither the knowledge scalar k nor any calibration constant is a feature; they affect
  allocation only.

## Optional evidence

Each candidate source emits typed `EvidenceRecord`s (`engine/evidence.py`): source,
GO term, score, score kind, rank, source version, supporting accessions and limitations.
Reciprocal rank fusion combines the ranked lists within candidate limits.

- **Optional channels** (`structure`, `generative`) are resolved once per snapshot and
  artifact version (`resolve_optional_evidence`, cached on the snapshot). Resolution never
  raises; each request reports one `ChannelReport` per channel with status `disabled`,
  `available`, `unavailable` (no data for this query), `ineligible` (nothing passed the
  filters), `budget_blocked` or `failed`. A missing optional channel never blocks a
  prediction.
- **Artifacts** live at `<root>/artifacts/<kind>/<version>/` outside snapshots, keyed by
  accession and sequence hash, with a checksummed manifest. They are immutable once
  written (staging directory, then rename).
- **Structural evidence.** AlphaFold DB models are kept only when their full-length
  sequence exactly matches the snapshot sequence. Foldseek all-vs-all hits pass
  `prob >= 0.5`, `alntmscore >= 0.5` and `min(qcov, tcov) >= 0.5`; the evidence score is
  `prob * min(alntmscore, 1)`, at most 32 neighbors per protein. The loader accepts up
  to 0.01 of Foldseek TM-score overshoot. A query gets structure evidence
  only when its sequence is identical to a snapshot protein that has a model; arbitrary
  user sequences are never folded or sent anywhere.
  - As a candidate source, structural neighbors' labels are ranked by summed scores.
  - In context selection the relevance of rows with a structural neighbor score `T` is
    blended as `R' = (1 - λ) R + λ T`; rows without structure keep `R`. In `fixed`
    integration `λ = weight`; in `adaptive` integration `λ = weight × q`, where `q` is the
    mean of the query's top-5 structure scores. The weight defaults to 0 (disabled) and
    the temporal evaluation uses no structural evidence.
- **Generative enrichment** is experimental and off by default at two levels: the server
  flag `PROTLOOM_GENERATIVE_ENRICHMENT` (capability) and the per-request
  `generative_enrichment` toggle. It reads a vetted catalog of per-GO vectors in the
  encoder's space and proposes at most `min(max_terms, per_source)` candidate terms by
  cosine. The eligibility policy (`generative-eligibility-v2`) fails closed and excludes
  toxin activity (GO:0090729), interspecies interaction (GO:0044419) and their
  descendants. No generator runs in the product: there is no endpoint, and nothing is
  sent to an external model. Results always carry `requested_mode` and `effective_mode`;
  comparisons require the same effective mode.
- **Default-path regression fixture.** `tests/fixtures/golden_default_path.json` records
  the synthetic test scorer's outputs for 12 cases with optional evidence
  disabled. The test checks term IDs, evidence origins, context counts and ranking.
  Native BLAS differences allow one unit in the sixth decimal of the score and
  permutations within a recorded tie.

## Research evaluation

The [validation study](../benchmarks/validation) uses the production engine
and measures each channel's contribution by recombining the component
scores on the same predictions. The [evaluation guide](evaluation.md)
identifies the historical studies and their code revisions.

## Implementation boundaries

- **Prototype availability.** Holding out context proteins can leave rare terms
  below the minimum support required to compute a prototype.
- **Residual asymmetry.** Hiding an asserted target can leave a positive example
  with fewer visible annotations than a comparable unlabeled example.
- **Annotation display.** Live annotations come from QuickGO. Isoform accessions are not
  resolved automatically; users provide the isoform sequence instead.
- **Taxon checks.** During preparation or sync, place pinned computed GO constraints,
  GO taxon groupings, NCBI nodes.dmp and merged.dmp alongside go-basic.obo.
  `taxonomy-sources.json` maps each full filename to its HTTPS source URL (`url`),
  ISO release date (`release`) and SHA-256 (`sha256`). GO releases must agree with the
  ontology. When the archive date differs from the OBO data version, provide
  `ontology_sha256` from that archive's go-basic.obo for both GO sources. A cutoff excludes later tables. Checks apply to resolved reference taxa
  with complete lineages. Older snapshots report unknown compatibility.
- **Artifact admission.** A catalog must match the GO release, encoder fingerprint,
  label policy and individually reviewed terms. Product snapshots also require an
  approved artifact. Historical arms require a dated evidence artifact within the
  cutoff. The explicitly retrospective research configuration allows later evidence.
- **Structure experiments are retrospective.** AlphaFold DB is a current release, so
  structural evidence is not time-blind in temporal benchmarks. Results must be reported
  as such.
- **Generative catalogs.** Serving has no approved catalog. Tests use synthetic catalogs.
