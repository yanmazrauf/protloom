# Prediction method

The MCP service and research runner share the engine in `src/protloom/engine`.
The [method configuration](../configs/method.toml) contains the defaults. Tune these
settings on validation data and freeze them before held-out evaluation.

## Flow (`engine/pipeline.py`)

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
5. **Selection**. Quotas are allocated by largest remainder over budget B=512. Within each
   pool, rows are ranked by `R = w_s·S + w_a·A + w_f·F + w_e·E` with deterministic hash
   tie-breaks. Caps apply: at most 16 rows per protein (shared by identical sequences) and
   at most max(4, ⌈2B/|C|⌉) rows per term. A default 1:1 positive:negative target is
   backfilled across pools, and shortages are logged. Policy weights:
   - *adaptive*: pool weights `[0.2+0.8s, 0.9k, 0.4+0.7(1−s)]` with a 10% floor on the
     function pool; relevance weights `normalize([pool weights…, 0.3])`.
   - *function_conditioned*: equal pool and relevance weights, independent of k and s.
   - *fixed*: seeded random, class-stratified sample from the union of pools.
   - *nearest*: sequence pool ranked by S.
6. **Features** (`engine/features.py`). There are 53 protein descriptors (log length, 20
   amino-acid fractions, 32 PCA components fitted on reference vectors only) and 22 pair
   features: neighborhood, function, visible-knowledge and missingness flags. The builder
   is identical for context and query rows. Evidence presence is encoded the same way in
   both. Evidence reliability still informs adaptive selection through the knowledge scalar.
7. **Prediction** (`engine/predictor.py`). Candidate terms for one aspect are scored
   together using the selected context rows. The official `TabICLClassifier` is created
   fresh per fit. The scorer reuses the digest-verified weights within a worker and
   discards fit-specific preprocessing after each call. The raw score is the probability
   of class `1`, located through `classes_`. PU bagging (`pu_bags`) averages independent
   unlabeled subsamples. Scores propagate to scored ancestors as the maximum of their
   descendants. Results retain the raw score and flag propagation. Model scores rank
   candidates and are uncalibrated. The research evaluator can choose a release threshold
   on a separate development run and measure its precision and coverage on the holdout.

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
    the pilot value 0.3 is provisional, not tuned.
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

See [Evaluation](evaluation.md) for the metrics, retrospective checks and synthetic
example. Both the service and the research runner use the same feature builder.

## Implementation boundaries

- **Prototype availability.** Holding out context proteins can leave rare terms below the
  minimum prototype support. Report the share of query candidates with a missing prototype
  by GO aspect and reference support in the yeast pilot.
- **Residual asymmetry.** A positive reference row loses at least one asserted
  annotation, the hidden target, so its visible count is slightly lower than a comparable
  negative's. This mirrors the temporal setting, but it should be checked in the pilot, for
  example by comparing feature distributions by class.
- **Annotation display.** Live annotations come from QuickGO. Isoform accessions are not
  resolved automatically; users provide the isoform sequence instead.
- **Selector comparisons.** The standard configuration retains the adaptive `legacy`
  selector pending a held-out comparison with shared target statistics. The `coverage` arm scores a bounded pool
  by relevance, maximum nonnegative embedding cosine to selected proteins, and
  diminishing coverage of candidate/label strata. A row with multiple source memberships
  consumes one quota. The `mmr`, `adaptive_redundancy` and `fixed_coverage` controls
  use the same pool. No held-out accuracy benefit has been established.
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
