# Method implementation notes

This file maps the specification (§5) to code and records deliberate choices and
deviations. The numeric defaults are provisional starting points
(`configs/method.toml`). Tune them on validation data only, and freeze them before the
held-out evaluation.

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
4. **Pools and labels** (`engine/context.py`, `engine/labels.py`).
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
   is identical for context and query rows.
7. **Prediction** (`engine/predictor.py`). The official `TabICLClassifier` is created
   fresh per call with a local, digest-verified checkpoint. The score is the probability
   of class `1`, located through `classes_`. PU bagging (`pu_bags`) averages independent
   unlabeled subsamples. Scores propagate to scored ancestors as the maximum of their
   descendants; raw scores are kept and propagation is flagged.

## Leakage controls (tested in `tests/test_engine.py`)

- The visible knowledge of a reference row hides every asserted annotation that entails
  the target. Its closure is then recomputed from what remains. The mask depends only on
  `(seed, protein, aspect)` and per-term hashes.
- All target statistics are leave-out with respect to the row's protein and the excluded
  rows: prototype sums and support, term counts, frequency/IC denominators and
  co-occurrence. Prototypes subtract exact sums; counts subtract exact memberships.
- `test_hidden_label_cannot_change_reference_features` builds two snapshots that differ
  only in one annotation. It asserts that the feature vector of that row is identical in
  both.
- Neither the knowledge scalar k nor any calibration constant is a feature; they affect
  allocation only.

## Multi-evidence boundary (addendum v1.2)

Every candidate source now emits typed `EvidenceRecord`s (`engine/evidence.py`): source,
GO term, score, score kind, rank, source version, supporting accessions and limitations.
Reciprocal rank fusion and the per-source quota are unchanged; they consume the ranked
column lists of each source, so fusion cannot see raw scores of different kinds.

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
- **Default path unchanged.** `tests/fixtures/golden_default_path.json` stores outputs from
  before v1.2 for 12 cases. Tests require identical candidates, provenance, context and
  ordering across distinct golden scores. Native BLAS differences allow one unit in the
  sixth decimal of the test scorer and permutations within a recorded tie.

Research arms are named `<policy>[+structure-fixed|+structure-adaptive][+generative]`
(`research/runner.py`). Each run writes `candidates/<method>.tsv`, records channel status
per target, and the evaluation reports channel availability and per-source candidate
recall over all targets and over the eligible subset. CAFA reports include weighted
F-max and S-min when the official evaluator receives an information-accretion
table. S-min is omitted per method and aspect when the evaluator did not compute it.

A run using the official target files with a reference reconstructed from a newer
GOA release is a retrospective comparison. Record the GOA and sequence source
releases and the cutoff alongside the official evaluator and target data version.

## Deviations and open points

- **Cross-fitting.** Exact leave-one-out (spec-permitted) replaces group cross-fitting.
  Homolog-level grouping is applied only to identical sequences. A homology-controlled
  benchmark (MMseqs2 identity strata) is a separate research protocol that has not been
  implemented yet.
- **Residual asymmetry.** A positive reference row loses at least one asserted
  annotation, the hidden target, so its visible count is slightly lower than a comparable
  negative's. This mirrors the temporal setting, but it should be checked in Pilot 1, for
  example by comparing feature distributions by class.
- **NetworkX not used.** Ontology closure uses plain dictionaries with cached ancestor
  sets, which is simpler and faster. The ontology code needs no graph library.
- **Annotation display.** Live annotations come from QuickGO. Isoform accessions are not
  resolved automatically; users provide the isoform sequence instead.
- **Neighbor features** are computed on the fly per request (cached within the request).
  Precomputed reference neighbor lists are a candidate optimization once profiled.
- **TypeScript 5.9** is used for the UI. TypeScript 7.0 (the native compiler) was
  available but not needed.
- **Selector comparisons.** The standard deployment retains its golden-tested adaptive
  allocation. The v1.2 evidence pilot uses the `coverage` arm to score a bounded pool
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
- **ESM-C** embedding evidence is deferred, following the addendum's pilot order.
- **ProDiT** (generative source) artifacts, license and contents have not been verified.
  The generative channel therefore has no production catalog and stays fail-closed. Only
  synthetic catalogs are used, and only in tests.
