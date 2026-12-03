# ProtLoom — Method and Product Upgrade

**Implementation addendum to `PROJECT_SPECIFICATION.md` v1.0**

Version 1.1 · 2 December 2026

Knowledge-adaptive, function-conditioned and biologically diversity-aware tabular in-context learning for protein function prediction under incomplete biological knowledge.

## 1. Read first: execution and migration contract

The original specification remains authoritative except for the explicit changes in this addendum. This is an incremental implementation assignment for an existing, possibly partially implemented repository, not a greenfield redesign. Read both documents in full. Inspect the current branch, worktree, tests, package locks, actual engine entry points and implementation progress. Preserve uncommitted owner work and existing behavior outside this delta. Reuse working modules and data contracts; do not recreate the repository, replace the stack, reset Git history, duplicate the engine or regenerate the UI. If implementation is in progress, incorporate the changes into the remaining stages and migrate completed components narrowly. If an existing design differs from the old proposed file layout, prefer its coherent implementation over renaming files for cosmetic conformity.

Implement and test all mandatory changes locally. Where a real model, historical data, external authentication or cloud budget is unavailable, implement the real path and report the exact unverified check. Do not stop at an architecture proposal or add production stubs. Do not run paid compute, enable public GPU access, change billing settings or publish the repository. The original zero out-of-pocket product budget, private GitHub authorization, owner approval gates, security and license requirements remain unchanged. Use existing authenticated environments, never put tokens in this document or source code.

Do not optimize for the number of technologies or for appearing sophisticated. Optimize for an identifiable scientific contribution, controlled experiments, biological correctness, small maintainable modules and a quiet, useful MCP application.

### Decision register

| Change | Status | Implementation boundary |
|---|---|---|
| Biological diversity and candidate coverage in adaptive selection | Required; primary new method hypothesis | Extend existing context selector, NumPy + existing reference data |
| Taxonomic compatibility | Required biological safeguard, not claimed novelty | Existing ontology/data and candidate/ranking logic |
| Evidence support and selective prediction | Required honest support metadata; validation-gated filtering | Existing ranking/output and research evaluation |
| Query-adaptive context size | Research-only, default off until validated | Same selector with a bounded budget policy |
| TabDPT | Research-only comparator, conditional on usable compatible checkpoint/API/license | Existing research adapter boundary; no serving dependency |
| ProtSent, GO text embeddings, multiple production encoders | Deferred, not implementation tasks | No new model downloads or modules |
| GraphRAG, external vector DB, agent frameworks, structure models, additional hosting | Out of scope | Do not introduce |

Production remains ProtT5 + FAISS + DuckDB + GO graph + frozen TabICLv2, exposed by FastMCP and the existing embedded React/TypeScript view, hosted on Modal when approved. Research uses the same scientific core with pinned historical snapshots. One product, one codebase, one production model path.

## 2. Scientific position and scope (extends original §§2, 5)

The hypothesis is now more specific: **at the same candidate and context budgets, a function-conditioned selector that jointly accounts for visible biological knowledge, protein redundancy and underrepresented candidate functions improves prediction of missing GO annotations relative to fixed, similarity-only and generic diversity-based selection.** This is a proposed contribution, not an established improvement or a first-ever claim. The primary evaluation is actual CAFA partial-knowledge (PK) targets; NK/LK, rare terms and remote homologs remain important secondary analyses.

The distinctive scientific object is the construction of a labeled protein–GO context under incomplete annotations. General adaptive retrieval, MMR, diversity-aware selection, coverage objectives and shot selection are existing research ideas. Neither their combination nor a new name establishes novelty. The contribution must be supported by controlled comparisons against generic diversity selection and against v1 knowledge adaptation. Taxon filtering is biological quality control, and selective release is a reliability analysis; neither should inflate the novelty claim. A second TFM tests transferability, not the definition of the method.

Use the original three candidate sources and RRF, knowledge-state definition, GO aspects, label/evidence policy, leakage-safe feature schema, reference snapshot, and fixed-model inference. User assumptions remain separate from verified annotations; neither is ground truth for hidden targets. Never expand the scope to zero-shot unsupported GO terms or causal discovery. Return unsupported terms/contexts honestly.

```text
Query + visible knowledge + pinned reference snapshot
  -> protein resolution and ProtT5 representation
  -> neighbor / prototype / annotation candidate sources
  -> taxon compatibility + bounded rank fusion
  -> eligible protein–GO row pools and simulated visible knowledge
  -> knowledge-adaptive allocations + biological coverage/diversity selection
  -> identical leakage-safe context/query features + provisional label policy
  -> frozen TabICLv2 per aspect
  -> valid GO propagation + final taxon check + known-term exclusion
  -> ranked scores, observed evidence and validated optional selective release
  -> existing compact MCP analysis view
```

No additional service or model in this production flow. The research-only budget policy, model comparator and ablation controls are internal configurations, not public user-facing options.

## 3. Primary method: biological coverage-aware adaptive selection

This section replaces the final selection rule in original §5.5 and extends §5.4. Retain its original candidate budgets, knowledge state `k`, neighborhood strength `s`, raw source allocations, largest-remainder quotas, relevance `R`, positive/unlabeled sampling policy and initial fixed `B=512` rows per aspect (256/512/1024 are validation-only alternatives). Retain v1 selector as a comparator with its simple diversity/cap rule, not a second production pipeline. Reuse a single pool builder, eligibility filter, feature builder and inference adapter.

### 3.1 Row pool and eligibility

A row `i=(p,g)` contains a reference protein and candidate GO term, eligible positive or provisional negative label, source memberships (sequence, annotation, function), reference vector, simulated visible annotations and provenance. Target labels may be used for supervised selection/balancing only. They never enter features or query evidence. Use the same preselected finite row universe for controlled selector comparisons, with seeded provisional-negative sampling performed before selection. Deduplicate by `(protein_id, go_id)`; one row consumes one budget slot even if it belongs to several sources. No self rows, prohibited sequence duplicates, future evidence or hidden labels. Respect original cross-fitting/leave-one-out requirements for prototypes, neighbor features, co-occurrences and PCA. Mask the target and all annotations that entail it; simulate visible knowledge without using the hidden class to choose the mask. Do not use a target-derived statistic as a proxy for a hidden label.

Keep per-source caps, per-protein/per-term concentration caps and label strata constraints explicit. The original source quotas are allocation targets, not independent overlapping totals. Assign each selected row to one eligible source bucket, choosing a deterministic feasible bucket with remaining quota; record all memberships separately. Backfill shortages without duplicating rows. Prefer a feasible mixed-label context over mechanically satisfying a quota. If both classes cannot be supported or a candidate lacks any eligible positive reference support, use original insufficient-context/unsupported semantics rather than inventing labels or scores.

### 3.2 Selection objective

Select rows greedily from the bounded eligible pool. Given already selected rows `C`, score each remaining feasible row by:

```text
J(i | C,q) = R(i,q) - lambda(q)*D(i,C) + mu(q)*G(i,C)
```

`R` is the original normalized relevance score (§5.5, range [0,1]) combining sequence similarity, visible-annotation overlap, function-conditioned suitability and label evidence reliability. Normalize weights over available signals only. Evidence reliability is for sampling, never a feature proxy for the target. Unavailable knowledge is not verified absence. Keep relevance the anchor of selection; do not turn the selector into pure diversity maximization.

`D` is biological redundancy, computed from existing normalized ProtT5 vectors. A simple required starting implementation:

```text
D(i,C) = max over j in C of max(0, cosine(z_p(i), z_p(j)))
D(i,empty) = 0
```

Exact same-protein rows for different functions have redundancy 1, but may still be selected subject to caps and functional coverage. Embedding similarity is not family membership or sequence identity. If reliable precomputed sequence clusters already exist, use them for optional concentration caps and diagnostics. Do not make MMseqs2 or a new clustering job a production prerequisite. Do not claim family diversity from an embedding-only measurement; assess sequence-cluster diversity independently in research. Maintain incremental max-similarity state so the selector does not materialize an all-reference pairwise similarity matrix. Use batched NumPy operations on the bounded pool, exploiting repeated protein IDs. Pre-profile before adding ANN or parallel infrastructure.

`G` is a diminishing marginal gain for coverage of candidate-specific label strata. Let `n_C(g,l)` be the count of rows already selected for candidate `g` and label stratum `l` (positive or provisional negative), and `u(g,l)` the eligible row availability for that stratum. Define `f_g` as the eligible reference positive-protein count from the pinned reference, not test prevalence. Set `r_g` to the percentile rank of inverse frequency `1/sqrt(max(f_g,1))` among supported candidates in that aspect, scaled to [0,1]; ties deterministic, all-equal frequencies give `r_g=0`. Let `h_g` be normalized fused candidate relevance (use rank percentile if raw fusion scores are not comparable, define ties and empty pools). A bounded initial marginal gain is:

```text
w_g = 0.5*h_g + 0.5*r_g
G(i,C) = w_g / (1 + n_C(g_i,l_i))   if u(g_i,l_i)>0, else 0
```

This is the marginal gain of a weighted harmonic coverage objective; it favors relevant, rarer candidates that lack supervised context support without treating unlabeled rows as confirmed negatives. Coverage is a property of reference learning rows, not knowledge of the query's true functions. Do not force a positive query prediction because its candidate is rare. Require a relevance threshold or bounded top-ranked pool (same rule for all controlled selectors); use validation to decide whether an explicit threshold is beneficial. Unsupported candidates receive no artificial coverage. Retain class-balance constraints from v1 and report actual positive/provisional-negative counts. Do not guarantee a positive and negative row for every term if the budget cannot support it; report the uncovered strata and leave the budget intact.

A small bounded starting policy for the two new weights:

```text
rho = average positive cosine of each unique eligible protein to its
      closest OTHER unique eligible protein (bounded pool only)
lambda(q) = lambda_max * rho
mu(q)     = mu_max * (0.5 + 0.5*(1-s))
initial lambda_max = 0.25; initial mu_max = 0.25
```

Use `rho=0` when fewer than two distinct eligible proteins exist. Calculate it once per aspect from a deterministic capped sample of at most 256 unique eligible proteins if needed; record sample size/seed. Use original `s` and missingness policy; for missing neighbor support use `s=0` only with an explicit missing flag. This formula is a proposed pilot heuristic, not published or validated; tune a small predeclared grid on validation only (e.g. 0, 0.125, 0.25, 0.5 for each maximum in a targeted sweep, not an unrestricted full factorial). Keep v1 source adaptation via `k,s`. `lambda=mu=0` recovers the same relevance ranking given identical allocation/caps/ties; retain exact legacy v1 separately if its previous diversity rule differs. A fixed diversity control uses a constant lambda tuned on validation with `mu=0`; a fixed coverage control uses the same objective with fixed weights and source quotas. This distinguishes generic diversity from biological coverage and adaptive allocation.

### 3.3 Algorithm contract

1. Build and deduplicate eligible pools under identical candidate, feature and label policies.
2. Compute source quotas, row relevance, candidate weights and query-specific coefficients. Stable canonical IDs break ties.
3. At each selection step evaluate feasible remaining rows against current redundancy and marginal coverage; apply source and class constraints, choose the best, update state, and debit exactly one source quota.
4. Relax only documented soft quotas when a pool is exhausted; do not relax exclusion, label validity, hard budget, taxon policy or anti-leakage rules. Return actual smaller context if no feasible row remains. Require both binary classes for inference.
5. Build the same feature schema and pass selected context plus candidate query rows to TabICLv2. No new per-GO model calls. Capture aggregate diagnostics and versioned method/config in the existing analysis metadata.

Implement with ordinary functions and arrays in the existing selector/sampling modules. Avoid a generic optimization framework, a learned gating network, a new embedding store or an optimizer dependency. A simple vectorized greedy loop is sufficient. Measure selector wall time and memory before considering acceleration. Do not fit a new neural model.

Required diagnostics (internal/research): pool and actual selected rows, unique proteins, source allocations/shortages, positive/provisional-negative counts, candidate coverage and label-stratum coverage, duplicate/protein concentration, redundancy, coefficients, selector time and seed. UI exposes only useful aggregate context evidence if needed, not these internal knobs. Method version and policy values must be reproducible. Freeze the chosen configuration before the final test.

## 4. Biological validity: taxonomy constraints

Extends original §§4, 5.3, 5.8 and 6. Use versioned official GO computed taxon constraints, associated taxon group definitions where required, and a compatible pinned NCBI taxonomic lineage/merged-ID mapping (or already available authoritative equivalent). GO constraints can include inherited rules and grouped taxa; inspect official semantics and actual released artifact format. The small `go-basic.obo` alone must not be presumed sufficient. Keep only required derived data in the existing snapshot/DuckDB; a small `go_taxon_constraints` table plus compact lineage/group representation is sufficient. No third-party service, taxonomy server or FunTaxIS dependency is required. Record source URL, release, checksum, semantics version and coverage in the manifest. Historical research may use only constraint/taxonomy information admissible at its cutoff. If historical rules are unavailable, disable the filter for all comparable historical runs and report the limitation, rather than borrow later knowledge.

Return a tri-state decision for `(go_id,taxon_id)`: `compatible` (no demonstrated violation under resolved constraints, not positive evidence), `incompatible` (definite violation), or `unknown` (missing taxon, incomplete mapping/rules, unresolved group or conflict). Resolve ancestry including the taxon itself; `never_in_taxon` applies to descendants; `only_in_taxon`/`in_taxon` must honor the official scope, grouping and logical semantics, not naive string equality or conjunction of alternative taxa. Test groups, aliases, descendants, obsolete terms and mixed constraints. Do not infer organism from sequence similarity or name alone. Raw sequence without trusted organism remains unknown. Preserve original known annotations with provenance even if conflicts occur; warn rather than erase observations. User assumptions with definite incompatibility require a validation warning/rejection, not silent acceptance.

Exclude definite incompatible query candidates before final candidate cap/fusion (deterministic feasible backfill) and check again after ontology score propagation. A candidate lacking verified rules is not automatically rejected. For reference PU sampling do not treat incompatible pairs as easy generic negatives; exclude definite incompatible reference pairs, and audit annotation conflicts without rewriting source data. Do not propagate an incompatible prediction to an ancestor or reintroduce a forbidden term via closure; log inconsistencies with provenance. Keep raw candidate IDs and counts for diagnostic evaluation, separate from displayed predictions. Record pre/post-filter candidate recall including filtered true targets and ontology conflicts. Compare filter on/off as a separate guardrail ablation; all primary selector contrasts use the same filter policy.

Snapshot sync must refresh/validate this metadata with the ontology, respect the original staged publish and rollback rules, and never silently update a frozen research snapshot. If the official format cannot be parsed safely, mark taxon checking unavailable and report it, not implement guessed biology.

## 5. Evidence support, uncertainty and selective prediction

Extends original §§5.8, 6 and 8. Preserve raw TabICL ranking scores, direct vs propagated origin, and existing evidence provenance. Add or reuse compact support metadata: eligible positive reference count, observed supporting neighbors (bounded), source agreement or missingness, prototype support, taxonomic decision, and selected context support counts when available. A source agreement count is descriptive, not calibrated confidence; a prototype similarity is not independent validation. Keep source-derived evidence and model score separate. No new explanation model or post-hoc generated biological narratives.

Required baseline behavior: clearly label scores as model scores; display low/missing reference support and insufficient-context warnings honestly. The product must not imply that an absent annotation is false, or a high model score is a biological probability. Do not add an arbitrary 0.8 confidence threshold, synthetic percentages, or unsupported high/medium/low confidence labels. Keep rankings available when the model works.

Implement a research-only selective prediction evaluation using the existing prediction files. For each aspect, choose a score threshold (and optionally a minimum supported-reference criterion if justified) on independent validation data only, then apply the frozen policy on held-out data. Start with thresholds alone, not a learned calibration model. Evaluate multiple predeclared operating points and report:

- Coverage: fraction of eligible target proteins receiving at least one released novel term; number of released terms/protein and fraction of candidate predictions retained.
- Observed precision/error among released terms against available benchmark target annotations, with explicit denominator, zero-release handling, paired confidence intervals and recall loss. Distinguish this from biological false-discovery rate: unobserved terms may be real functions.
- Risk–coverage curve (observed benchmark error versus coverage), stratified by aspect and PK/NK/LK when feasible; no selection of operating points on the held-out test. Keep the full ranking used for official CAFA metrics separate from selective outputs.

Optional calibration (e.g. simple monotone calibration if sufficient independent data and validated transfer across contexts) is research-only initially. Evaluate reliability against observed benchmark labels, not truth probabilities. Do not claim a conformal/FDR/coverage guarantee from GoCo; its co-essentiality module/evidence structure differs, and incomplete protein annotations break naive error interpretations. Do not implement a conformal library as a required dependency.

A validated selective policy may later be activated in the existing result view only after approval and demonstrated useful coverage/precision tradeoff. If enabled, version it with the snapshot, model, method and aspect; do not reuse incompatible calibration artifacts after data/model changes. Report the policy in metadata. Default behavior shows ranking and evidence with warnings, with no hidden threshold. The optional policy must be reversible and not require a second inference call.

## 6. Research-only extension: adaptive context budget

Do not confound the primary scientific claim with more inference resources. Keep `B=512` per aspect for primary development and comparisons unless a different fixed budget is chosen on validation. A second, optional experiment uses one bounded size per aspect selected before inference, not iterative multi-model retries.

Construct a simple difficulty measure from available evidence: weak neighborhood support (`1-s`), low agreement among eligible neighbor label sets, and proportion of supported candidate strata with low eligible reference count. Define agreement (e.g. average pairwise Jaccard of eligible neighbor positive GO sets in the aspect, excluding unavailable sets; empty evidence is a missing flag, not agreement), low-support threshold (validation/reference only), and normalized difficulty over available signals. An initial implementation uses the mean of available difficulty components and a conservative middle tier if the signals are missing. Fit two cut points on independent validation only to select from 256/512/1024 rows. Never use hidden annotations, test scores or actual query correctness to route a budget. If the candidate pool lacks rows, select fewer rather than duplicating. Hard runtime/memory/cloud caps override experiments; report truncation explicitly. One TFM inference per aspect remains the default.

Compare against fixed 256, 512 and 1024 variants and a fixed-budget comparator matched to the dynamic policy's realized mean rows (or comparable total measured compute), with identical candidates, row universe, selector objective, label policy and features. Report F-max/S-min, candidate and output coverage, actual rows, time, RAM/VRAM, failures and compute costs; report quality–cost tradeoffs rather than a speedup obtained by accepting lower quality silently. No automatic production activation. Implement the small routing policy/config and tests if the core is functional; run extended sweeps only with approved compute. If it offers no useful benefit, leave it research-only or remove it from the serving path entirely.

## 7. Research-only extension: second frozen TFM

TabDPT (official inference repository) is the preferred secondary TFM candidate to evaluate whether context selection gains transfer beyond TabICLv2. It is not a replacement for TabICLv2, not a production dependency and not an ensemble member. Verify actual available release/checkpoint, license of code and weights, API, supported Python/PyTorch/device, feature representation, maximum context size and whether the API performs internal retrieval/subsampling or preprocessing. Do not assert the v1.3 label without verifying the pinned artifact. Disable internal sample selection if supported for the controlled comparison; if it cannot be disabled, report the confounding and treat results as a separate native-system comparison, not proof of selector transfer.

Reuse existing predictor contract and identical `X_context`, `y_context`, `X_query`, candidates, selected row IDs and seeds. No foundation weight training. For each model compare fixed vs new selection at the same budget and label policy, then report differences and cost; do not require absolute scores to be comparable across models. Keep dependencies isolated in the existing research group (a separate environment/lock if package conflicts require it, not a new service). Implement a real bounded smoke only if access/resources permit. If checkpoint/license/API availability is unresolved, record the exact blocker and leave the comparator unavailable, with no fake model or empty production adapter. TabPFN remains an optional alternative from v1; do not run multiple extra TFMs simply to enlarge the paper.

## 8. Research evaluation: extend the existing five sections, do not create a second benchmark

Use original §8 temporal/CAFA protocol, fixed held-out targets, independent validation, split/fold provenance, official evaluator and failure accounting. Preserve strong external comparisons (PROTEA, PU-GO when reproducible), Naive, BLAST, KNN and LightGBM. Add the following *targeted* controlled selector arms; do not run the full cross-product of every option.

| Arm | Allocation / selection | Identifies |
|---|---|---|
| S0 | Standard fixed + nearest-neighbor comparator | Basic TFM / retrieval baseline |
| S1 | Fixed function-conditioned pools | Function conditioning |
| S2 | Original v1 knowledge-adaptive selector, with original simple caps/diversity | Increment over existing ProtLoom |
| S3 | S2 allocation + constant generic MMR-style redundancy, no coverage gain | Existing diversity idea as strong control |
| S4 | S2 allocation + adaptive redundancy, no coverage gain | Effect of adaptive redundancy |
| S5 | Full new selector (adaptive allocation, redundancy, candidate/label coverage) | Primary proposed method |
| S6 | Same new objective with fixed source quotas and fixed coefficients | Is query adaptivity actually useful? |

S3/S4/S5 use identical base relevance, hard caps, feasible pools, features, provisional labels and budget. Fixed policies receive meaningful validation tuning, not deliberately weak defaults. S4 vs S5 isolates coverage; S3 vs S4 isolates adaptive redundancy; S2 vs S5 tests incremental benefit; S6 vs S5 tests adaptive policy as a whole. Keep S2 as faithfully implemented before modification as possible and document exact differences. If a combined contrast changes more than one factor, describe it as such. Preserve the original other component ablations where meaningful, but prioritize these and avoid an expensive factorial grid. Select one primary contrast (S5 vs S2 on PK, same budget), and predeclare reporting by GO aspect and multiple-testing policy. Pair by the same query and seed where appropriate; cluster bootstrap where homolog dependence warrants it. Report null/negative outcomes and actual uncertainty. No performance target or invented improvement is a completion criterion.

- **A. Overall performance:** unchanged CAFA tables and native baselines; add S5 as full new method, plus candidate recall before/after taxon filtering, with candidate omissions counted as misses.
- **B. Component contribution:** selector arms above, taxon on/off guardrail test, context support diagnostics; optional second-TFM transfer comparison. Keep candidate/feature effects separate from selection effects.
- **C. Knowledge adaptation and robustness:** existing real PK and nested past-knowledge tests; report rare-term and low-homology slices, cluster diversity measured using actual alignment/cluster data where available, per-candidate positive and provisional-negative coverage, unique protein counts, redundancy, and error/coverage analysis. Add observed selective-release curves here, not a separate product.
- **D. Temporal adaptation:** preserve fixed/retrained LightGBM and updated KNN comparison. Version all selectors and constraints. If evaluating multiple snapshots, use a common held-out target cohort and admissible known terms; log differences in available data and reference support. No claim that frozen weights are unique to ProtLoom.
- **E. Computational efficiency:** profile new selection overhead, actual context size and memory; report optional dynamic-budget Pareto comparison. Measure cold/warm inference and costs with same hardware/config, not estimates as results.

Pilot ordering: first run original small real-data model/feature checks and fixed vs v1 adaptive tests. On independent development data, test S2/S3/S5 and profile selection overhead; expand to S4/S6 and targeted tuning once feasible. Use the original ~200/~1,000 validation-scale milestones only as provisional resource-aware targets. Verify data/labels and candidate coverage before spending compute on large inference. Freeze configs, thresholds, source/evidence policy, snapshot hashes and analysis plan before final holdout. Use the official CAFA evaluator for primary metrics; risk/coverage uses a separate explicitly defined diagnostic evaluator. Full runs remain budget-gated. If the new selector does not provide a credible improvement or unacceptable overhead, report it and retain the best validated simpler policy for serving; do not manufacture novelty by accumulating features.

## 9. Minimal product and integration boundaries

Keep the existing MCP tools, endpoint, one bundled UI resource, React view and deployment structure. No new public tool, page, dashboard, model selector, context-budget slider, taxonomy editor, research tab, account flow or user setting. Extend typed result schema only where needed (additive optional metadata or explicit version migration if breaking). The server remains the source of truth for predictions. UI shows: known annotations separate from new ranked functions, compact support and taxon warning in existing expandable evidence area, snapshot/method info and existing compare/export. Show missing checks as unavailable rather than false precision. Display a taxon warning only when meaningful (e.g. organism unknown or constraint check unavailable/conflicting); do not display a success badge on every row. If selective release is validated and approved, use a quiet label indicating the active policy and excluded/unreleased count, not a confidence dashboard. No extra inference on UI filtering, expansion or sorting. Before/after comparisons pin same snapshot, method, policy and budget; if dynamic budget is used in a research comparison record actual changes explicitly.

Prefer edits to current context selection, candidate, ontology, ranking, data preparation and research modules. Do not mandate new files if current modules suffice. At most a focused taxonomy parser/checker module and an optional research adapter/config are reasonable new boundaries if cohesion requires them. Avoid a generic scoring plugin system, a separate rule engine, a new database or an external embedding API. Preserve old tests and stable interfaces where possible. Use one versioned configuration with documented defaults; no uncontrolled feature-flag explosion. Keep production and research dependencies separate. Update the existing manifest/schema version and data preparation/validation code; rebuild only necessary artifacts under budget approval. Never migrate or overwrite active production data in place.

## 10. Acceptance tests and handoff

Add narrow tests in the existing suites. These complement original §10, not replace it.

| Area | Required check |
|---|---|
| Selector | Same inputs/seed give same row IDs and diagnostics; no duplicates, no over-budget, correct source debit; exhaustion and overlapping pools; both classes or explicit abstention; zero coefficients recover base ranking; diversity discourages redundant rows and coverage gain decreases with selected same-stratum count; rarity weights depend only on eligible reference data; small/no pool handled. |
| Scientific isolation | Changing hidden query targets cannot change selection, budget, features or scores (fixed valid snapshot); hidden labels excluded from feature artifacts; candidate/source universe and provisional-label policy identical for controlled arms; no target leakage through taxonomy or future constraints; no new live calls in research. |
| Taxonomy | Known compatible/incompatible/unknown, ancestry, groups and merged IDs, unavailable/ambiguous source, conflicting known assertion, filtering/backfill, final propagation cannot reintroduce forbidden term; historical cutoff and manifest match; no automatic negative labels. |
| Reliability | Score kind remains model score, missing support remains explicit, threshold fit on validation only, empty-release denominator defined, held-out/full ranking unchanged by display policy; unavailable calibration never appears as verified confidence. |
| Budget and model comparator | Dynamic routing reproducible and bounded, missing signals, actual row limit and default-off production; same context IDs passed to real alternative TFM if available; no second model or extra dependencies in serving image. |
| Regression | Original provider/data snapshot/engine/MCP/UI/CI tests remain green; real client contract, accessible narrow view and export still work; no duplicate prediction call on display-only events. |
| Performance | Bounded pool and incremental redundancy state; measure selector time and memory on actual pilot data where feasible; no all-corpus quadratic matrix or dense protein–GO Cartesian product. |

Execution sequence: (1) inspect and reconcile current work; (2) add deterministic selector and tests, preserving v1 comparison; (3) implement versioned taxon checks and data validation; (4) add evidence/reliability diagnostics and compact schema/UI integration; (5) extend existing research runner with controlled arms, optional routing and verified comparator; (6) run applicable original and new checks; (7) update existing README/method notes and commit coherent changes to the private repo if already authorized. Keep independent work moving when external resources are blocked. No unapproved cloud work.

At handoff report actual modifications and files, test pass/fail/skip counts and commands, data/model versions and source/license blockers, real pilot results if any (not placeholders), benchmark configurations, budget/deployment status and remaining owner actions. Explicitly distinguish implemented from verified from blocked. Explain any material deviation from v1 or this addendum. Do not claim an empirical improvement merely because the selector is implemented. The goal is a smaller defensible scientific method with stronger controls, not a larger generated codebase.

## 11. Related work and attribution boundaries

Use original references plus the following starting points, checked for existence on 2 December 2026. These sources motivate specific ideas, not evidence of ProtLoom performance. Read and cite the relevant original work before manuscript claims; check exact code/checkpoint availability and licenses. Do not copy implementation from an unlicensed source.

| Source | Role and limitation |
|---|---|
| TabDivER, *A Diversity-Enhanced Retrieval Framework for Tabular Foundation Models* — https://arxiv.org/abs/2611.37302 | Recent preprint on diversity-aware retrieval for tabular foundation models. Motivates strong generic diversity controls. Our biological protein–GO coverage objective and weights are proposed here, not a reproduction of TabDivER; public implementation not verified. |
| ARASH, *Adaptive Retrieval And Shot Selection for Tabular Prediction* — https://arxiv.org/abs/2608.17856 | Query-dependent context size inspiration; no claim its gains transfer to protein annotation. |
| GoCo, *structure-guided conformal calibration for error-controlled Gene Ontology annotation release* — https://arxiv.org/abs/2610.32990 | Motivation for selective release and risk/coverage evaluation; its distinct evidence setting and statistical guarantees do not transfer automatically. |
| TabDPT inference — https://github.com/layer6ai-labs/TabDPT-inference ; model card https://huggingface.co/Layer6/TabDPT | Optional independent frozen TFM. Verify exact artifact, revision and license; no production inclusion. |
| GO taxon constraints — https://geneontology.org/docs/taxon-constraints/ ; https://geneontology.org/docs/guidelines-external/ | Authoritative constraint semantics and released data. Use historically admissible versions in research. |
| NCBI Taxonomy — https://www.ncbi.nlm.nih.gov/taxonomy | Taxonomic lineage source; record exact release/identity mapping and compatibility. |

Update the focused related-work review in original §12 to include generic diversity-aware ICL retrieval, biological/family-aware sampling, candidate/label coverage objectives and partial-knowledge function prediction. Compare against the closest method, not just an older baseline. Do not claim novelty simply from a recent preprint date. If related work already implements an equivalent mechanism, narrow the scientific claim to the demonstrably distinct contribution and report it to the owner rather than silently redesigning the project.

**Final principle:** ProtLoom's value is a biologically informed, leakage-safe learning context that can adapt to incomplete knowledge and be evaluated fairly. The new method must earn its complexity through measured scientific benefit while the product stays as simple as before.
