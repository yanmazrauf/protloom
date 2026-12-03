# ProtLoom — Multi-Evidence Annotation Enrichment

**Incremental implementation addendum v1.2 · 2 December 2026**

Applies to `PROJECT_SPECIFICATION.md` v1.0 and `PROTLOOM_METHOD_UPDATE.md` v1.1. Read both in full first. This addendum supersedes only the explicitly identified scope restrictions and contracts below. All other scientific, engineering, access-control, cost and publication requirements remain in force.

## 1. Execution contract

Continue the existing repository and current implementation; do not restart, scaffold a replacement or rewrite working code. Inspect the actual branch, worktree, dependency locks, engine, schemas, test results, deployment and existing artifacts. Preserve owner changes. Reuse existing modules and contracts, migrate narrowly and add tests before changing behavior. Implement locally feasible work rather than merely documenting a plan. Do not claim that a model, integration, cloud deployment or benchmark works until it has actually been tested. Report precise blockers and continue independent tasks.

The product remains one modular scientific application, one prediction pipeline, one MCP interface and one Modal deployment. Preserve the v1.1 knowledge-, diversity- and functional-coverage-adaptive selector, the positive/unlabeled policy, taxonomy checks and selective-prediction controls. No new database server, hosting provider, agent framework, general model registry, workflow orchestrator, standalone web app or separate research product. Do not increase the number of features merely to demonstrate new technology.

## 2. Scientific scope and decision register

Functional annotation enrichment means ranking plausible **additional GO annotations for an individual protein**, not conventional statistical GO enrichment for a gene set. The primary hypothesis remains that biologically informed, function-conditioned, adaptive context selection improves missing annotation prediction under matched resource and information constraints. A secondary hypothesis is that complementary evidence can improve candidate coverage and/or ranking, especially for partial-knowledge and low-homology cases. These are hypotheses, not established findings.

| Component | Decision | Boundary |
|---|---|---|
| ProtT5, natural prototypes, FAISS, DuckDB, GO | Retain | Existing standard pipeline |
| v1.1 adaptive selector and frozen TabICLv2 | Retain | One scientific engine; no weight updates |
| Available structural evidence | Research-first, validation-gated standard integration | Existing public structures and bounded structure retrieval; missing evidence is normal |
| ESM-C | Research-only encoder comparison | Replace ProtT5 only after a controlled evaluation and owner-approved migration; never mix incompatible embeddings |
| Generative evidence inspired by ProDiT | Optional research extension, validation- and access-gated | Use vetted, pre-existing published research artifacts first; see §5 |
| Generative enrichment UI | One optional default-off setting | Same existing prediction operation and results view; no separate screen |
| ESMFold2 and RumiFold | Related work / comparator if feasible | No mandatory folding, language-model or design inference in serving |
| Citation Checker | Manuscript workflow only | No production dependency |
| TabDPT, dynamic context size | Retain v1.1 experimental status | No mandatory additional production model |

The contribution is not the number of evidence sources, the use of recent models, or simply the weighted sum of similarities. Test whether the **same bounded learning context can adapt to incomplete, non-independent and unevenly reliable evidence** and whether its biological coverage objective provides an advantage beyond fixed fusion, generic diversity selection and strong non-TFM baselines. Treat generative retrieval as a distinct, secondary hypothesis, not as a requirement for the primary paper to succeed.

## 3. Unified scientific pipeline

```text
Query + visible knowledge + pinned snapshot
  -> resolution and compatible protein embedding
  -> existing natural neighbor / natural prototype / annotation candidates
  -> available validated structural evidence (if enabled and available)
  -> optional vetted generative evidence (only if requested and eligible)
  -> bounded GO candidate fusion + taxonomy checks + provenance
  -> eligible natural protein–GO learning rows
  -> knowledge-, diversity-, coverage-adaptive selection (v1.1)
  -> leakage-safe matched context/query feature construction
  -> frozen TabICLv2 per aspect
  -> existing ontology consistency, reliability, ranking and export
```

Keep GO candidate terms distinct from reference protein–GO rows. Candidate origins can overlap; deduplicate by canonical GO ID and keep source provenance. A retrieved natural protein is a reference example only under the original evidence/label rules. A predicted function or a model-conditioned artifact is not an experimental label. Keep source retrieval and selection separate; do not let the model's output become its own ground truth. Preserve v1.1 source allocation, rarity coverage, redundancy objective and fixed-budget controls.

Use a small typed evidence record at the existing candidate/feature boundary rather than a new plugin system. Minimum fields: source kind, eligible GO/protein identity, source version, score kind, availability, support/provenance, compatibility and limitations. Missing, failed, unavailable and contradictory evidence must not be silently encoded as confirmed absence. Normalize comparable scores within their source; do not average raw cosine, structural scores and model scores as if calibrated on the same scale. Retain existing rank fusion, source caps and total candidate limits; optional channels may contribute only inside these bounds. Record actual contributions and candidate recall by source. Do not double-count correlated channels as independent proof.

Extend the existing relevance function only where justified by validation. A reasonable structural-evidence pilot is a bounded convex combination of original relevance and normalized structural support, with the structural weight determined from available evidence quality on development data; zero weight reproduces the existing path. The v1.1 redundancy and coverage terms remain unchanged. Do not add an independently trained gating network. Freeze the weighting policy before holdout evaluation. Compare fixed fusion and adaptive fusion using identical available evidence, candidates and context budgets. Avoid adding new feature columns without demonstrating that context and query values have matching semantics and leakage controls.

## 4. Structure and encoder evidence

### 4.1 Existing structures, not mandatory folding

Evaluate publicly available structure artifacts from AlphaFold DB and bounded Foldseek-based retrieval against a versioned natural reference collection. Use official artifacts and documented interfaces; verify coverage, licensing, exact sequence mapping, isoform identity, quality metadata and actual access limits. Never assume a structure exists or matches the queried sequence. Do not send private sequences to external services without explicit permission. Do not require all-reference structure downloads or a new large index for first implementation; start with a small approved reference subset and measure the incremental value and storage/compute cost.

Structure-derived evidence must preserve source, alignment/support quality and limitations; structural resemblance alone does not establish equivalent function. Missing or unreliable structures yield an unavailable channel, not a failed analysis or a negative label. Existing v1.1 candidate and taxonomy safeguards apply. Do not introduce structure prediction, docking, interactive structure rendering or a mandatory ESMFold2 service. Historical experiments use only admissible fixed artifacts; no live searches or future structural annotations. Evaluate the subset with eligible structures and the entire cohort separately, including fallback behavior; avoid selection bias from reporting only easy, well-characterized proteins.

### 4.2 ESM-C

Treat ESM-C as an offline experimental encoder alternative (not an additional production encoder and not a substitute for TabICLv2). Verify official weights, revision, license, inference API, pooling and actual model availability. Use the existing encoder boundary and matching reference embeddings; separate experiment snapshot/index namespaces and fingerprints. Do not reuse ProtT5 vectors with ESM-C queries. Evaluate the same reference coverage, splits, natural candidates and downstream method where possible, documenting any unavoidable differences. Measure candidate recall, F-max, S-min, runtime, memory, initial corpus preparation and incremental update cost. Keep ProtT5 unless the alternative demonstrates a meaningful benefit under the project's constraints. No full re-encoding or remote GPU work without budget authorization.

## 5. Generative enrichment: evidence-only research extension

The research question is whether function-conditioned generative representations can contribute useful information for ranking missing annotations beyond observed natural prototypes and direct retrieval. ProDiT's original purpose is protein design; it is not a validated annotation oracle. Prior comparisons between synthetic and natural proteins and hypothetical-query retrieval are relevant prior art. Do not claim first-ever generative retrieval, novel biological function discovery or experimental validation.

### 5.1 Integration boundary and hybrid availability

Start with the published ProDiT research archive and metadata as the candidate source of evidence. Verify actual artifact contents, completeness, association to the claimed GO term, provenance, redistribution license and historical admissibility; the previous discussion identified only a limited set of GO folders, not full GO coverage. Do not assume complete sequences, supported terms or usable checkpoints. If artifacts cannot be safely or lawfully used, keep the experimental source disabled and record the blocker.

Use a small, versioned, pre-approved catalog of benign research evidence. Restrict this extension to non-hazardous annotation research with documented admissibility; exclude sensitive or uncertain functional categories from the catalog and reject requests that would use the extension to identify, design, optimize or rank proteins for harmful biological capabilities. Unknown or ambiguous eligibility fails closed for this optional channel. No arbitrary GO-conditioned generation endpoint, protein-design tool, synthetic sequence/structure export or user-accessible generator parameters. Do not expose raw generative artifacts to the MCP client. The extension may retrieve or evaluate approved evidence artifacts, not provide an unrestricted generative design or biological target discovery service.

Hybrid behavior: reuse a compatible validated evidence artifact when available; if unavailable, the standard analysis remains available. Keep a separate, owner-controlled research preparation path for future artifact refreshes or additional approved evaluations. A live model execution path must not be enabled merely because a user toggles the option; any future on-demand generation requires separate scientific, safety, access and budget review, an approved restricted scope, and measured feasibility. Do not implement unrestricted generation or automatic expansion of the catalog. No model API subscription is required for this phase. Do not install ProDiT into the serving image or download large checkpoints automatically. If future approved research needs separate execution, isolate its dependencies and use the existing Modal project rather than a new service.

### 5.2 Scientific evidence rules

Only use vetted artifacts as an auxiliary hypothesis/evidence source. They are not verified positive learning rows, cannot amend known annotations and cannot establish ground truth. Natural reference rows retain the original experimental evidence, provisional-negative and leakage-safe feature policies. Do not count synthetic and natural support as independent if they derive from overlapping data. Track selected artifact provenance and coverage; record when no eligible evidence is available. Preserve the standard result if the optional channel fails, times out, is disabled or has no validated artifacts. Compare the incremental benefit to natural prototypes and direct function-to-protein retrieval controls, without claiming that a gain proves the generative model produced new biological knowledge.

## 6. Product contract: one optional setting

Extend the existing `predict_functions` request schema with a single optional boolean `generative_enrichment` defaulting to `false`. This explicitly supersedes the v1.1 prohibition on new user settings for this one control only. Extend `compare_predictions` consistently so before/after comparisons use the same mode and pinned versions unless an explicit controlled mode comparison is supported internally. No new public MCP tool solely for this feature. Search and known-annotation lookup remain CPU-only and unchanged. No second product, research tab, model selector, GPU choice, context slider, protein-generation prompt or dashboard.

In the existing React MCP view, display a compact optional checkbox/toggle labeled **Generative enrichment**, with help text: “Include available experimental functional evidence. May take longer; additional evidence is not guaranteed.” The setting affects the next explicit analysis, not display filtering, sorting or expansion. Do not run inference when toggled alone. Show it only when the capability is enabled for that deployment/authorized user. Standard mode is always default; user consent to the setting does not override server controls.

Use additive typed result metadata: `requested_mode`, `effective_mode`, optional-channel status (`disabled`, `available`, `unavailable`, `ineligible`, `budget_blocked`, `failed`), evidence artifact version, and a concise reason if degraded. Adapt names to existing schema conventions. If requested enrichment cannot be supplied, show a clear standard-only result; never claim enrichment was performed. Separate known annotations, predicted additional terms and source support. Display a quiet experimental-evidence label in the existing evidence details, not a new confidence score. Export result metadata with existing CSV/JSON workflow. Keep text fallback useful and accessible. Reuse existing host bridge and timeout/status path; no new polling infrastructure unless measured necessity warrants it.

## 7. Data lifecycle, deployment and zero-cost discipline

Keep `protloom-data` Volume, FAISS and DuckDB. Add only small versioned artifact tables/files and manifest fields where needed. Cache **approved public reference artifacts**, not private sequences or unrestricted generated outputs. Include source release, artifact checksum, provenance, encoder fingerprint, GO version, data cutoff, evidence policy and eligibility-policy version in cache identity. Revalidate compatibility before reuse. Separate research artifacts from approved product artifacts; never automatically publish a new research artifact to production. Stage and validate snapshot upgrades using original immutable snapshot, single-writer and rollback rules. A request pins one snapshot and method version throughout. Preserve no-live-API historical experiments.

Standard deployment remains existing lightweight MCP endpoint plus on-demand scientific worker. No always-on GPU, no new persistent server, no billed Modal Model APIs. Any separate approved research environment is isolated from serving and scales to zero. Account-level free credits, actual usable balance, storage/egress allowance and net spend limits must be rechecked; the earlier $1 unlocked balance may still apply. All cloud work remains gated by owner authorization, measured/estimated run bounds, conservative remaining-credit allowance and provider-side controls. Do not add payment methods or raise limits. Never confuse a timeout, application counter or estimate with a hard provider billing guarantee. Preserve private testing until abuse controls and actual cost protections are verified. Optional evidence lookup must not silently launch expensive work; fail closed for that channel and retain standard service when possible.

Measure standard and extended cold/warm latencies, CPU/GPU use, memory, storage and actual billed resource consumption separately. Include model initialization, idle retention, retries and preparation in reporting. No promise of zero-cost unlimited inference. Keep full research compute outside the product budget and request approval before spending it.

## 8. Research protocol: extend the existing analysis, not the scope indefinitely

Use the existing CAFA historical evaluation, independently held-out development and test data, same GO aspects, evidence policies and evaluator. Retain PK primary analysis, NK/LK, rare-term and low-homology slices, temporal adaptation and efficiency. The original and v1.1 ablations remain required. All later models/artifacts need documented training and data dates; if temporal admissibility cannot be established, use a separately labeled retrospective or exploratory experiment, not a fair historical leaderboard claim. Check for target or close-homolog leakage, future annotations and overlap with model-training data. Treat unobserved annotations as unknown; report observed benchmark performance, not true biological precision or probability.

| Controlled arm | Question |
|---|---|
| v1.1 standard ProtLoom | Reproducible reference result |
| Same method with eligible structural evidence | Incremental structural contribution |
| Fixed vs adaptive structural evidence integration | Benefit of adaptation rather than extra information |
| Same method with vetted generative evidence, eligible subset only | Incremental hypothesis-source contribution |
| Natural prototype / direct retrieval control | Is an indirect generative representation necessary? |
| Same evidence, fixed vs v1.1 adaptive selection | Contribution of our selector, with candidate and context budgets matched |
| Alternative encoder, matched reference coverage | Representation quality vs compute cost |
| Full validated configuration vs standard | Net benefit and operational tradeoff |

Only execute optional comparisons with real usable artifacts, appropriate access and approved budgets. Keep research configurations separate from production defaults. Evaluate candidate recall before scoring; use candidate-matched ranking comparisons to isolate selector improvements and end-to-end comparisons to capture candidate discovery. Report F-max, S-min, AUPRC where appropriate, observed precision/recall at fixed operating points, additional correctly observed annotations at matched precision, coverage, abstention, source-specific marginal gains and paired confidence intervals. For optional-source evaluations report all-query and eligible-subset denominators, failure/missingness rates, and latency/cost. Do not report enrichment as the number of extra GO terms alone. Compare against strong existing methods under matched information; verify direct retrieval baselines and related work before claiming novelty. Use validation-only tuning and freeze the selection policy, candidate budget and analysis plan before test. Do not repeatedly add technology based on holdout results.

Pilot order: reproduce existing selector and core results; validate data availability and source contracts; evaluate structural evidence on a small development subset; assess approved published generative artifacts and their suitability; run bounded optional-source comparisons only when admissible; consider alternative encoder last unless current encoder is a demonstrated bottleneck. Do not block core development or a credible paper on unavailable optional artifacts. Negative results are legitimate; keep a simpler production configuration if extensions fail to earn their cost.

## 9. Acceptance criteria and implementation order

1. Inspect actual repository and reconcile v1.0/v1.1 changes; preserve all existing features and tests.
2. Add the typed evidence boundary using existing code, with deterministic bounded fusion and provenance. Verify the default/off path reproduces existing outputs within documented tolerances.
3. Implement the optional structural research adapter, snapshot validation and fixtures; run real smoke checks where approved and feasible.
4. Implement the vetted generative-artifact availability path, policy checks and default-off capability gate. Verify unavailable/ineligible requests cannot invoke costly or unrestricted work; standard fallback remains correct. Do not add a generator endpoint.
5. Wire the single optional setting into the existing request and UI only under the feature gate; test schema, host bridge, text fallback, timeout and export. Avoid duplicate inference and extra screens.
6. Extend the existing experiment runner and evaluation reports; keep alternative encoder and TFM dependencies research-only. Update existing documentation and manifest/schema migrations without breaking old snapshots.
7. Run real unit, integration, UI and regression checks; commit coherent changes to existing private repository if authorized. No automatic public deployment or paid run.

Required tests: absent/malformed/incompatible evidence, source deduplication, deterministic ties, bounded candidate and context counts, taxonomy propagation, hidden-label invariance, missingness semantics, same reference/context feature semantics, no live calls in historical runs, artifact provenance and checksum mismatch, encoder mismatch, denied optional channel and no worker invocation, default-off regression, mode reporting, no duplicate UI inference, comparison consistency, no private inputs in logs/cache, snapshot rollback, budget-denied behavior and meaningful standard fallback. Test real integrations separately from clearly labeled fixtures. No fabricated evidence, dummy scores, silent stubs or claims of passing unexecuted checks.

## 10. References and handoff

Starting points from the prior design discussion; verify current primary sources, exact versions and licenses before implementation or manuscript attribution. These links do not establish novelty or efficacy:

- ProDiT: https://github.com/bjing2016/ProDiT ; https://people.csail.mit.edu/bjing/prodit_alignments/ ; https://www.nature.com/articles/s42256-026-01329-2
- ESM: https://github.com/Biohub/esm
- RumiFold: https://rumifold.baulab.info/
- AlphaFold DB: https://alphafold.ebi.ac.uk/
- Foldseek: https://github.com/steineggerlab/foldseek
- HyDE: https://aclanthology.org/2023.acl-long.99/
- GO taxon constraints: https://geneontology.org/docs/taxon-constraints/
- Modal pricing and budgets: https://modal.com/pricing ; https://modal.com/docs/guide/budgets
- Compare ProTrek, ProCyon, PROTEA, ProtNote, SynGenome and relevant structure-assisted annotation methods in the related-work review; verify original papers rather than relying on summaries. Citation Checker may assist manuscript review, but human verification remains necessary.

At handoff report actual code changes, tests and commands, real data/model versions, artifact and license status, actual pilot results if any, optional feature eligibility and availability, actual deployment/budget status, and unresolved owner actions. Distinguish implemented, tested, experimentally validated and deployed. Explain deviations explicitly. Do not claim the optional extension has improved accuracy, novelty or cost without evidence.

**Final principle:** one clean product, one adaptive scientific method, complementary evidence only where it earns its place. Preserve the standard path, avoid unnecessary infrastructure and prioritize a defensible scientific contribution over a larger codebase.
