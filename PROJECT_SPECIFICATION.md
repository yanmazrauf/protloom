# ProtLoom

**Master project specification and implementation brief**  
Knowledge-Adaptive Tabular In-Context Learning for Protein Function Prediction under Incomplete Biological Knowledge  
Version 1.0 · 30 November 2026

## 1. Assignment and execution contract

Act as the senior software engineer and research engineer responsible for implementing ProtLoom end to end. This is an implementation assignment, not a request for another architecture proposal. Use this document as the source of truth. Inspect the current workspace, implement the project in coherent increments, run real checks, fix failures, and leave a working, maintainable repository. Do not stop after generating a scaffold, a plan, a mockup, or a README. Complete all locally feasible work; distinguish external account authorization, cloud budget approval and full research runs from work that can be completed now.

The owner values clean software, scientific validity and a minimal product more than the number of technologies or features. Treat the architecture below as a set of intentional boundaries, not a mandate to create a file or class for every noun. Prefer the smallest correct solution. Use existing mature libraries for standard operations; implement the scientific contribution ourselves. Do not introduce a service, framework, abstraction or dependency without a concrete need. Do not silently replace the scientific method with a simpler demonstration.

### Owner environment and permissions

- Project and display name: **ProtLoom**. Repository and Python package: `protloom`. Modal application: `protloom`; reference volume: `protloom-data`.
- The owner is developing on Windows with PowerShell and VS Code. Git, uv, Python 3.12, Node/npm and Modal CLI have been installed or reported working. Verify rather than reinstalling blindly. Use `npm.cmd` in PowerShell if execution policy blocks `npm.ps1`; do not weaken machine security policy.
- The owner has created a Modal Starter account and completed local CLI authentication. Use the existing local profile; discover and confirm the actual workspace and environment without printing credentials. Do not hard-code an account name inferred from a screenshot. If running remotely without the local profile, request secret injection by the owner, never plaintext credentials in chat or files.
- The owner authorizes creating a **private** GitHub repository and pushing the project code there, subject to existing authentication and the safeguards below. No public repository, marketplace submission, paid service, payment method change, or license grant on the owner's behalf without explicit approval.
- Product hosting/storage/serving target: **zero out-of-pocket cost**. Full academic benchmark compute may be budgeted separately later; no approval to incur that cost now. Do not assume promotional credit equals a usable balance. The owner's dashboard previously showed only $1 of a nominal $30 credit available until a payment method is added. Recheck the actual balance and limits before remote work. Do not add a card, raise limits, purchase hardware or enable billing.
- No OpenAI, Anthropic or Gemini API key is required. The AI client provides the conversational layer; ProtLoom provides scientific tools and a small embedded interface.

### First actions

1. Inspect the working directory, existing Git metadata and available tools. Do not overwrite unrelated work. If starting in an empty parent directory, create a `protloom` project directory. If already inside the intended repository, use it.
2. Verify `git --version`, `uv --version`, installed Python 3.12, `node --version`, `npm.cmd --version` (Windows), `modal --version`, and local Modal auth using supported CLI commands with secret output suppressed. Verify `gh auth status` or the available GitHub connector. If GitHub CLI is missing, install the official CLI via the user's approved package manager if permitted; if authentication requires a browser, ask the owner to complete that one action. Do not request a token in chat.
3. Check official API/library docs and compatible package versions. Lock resolved dependencies and record exact model revisions. Validate the minimal stack on the actual environment before choosing pins. Do not pin imaginary versions or use an unbounded `latest` for production. Python 3.12 and Node LTS are the preferred starting point; a documented compatibility change is allowed only if verified necessary.
4. Establish the implementation stages in section 13. Keep working locally even if a cloud or GitHub action is blocked. Report exact blocking command/action and the smallest user action required. Never claim an unexecuted test or deployment succeeded.

## 2. Scientific scope and product scope

### 2.1 Research problem

Protein functional annotation is incomplete. A protein may have experimentally supported functions in one or more Gene Ontology (GO) aspects while other functions remain unknown. ProtLoom ranks plausible additional GO terms for a protein using sequence-derived representations, existing annotations, reference proteins and ontology information. It changes its labeled in-context examples according to the knowledge available for the query and the functions being considered, without updating the pretrained TabICL weights.

The proposed contribution is **knowledge-adaptive, function-conditioned selection of a bounded tabular learning context**, coupled with a frozen tabular foundation model. It is a hypothesis to test, not an established result or a claim of first-ever use. Retrieval, embedding generation, prototype construction and MCP integration are supporting mechanisms. Do not present a combination of existing tools as proof of novelty.

Support Molecular Function (MF), Biological Process (BP) and Cellular Component (CC). Distinguish the CAFA evaluation definitions of no knowledge (NK), limited knowledge (LK) and partial knowledge (PK) from the product's simple description of available annotations. A separate scenario evaluates how predictions change after adding known information. The main scientific focus is PK; assess NK/LK as well.

### 2.2 User-facing capabilities

- Identify a protein by UniProt accession, protein/gene name plus organism when necessary, or a single amino-acid sequence. Resolve ambiguity explicitly, never guess an organism or isoform.
- Show available database annotations and their evidence/provenance separately from predictions. Predict new candidate functions by GO aspect. Show concise supporting evidence and limitations, not fabricated mechanistic explanations.
- Accept optional user-provided GO terms as **user assumptions** unless independently supported. Recompute rankings when the user changes the assumed knowledge; compare before and after using the same snapshot and settings. Do not silently update reference data or imply new experimental validation.
- Present a compact, interactive MCP App in supporting AI hosts, with meaningful text fallback in other compatible hosts. A user needs no local scientific installation.
- Export the displayed analysis as a small TSV/CSV (GO ID, name, aspect, score, provenance category and snapshot identifier); include metadata or a companion JSON where appropriate. No account dashboard or separate analysis portal.

Explicitly out of scope: own conversational model/agent, GraphRAG, general protein search engine, structure prediction/docking, disease diagnosis, drug discovery workflows, batch upload as a public product, arbitrary custom model training, user histories, analytics dashboards, paid subscriptions, dedicated standalone web app, mobile app, unrelated protein tools, user accounts or full authentication product. Add only the authentication/access controls necessary to serve safely. Do not build an experiment platform, generic plugin framework or speculative microservices.

## 3. Architecture and technology

Use a modular Python application with a pure scientific core and thin adapters. One repository, one product, one shared prediction pipeline for serving and research. Keep infrastructure replaceable.

```mermaid
flowchart TD
    H[AI host: Claude / ChatGPT / compatible MCP client] <-->|HTTPS / Streamable HTTP| M[FastMCP server + embedded UI resource]
    M --> P[Protein resolution and knowledge assessment]
    P --> U[UniProt / QuickGO providers: live product only]
    P --> E[ProtLoom scientific engine]
    E --> R[FAISS reference index + DuckDB + GO graph]
    E --> C[Candidate function discovery]
    C --> A[Knowledge-adaptive context selection and feature construction]
    A --> T[Frozen TabICLv2 classifier]
    T --> O[GO-aware ranking and evidence]
    O --> M
    S[Versioned reference preparation and sync] --> R
    B[Research runner: frozen historical snapshot] --> E
```

| Responsibility | Implementation |
|---|---|
| Python packaging | `pyproject.toml`, uv, locked dependencies; Python 3.12 preferred |
| Validation and contracts | Pydantic at boundaries; ordinary typed functions/dataclasses for numeric/domain internals where simpler |
| Data and computation | NumPy, PyArrow/Parquet where useful, DuckDB, FAISS CPU, NetworkX for ontology, HTTPX |
| Protein representation | ProtT5-XL UniRef50 encoder; verified compatible pretrained per-protein vectors; PyTorch/Transformers |
| Tabular prediction | Official TabICLv2 classifier and frozen checkpoint; scikit-learn conventions; no training of foundation weights |
| Research comparators | scikit-learn, LightGBM and external benchmark adapters; isolated research dependency group |
| MCP transport | FastMCP, standards-compliant Streamable HTTP, typed tools and UI resources |
| Embedded view | React, TypeScript, Vite, official `@modelcontextprotocol/ext-apps` client bridge, CSS; add a chart library only if a real need emerges |
| Hosting | Modal Starter: CPU MCP ASGI endpoint and on-demand inference worker; Modal Volume for public reference data and model files |
| Version control and quality | GitHub private repository, GitHub Actions (bounded local/CPU CI), Ruff, pytest, TypeScript checks, Vitest or equivalent, Playwright for a small UI smoke suite |

Use a Linux runtime on Modal. Local Windows support for light development and tests is required; if a real FAISS/GPU dependency is not supported locally, use a documented WSL2/Linux or approved remote path for that specific check rather than inventing a substitute. Mock adapters in unit tests only. No separate database servers, Redis, Celery, RabbitMQ, Kubernetes, Terraform, managed vector store, extra frontend host or paid model API. No separate GPU service beyond the Modal worker. A Dockerfile is optional if it actually enables a portable execution path; Modal Image is the default deployment definition. No arbitrary service locator, global mutable scientific state, abstract factory hierarchy or premature event bus.

### 3.1 Repository structure

The following is the target logical layout, not a required empty directory tree. Merge small closely related modules rather than generating one-method files; split when a real responsibility becomes large. `research` must depend on the package, never the reverse.

```text
protloom/
  PROJECT_SPECIFICATION.md
  README.md
  AGENTS.md
  pyproject.toml
  uv.lock
  .python-version
  .gitignore
  .github/workflows/ci.yml
  configs/                         # validated defaults and experiment settings
  src/protloom/
    config.py
    schemas.py                     # stable public/domain contracts
    ontology.py
    engine/
      pipeline.py                  # orchestration, not a second algorithm
      knowledge.py
      candidates.py
      features.py
      context.py                   # fixed, conditioned, adaptive strategies; split if warranted
      labels.py                    # positive/unlabeled policy and masks
      predictor.py                 # TabICL adapter and score processing
    data/
      reference.py                 # DuckDB access
      vectors.py                   # FAISS and vector mappings
      prototypes.py
      snapshots.py
      preparation.py               # build and validate immutable artifacts
      sync.py                      # release check, delta, publish/rollback
    providers/
      uniprot.py
      quickgo.py
      prott5.py
    mcp/
      server.py
      tools.py                     # thin boundary over engine
  ui/
    package.json
    package-lock.json
    src/                           # one view, focused components, host bridge
    vite.config.ts
  deployment/
    modal_app.py
  research/
    datasets/                     # temporal datasets and split preparation
    baselines/                    # implementations/adapters
    runner.py
    evaluation.py                 # CAFA adapter, statistics, reports
    configs/
  tests/                           # unit, integration, fixture data, contract tests
  docs/                            # concise runbook, method details, data/source manifest notes
```

Use internal developer commands (e.g. `uv run python -m protloom.data.preparation`, `uv run python -m research.runner`) as needed; they are not a second public CLI product. Ensure package/module entry points really work, including on PowerShell. Do not make tests depend on global working directories. Keep generated data, credentials, local environments, node_modules, models, build outputs and full research results out of Git. Retain tiny licensed fixtures and reproducible configs.

## 4. Data architecture and provenance

### 4.1 Sources and reference policy

Use reviewed UniProtKB/Swiss-Prot as the initial reference population, not all of UniProt. Obtain sequences and accession mappings from the matching release; GOA annotations and GO ontology from compatible, explicitly recorded releases. Use the official UniProt downloads, UniProt REST, QuickGO and Gene Ontology releases. Use reviewed records and a transparent evidence policy, not the presence of any GO label as proof of experimental function. Retain provenance and evidence categories; default positive training labels to the documented experimental evidence group. Other positive annotations may be evaluated as an explicit secondary policy, not mixed invisibly. Preserve evidence codes, references, relation/qualifier, assigned-by, dates, taxon and gene-product/isoform identity as applicable. Exclude ND as a positive target; distinguish IEA and other non-experimental evidence. Explicit NOT is context-dependent; do not globally negate a protein–GO relation when qualifier, isoform, extension or evidence conflicts make this invalid.

Online mode uses live UniProt/QuickGO only for the queried public accession/name and current annotations. Local reference snapshot supplies neighbor labels, features and prototypes. For an uploaded/private sequence, do not transmit the sequence to an external biological provider by default; run the encoder on the project's approved compute, and disclose that this is remote processing. If live providers fail, use available snapshot information with a clear stale/unavailable indicator. A failed fetch is not evidence of zero annotations. Research mode must have no live biological API access.

### 4.2 Embeddings

Prefer official, per-protein ProtT5 embeddings from UniProt for reference proteins. Their publication does not automatically prove compatibility with our runtime encoder. Verify exact checkpoint/model family, tokenizer/preprocessing, pooling, dimension, sequence/release alignment and dtype on a reproducible sample (including long and unusual sequences); record cosine agreement and tolerances. Use the Rostlab ProtT5 encoder as the initial runtime candidate, with immutable model revision. Follow official preprocessing for ambiguous residues and mean pooling over actual residue tokens only (exclude padding/special tokens). Record original normalized sequence hash and encoder preprocessing identity. Validate vector dimension (expected 1024), finite values, normalization and nonzero norm. Do not silently mix incompatible embedding spaces; if mismatch cannot be resolved, use a compatible published corpus/encoder or recompute only within an approved budget. Report coverage for absent embeddings. Never silently truncate a sequence to obtain a plausible result; validate limits and return a clear unsupported-sequence error or a separately validated long-sequence policy.

A cached reference embedding is reusable only when the exact sequence hash and encoder/pooling fingerprint match. An annotation change alone does not require re-encoding. Pin exact model revisions and hashes; verify redistribution terms independently from code licenses. Use trusted model artifacts only, avoid arbitrary remote code execution (`trust_remote_code=False` where applicable), and never accept model files from user input.

### 4.3 Two logical stores, not two servers

DuckDB is the read-only relational reference store. FAISS is an in-process vector search library with persisted index artifacts. Begin with L2-normalized vectors and exact inner-product (cosine) search (`IndexFlatIP` or equivalent). Measure memory and latency before using HNSW or approximate search; if used, measure recall against exact search. Use explicit ID mappings and validate the correspondence. Keep prototype vectors in a separate logical index; an exact NumPy scan is acceptable if measurably simpler for the corpus size. FAISS is a means, not a scientific requirement.

Minimum DuckDB logical schema (choose appropriate physical types, keys and indexes after profiling):

| Table | Important fields |
|---|---|
| `proteins` | protein_id, canonical_accession, name, organism_id, organism_name, sequence, length, sequence_sha256, reviewed, release_id |
| `accession_aliases` | alias, canonical protein_id, alias_type; avoid ambiguous isoform collapse |
| `annotations` | annotation_id, protein_id, go_id, aspect, evidence_code, relation, qualifier, reference, assigned_by, annotation_date, source, extension/context where relevant |
| `go_terms` | go_id, name, namespace, definition, obsolete, replacement mapping |
| `go_relationships` | child_go_id, parent_go_id, relation_type |
| `function_statistics` | go_id, distinct protein count, eligible positive count, frequency, information/ontology fields; sparse co-occurrence table where needed |
| `reference_features` | optional/materialized static and cross-fitted feature components with feature version, protein ID, fold and mask provenance; not a dense protein × all-GO table |
| `dataset_versions` | artifact/release identity, source, download timestamp, checksum, encoder/feature version and build parameters |

Implement parameterized queries, batch access rather than N+1 API calls, deterministic order, stable keys and integrity checks. Preserve positive assertions and negative/ambiguous annotations separately in logical views. Compute ontology closure only with valid propagation relations, start with `is_a` and `part_of` when safe under the chosen GO graph/evaluator; do not propagate arbitrary edge types or NOT as positive. Handle obsolete/alternate GO IDs with explicit valid mappings; do not guess ambiguous replacements. Roots are not useful predictions. Use sparse sets/arrays and bounded caches rather than a huge Cartesian product.

### 4.4 Snapshot layout and update mechanism

```text
<reference-root>/
  models/<encoder-or-checkpoint-revision>/
  snapshots/<immutable-id>/
    manifest.json
    biology.duckdb
    proteins.faiss
    protein_ids.npy
    functions.faiss                # or prototype array + mapping
    function_ids.npy
    go-basic.obo
    feature-artifacts/             # only measured/reusable components
  active_version.json
```

Manifest contains schema/build version, UTC cutoff and release IDs for each source, source URLs and checksums, encoder/tokenizer/pooling/version/hash, vector dimension/dtype/normalization, index configuration, protein/annotation counts and coverage, evidence policy, ontology relation policy, feature/statistics configuration, split/fold identity where relevant, artifact checksums, code commit, validation result. Product and research snapshots use different roots/namespaces; research never follows `active_version.json`. Plan for tens of GB initially (50 GB is a planning estimate, not a measured requirement); measure staging and rollback storage too.

Build pipeline: fetch official files with bounded retry, streaming/resume and integrity verification; parse into staging; resolve IDs and ontology; join eligible vectors; compute positives, sparse statistics, prototypes and necessary indexes; validate; publish immutable artifacts. Provide a small real-data subset mode and a deterministic synthetic fixture mode, clearly distinguish them. Do not download the full corpus or models in routine CI.

Update pipeline: weekly release check (not a full weekly rebuild); compare version identifiers and source artifacts. Diff accessions and normalized sequence hashes; reuse identical compatible embeddings, encode only new/changed/missing proteins within budget, remove retired records, refresh changed annotations and ontology. Recompute affected prototypes/statistics; rebuild exact FAISS index from the verified vector set if simpler/safer than in-place updates. Neighborhood features may change when the reference population changes; invalidate any dependent cache/cross-fitted artifact, not just changed rows. Favor correctness and measured rebuild cost over an elaborate delta system. Stage a complete new snapshot, validate referential integrity, coverage, hashes, vector dimensions and sample queries, then publish a single version pointer only after the staging artifacts are committed. One writer at a time; no concurrent writes to the same DuckDB file. Keep previous valid snapshot for rollback, prune older product snapshots only under explicit retention policy. Never delete historical research inputs automatically. A failed sync must leave previous active data usable.

On Modal, explicitly commit Volume writes and manage reload/container recycling according to current Volume semantics; do not assume a local rename alone provides distributed atomicity. Each request pins one snapshot until completion, including model and features. Ensure readers never mix versions or open partially built files. Enable automatic scheduled sync only after budget approval; initially support dry-run release checks and manual publish. Surface last successful sync, snapshot cutoff and live lookup timestamp in results.

## 5. Scientific method: precise implementation contract

### 5.1 Problem formulation and inference flow

Given protein sequence `q`, available positive annotations `K`, a fixed reference snapshot `D`, and a GO aspect `a`, rank plausible terms not already entailed by `K`. A row is a protein–GO pair `(p, g)`. The target is binary association, not a multi-class GO label; multiple terms per protein may be positive. Absence from an annotation file is **unlabeled**, not a verified negative. Use separate shared context tables per aspect (MF/BP/CC), rather than a separate model invocation for every GO term. A candidate function is a target to score, not an already established annotation.

Implement this flow in one engine entry point shared by product and research:

```text
validated query + explicit known annotations + pinned snapshot
    -> resolve identity, normalize sequence, compute/reuse embedding
    -> compute visible knowledge state and retrieve eligible reference evidence
    -> generate a bounded candidate GO pool for each aspect
    -> construct a function-conditioned reference row pool with safe labels/masks
    -> allocate and select bounded adaptive context rows
    -> construct identical feature schemas for context and query rows
    -> fit context / predict using frozen TabICLv2 (no gradient or weight update)
    -> aggregate scores, enforce permitted GO consistency, exclude known closure
    -> return ranked predictions, observed evidence, warnings and version metadata
```

The entire prediction must be reproducible given snapshot, query, model versions, settings and seed, subject to documented hardware nondeterminism. Do not introduce generative text into candidate or score computation. Implement missing-evidence semantics explicitly and return honest abstentions when insufficient support exists.

### 5.2 Knowledge state

`K` has two distinct sources: observed positive annotations (snapshot/live evidence) and optional user assumptions. Normalize to GO IDs using the snapshot ontology, record provenance and conflicts, and compute permitted positive closure. User assumptions affect only this analysis. Ignore invalid/obsolete ambiguous IDs with a clear validation error rather than silently accepting them. Exclude negated annotations from positive closure.

Estimate a **visible knowledge state**, not biological completeness. Use, per aspect: number of distinct non-redundant visible terms; depth/specificity or reference information content; evidence composition; presence of knowledge in other aspects; maximum/mean embedding similarity to eligible references; agreement of neighbor labels. Features should be bounded and defined for missing values. Keep the annotation count and the confidence/evidence indicator separate. As an interpretable initial scalar for adaptive allocation, let `k = min(1, log(1+n)/log(1+n_ref)) * e`, where `n` counts non-redundant visible terms relevant to the aspect (plus validated cross-aspect knowledge if configured), `n_ref` is a positive reference percentile estimated on validation/reference data only, and `e` is a documented evidence reliability coefficient in [0,1]. `k=0` for no usable known terms; do not treat an unavailable provider as confirmed NK. Let `s` be a bounded transform of top-neighbor cosine similarity, with its thresholds estimated on reference/validation data, and record missing-neighbor status. Do not claim `k` is the percentage of all biological knowledge.

### 5.3 Candidate function discovery

Generate candidates from three explicit independent sources, using only the permitted snapshot and visible query evidence:

1. **Neighbor support:** retrieve eligible top-K protein embeddings (exclude query accession and identical sequence where applicable to the evaluation protocol; handle related homologs according to the declared split). Aggregate positive GO labels from neighbors with nonnegative similarity weighting and retain source counts and ranks.
2. **Function prototypes:** use a normalized centroid of normalized positive reference vectors per GO term as the initial prototype. Store support count, aspect and construction policy. Compare query embedding to prototype; permit a term absent from the nearest-protein annotations to enter the candidate pool. Multiple prototypes/clustering is a secondary experiment only if one-centroid limitations are measurable. Do not silently invent prototypes for zero-support terms.
3. **Known-annotation relationships:** sparse empirical co-occurrence from eligible reference positives (smoothed conditional counts with support thresholds), and valid GO relationships to visible terms. Use ontology proximity as evidence, not as proof that a child or sibling is present. Do not force unknown functions as implied positives.

Use deterministic rank fusion (initially reciprocal rank fusion, `sum 1/(60 + source_rank)`, ranks start at 1; missing source contributes zero) with configurable per-source limits and overall candidate cap, and ensure source diversity via quotas if needed. Remove known positive closure and roots from the **novel-prediction** candidate pool; preserve known terms in a separate output. Record candidate origins and evidence. Avoid label-derived filters that remove difficult ground truth. For benchmarks, count targets outside the candidate pool as misses; report candidate recall before ranking and ontology expansion.

Start with provisional settings: 128 protein neighbors, top 64 candidates per source/aspect and max 128 unique candidates per aspect, configurable. These are computational starting points, not optimized constants. Tune only on held-out validation and report the final fixed values. Candidate limits must also apply to all controlled model/selector comparators. A full-system benchmark may separately compare methods with their native candidate sets.

### 5.4 Context construction and leakage prevention

For each query aspect, construct eligible reference examples using the following pools, then deduplicate by `(protein_id, go_id)`:

- `sequence`: reference proteins close in embedding space to the query; pair with candidate terms using indexed labels and bounded negative/unlabeled sampling.
- `annotation`: reference proteins related to the query's visible annotations by overlap/specificity/co-occurrence, with candidate-function pairs.
- `function`: candidate-function-conditioned positive examples and controlled unlabeled examples, spanning diverse protein families or clusters; include examples beyond the query's nearest neighbors.

Build bounded row pools using indexed lookup and deterministic seeded sampling, not an exhaustive Cartesian product of all proteins and GO terms. For each row, preserve label source, sampling stratum, protein identity, target GO and simulated visible knowledge. Require support from both binary classes (after temporary label policy) before running the classifier. Give candidates with adequate reference support a chance to contribute rows; enforce bounded per-protein and per-term concentration, with deterministic backfill. Do not create synthetic positives to satisfy quotas. For candidates with no eligible support, record insufficient-support status; do not assign invented scores.

**Critical anti-leakage rule:** features for a reference row must be computable under the same information constraints as a query row. The row's target label may be used for context selection/balancing and the supervised target column, but never as an input feature. Construct `visible_K(p,g)` by masking target `g` and all visible terms whose allowed closure entails `g` (e.g. relevant descendants); remove annotations assigned to the hidden target partition, not only a single edge. Then compute positive closure from what remains. Keep unknown, negative and withheld positive distinct. Apply deterministic simulated knowledge masks to reference examples to represent NK/LK/PK-like states; match the query state without looking at held-out targets. Do not use a row's label to choose a knowledge mask that trivially encodes its class. Include tests that changing a hidden label cannot change the feature vector except where the intentionally excluded reference pool is rebuilt under a different declared dataset.

Reference-derived feature statistics must also exclude the evaluated protein and disallowed held-out information. Use group-based cross-fitting of reference features where practical: e.g. deterministic folds by sequence cluster or identity grouping, compute fold-excluded prototypes, neighbor labels, frequencies and co-occurrence, and construct features for the held-out fold from those artifacts. Exact leave-one-out is acceptable if implemented consistently and verified. The query's own accession/aliases must not leak via prototypes, duplicate sequence rows, co-occurrence or precomputed features. For temporal PK queries, the query's visible pre-cutoff annotations may enter `K` only, not act as self-labeled context rows. Document any deliberate difference between a board-faithful protocol (homologs allowed) and a stricter homolog-controlled benchmark. Avoid rebuilding large fold indexes for every row; precompute only the verified reusable components. No test/future labels in any of these artifacts, PCA fitting, hyperparameter tuning or source selection.

### 5.5 Adaptive context selection — primary research contribution

Implement three interchangeable selection policies using the same candidate pool, feature definitions, reference eligibility, label policy and total context budget `B`:

- **Fixed / standard TFM**: deterministic fixed-budget reference sampling (stratified by aspect/eligible labels); include a nearest-neighbor-only context comparator to avoid a weak baseline.
- **Function-conditioned TFM**: fixed allocations and ranking over function-specific/sequence/annotation pools, independent of query knowledge state. This isolates the benefit of function conditioning.
- **Knowledge-adaptive TFM**: adjust source allocation and relevance ranking using the query's visible knowledge and neighborhood support. This isolates the primary contribution.

Initial adaptive allocation policy (implement, test, make configurable, tune on validation only):

```text
raw_sequence   = 0.2 + 0.8*s
raw_annotation = 0.9*k
raw_function   = 0.4 + 0.7*(1-s)
weights        = normalize(nonnegative raw values over eligible pools)
quota          = largest-remainder allocation of B rows
```

An annotation pool with no usable terms receives zero quota. Empty pools release unused quota; redistribute among eligible pools deterministically. Use a configurable minimum allocation for function-conditioned support if feasible. Budget `B` initially 512 rows per aspect; validation sweep 256/512/1024 if compute permits. These are hypotheses and starting settings, not published optimized values.

Within a pool, rank rows using a bounded relevance score:

```text
R(p,g|q) = w_s*S(p,q) + w_a*A(visible_K(p,g),K(q))
         + w_f*F(p,g|q) + w_e*E(p,g)
```

`S` is embedding cosine mapped to [0,1]; `A` is a normalized overlap measure (e.g. information-weighted Jaccard) using only visible knowledge; `F` measures candidate-conditioned suitability from target-independent prototype closeness/candidate rank and matching aspect/term; `E` is evidence reliability for labeled examples, used in selection not as a target-label proxy in features. Use label-dependent sampling separately from feature computation. Do not assign a high `E` to a provisional negative just to make classes symmetric. As a concrete default, normalize nonnegative weights `[raw_sequence, raw_annotation, raw_function, 0.3]` over applicable signals. Fixed policy uses predeclared constant weights. Use deterministic tie-breakers, per-protein/per-term caps and a lightweight diversity rule (e.g. cluster caps or maximal marginal relevance using sequence similarity on the bounded pool) to avoid filling context with near duplicates. Backfill underrepresented terms and label strata within the same budget, log actual allocations and shortages. Use one selected context per aspect, not hundreds of independent models. Context diagnostics should expose aggregate counts, not thousands of rows to the user or LLM.

The research question is whether knowledge-conditioned changes in allocation/ranking improve predictions over equivalent fixed policies, rather than simply accessing more features or examples. Compare same `B`, candidate pool, feature table and evidence policy. Any change to this proposal after pilot results must be documented, validated separately and frozen before final evaluation.

### 5.6 Feature schema

Implement a stable typed feature schema with explicit order, units, missingness, and finite-value policy. Context and query matrices use exactly the same builder. Initial compact set:

| Group | Example features |
|---|---|
| Sequence | Length (log-scaled), amino-acid composition, optional low-dimensional train-only PCA of ProtT5 (start with 32 components if validated); avoid blindly injecting 1024 raw dimensions |
| Neighborhood | Best/mean eligible cosine, neighbor GO weighted support, support count/fraction, agreement, distance to positive reference examples |
| Function | Protein–GO centroid cosine, centroid support, term frequency, information content/specificity, namespace, ontology depth; functional representation features distinguish different GO terms in the shared table |
| Existing knowledge | Visible annotation count and evidence composition, weighted overlap, candidate co-occurrence with visible terms, valid semantic proximity, cross-aspect availability |
| Missingness | Explicit flags for unavailable annotations, no neighbors, no prototype, undefined statistics; no conflation with zero biological support |

Use safe smoothed estimates with denominators and support counts, and finite/missing representations supported by the chosen estimator. No raw accession, unique protein ID, target evidence code, known-target indicator, future date or label column in `X`. Term-specific statistics must be cross-fitted; encode term identity only if it supports generalization without memorization (start with ontology/statistical/prototype features, test alternatives). Avoid imputing missing signals with arbitrary scores. Optional sequence alignment is a baseline or targeted feature experiment, not a mandatory online dependency. Do not add structure, text embeddings or new modalities unless validated as necessary.

### 5.7 Positive–unlabeled handling

Represent reference labels internally as `POSITIVE`, `UNLABELED`, and separately documented `EXPLICIT_NOT` evidence. Ordinary TabICL binary classification cannot consume unknown as a scientifically valid third class or treat every missing label as a true negative. Default pilot: sample a bounded set of provisional negatives from unlabeled pairs after excluding permitted known positive closure, incompatible masks and obvious label conflicts. Match reasonable aspect/term support and sample both informative/hard and ordinary unlabeled examples; record selection policy, provisional class ratio and seed. Avoid solely dissimilar easy negatives. Explicit NOT is eligible only under compatible biological context and carefully documented rules; otherwise abstain from using it as a label.

Convert only selected provisional negatives to `0` for the binary context and positive examples to `1`. Preserve provenance of temporary labels outside `X`. If validation supports it, use a small PU bagging ensemble: multiple independently sampled unlabeled contexts, same feature schema and bounded per-pass budget, average scores; compare against the single-context variant and report extra computation. Do not claim this guarantees unbiased biological probabilities. Initial pilot can use one seeded sample; final evaluation must include a sensitivity analysis for sampling ratio/seeds and label policy. If label support is insufficient, report an explicit failure/abstention rather than falling back to random scores.

### 5.8 TabICLv2 inference and output

Use the official `TabICLClassifier` and its published classifier checkpoint; verify actual API/version, device behavior, checkpoint provenance and license. The documented default v2 checkpoint at drafting is `tabicl-classifier-v2-20260212.ckpt`; pin its immutable revision and exact digest after verification. The adapter should follow `fit(X_context, y_context)` then `predict_proba(X_query)` or the official equivalent. Here `fit` conditions the pretrained model on labeled examples; it must not update foundation model weights. Use inference/eval mode as supported. Do not implement a fake TabICL class or replace it with an LLM/classic classifier in production.

Batch candidate rows per aspect, control ensemble size and memory, and obtain the score for class `1` by class identity rather than assuming arbitrary column order. Handle model errors/OOM with a clear bounded failure; no silent fallback masquerading as the same method. Reuse the pretrained checkpoint/model resident in the worker as supported by the official API; never share mutable per-query estimator state unsafely across requests. Return raw ranking scores and, if used, explicitly versioned validation-fitted calibration. Uncalibrated scores in [0,1] are **model scores**, not verified probabilities of biological truth; context sampling changes prevalence and can affect comparability. Report the method used for score aggregation. If calibration is added, evaluate it on held-out data and acknowledge annotation incompleteness.

Apply only ontology-consistent score propagation allowed by the graph/evaluation policy (e.g. parent receives max of eligible descendant scores); preserve raw scores separately, distinguish directly scored from propagated terms, exclude already known closure from new predictions and avoid violating valid NOT restrictions. Do not invent evidence or claim causality. Provide observed supporting reference IDs, similarities, source annotations/evidence codes/references and prototype support counts when available, including limitations. A supporting neighbor is not experimental verification of the query.

## 6. Public contracts and MCP product

### 6.1 Minimal typed contracts

Define actual validated schemas and generate/reuse JSON Schema where possible. Prefer simple explicit discriminated states over generic `dict[str, Any]` payloads. Align the UI TypeScript boundary with the server contract; validate untrusted tool results rather than relying on a cast.

- `ProteinQuery`: exactly one of accession, name (+ optional organism), or single sequence; optional validated GO IDs as assumptions; optional selected aspects and bounded result limit. Normalize whitespace/case, validate alphabet and length, reject multiple FASTA entries, malformed input and conflicting identifiers. Do not send raw uploaded sequences in logs or ordinary textual summaries.
- `ResolvedProtein`: canonical identity (if known), display name, organism, length, resolution status, provenance and sequence hash internal only; disambiguation candidates when needed.
- `Annotation`: GO ID/name/aspect, evidence code/group, source, reference, relation/qualifier, date, asserted vs inherited vs user assumption, live/snapshot status.
- `Prediction`: GO ID/name/aspect, score, score kind, direct/propagated status, candidate origins, compact observed evidence, limitations. No fabricated certainty.
- `AnalysisResult`: schema version, result status, resolved protein, known annotations grouped separately, predictions grouped by aspect, assumptions, snapshot/model/method versions, source lookup timestamps, coverage and warnings, context summary and timing where useful. Keep top results bounded; full internal evidence stays internal unless safely requested.
- `ComparisonResult`: same protein and pinned snapshot/settings, before/after assumptions, aligned GO term changes (new/removed/rank/score changes with missing-score distinction), known-annotation status. Never compare scores across incompatible snapshots or methods without marking that explicitly.
- Consistent error statuses: invalid input, ambiguous identity, unsupported sequence, provider unavailable, incomplete data, insufficient context, model unavailable, capacity/budget exhausted, timeout, unauthorized. Use safe messages, no stack traces or credentials in tool results.

### 6.2 MCP tools and resources

Use FastMCP with remote Streamable HTTP (`/mcp`) over HTTPS. Prefer stateless HTTP where compatible with chosen client/resource requirements; verify initialize, tools/list, tools/call, resources/read and relevant host capability negotiation with an actual client. The server returns concise text content plus typed `structuredContent`; no huge arrays in the model-visible payload. Use resource `ui://protloom/analysis.html` with `text/html;profile=mcp-app` and correct `_meta.ui.resourceUri` (plus client-specific compatibility metadata only if documented and tested). Follow the current official MCP Apps extension rather than hand-rolling an iframe bridge. Pin compatible SDK dependencies and verify actual support; do not hard-code obsolete APIs from memory.

Initial tool surface (combine closely related operations if it improves usability, do not multiply endpoints):

| Tool | Purpose and contract |
|---|---|
| `search_proteins` | Resolve ambiguous name/organism queries; returns a bounded list of public accessions, names and organisms. No prediction or GPU. |
| `analyze_protein` | Resolve protein, retrieve and display known database annotations, optionally summarize available knowledge. No prediction unless explicitly requested through prediction tool. |
| `predict_functions` | Validated query, optional assumptions/aspects, bounded limit; runs scientific pipeline and returns real rankings with evidence. Attach analysis UI. |
| `compare_predictions` | Same protein and same snapshot; compare initial and additional assumed knowledge using bounded recomputation, return aligned results and display UI. Explicitly requested comparison only. |

Use local UI filtering and evidence expansion on the bounded result. Export the current view locally through a host-supported mechanism (download/copy as available); add `export_results` or `get_prediction_details` only if the actual host/payload constraints require them. Start with bounded synchronous analysis if it meets measured host timeouts. If not, implement a small Modal-native asynchronous job/status path (`get_analysis_status`) with unpredictable opaque IDs, ownership checks, expiry, minimal retained result data, deduplicated requests and a bounded polling strategy. Do not build a general task scheduler or separate database for jobs. No persisted private sequences by default. If the safe async design cannot be supported within current hosting/auth limits, keep the feature private and report the limitation rather than exposing job handles publicly.

Tool descriptions must specify when to use each, parameters, cost/latency implications and limitations; register correct read-only/destructive/open-world metadata under current host guidelines. Tools are logically read-only with respect to reference data; they may consume compute, so do not imply free unbounded execution. UI calls the MCP host bridge, not a public prediction REST API or direct cross-origin provider. Plain text fallback must remain scientifically useful even if the embedded view is unavailable. Test with MCP Inspector, Claude and ChatGPT if the owner's account supports it. Gemini and other hosts are not promised until compatibility is demonstrated. Do not create separate implementations for each host; use a small metadata adapter if required.

### 6.3 Interface and visual direction

Build one restrained, research-grade view designed to live inside a conversation. Prioritize scanability, a compact layout and scientific precision. Use the host theme (light/dark), accessible type and contrast, normal spacing, thin separators, one quiet accent color, and native-looking controls. No hero section, artificial gradient backgrounds, oversized cards, animated counters, excessive rounded panels, decorative AI icons, fake chat area, sidebar, marketing landing page, or redundant navigation. No fabricated model scores in production.

Display hierarchy:

1. Header: protein name/accession, organism and sequence length; subtle status and snapshot date.
2. **Known annotations:** short summary with expandable evidence list, visually distinct from new predictions and user assumptions.
3. **Predicted functions:** MF/BP/CC selector, compact ranked table (GO ID, term, score), expandable evidence and limitations. Provide sorting/filtering locally; no repeated GPU calls when switching tabs or expanding a row.
4. **Compare knowledge:** a small input/control for valid additional GO assumptions, explicit recompute action and before/after score/rank changes. No elaborate dashboard. Display assumption provenance and invalid/conflicting terms.
5. Footer: snapshot/version, data freshness warnings, concise research-use disclaimer and export action. Show explicit loading, empty, provider-degraded, unsupported and quota-exhausted states; no invented progress percentages.

Use a single self-contained bundled UI resource where possible; no third-party CDN, tracking pixels, external fonts or unnecessary network permissions. Use real structured results only. Local test fixtures must be visibly marked demo/test and excluded from production. Avoid excessive frontend dependencies; CSS and simple tables suffice. Ensure keyboard navigation, semantic controls, accessible names, visible focus, responsive narrow widths and contrast in both themes. No clinically actionable claims; this is a research tool, not a validated biological assay or medical diagnostic.

## 7. Hosting, operations and cost controls

### 7.1 Modal deployment

Use one Modal app with a lightweight CPU ASGI MCP endpoint and an on-demand scientific worker. Initially keep FAISS/DuckDB/reference lookup plus ProtT5/TabICL inference in the same scientific worker to avoid complex serialization and extra network hops; share only typed requests/results. A lightweight CPU-only path for search and known-annotation display must not start the GPU. Use `protloom-data` Volume for immutable public reference artifacts and model weights; serving mounts are read-only in practice. Use a separate controlled build function for snapshot writes. Keep Modal-specific imports in deployment adapters rather than the scientific core.

Build images from locked dependencies; avoid installing GPU/model libraries in the MCP endpoint image if not needed. Serve compiled UI HTML from the endpoint package. Use Modal-provided HTTPS URL, no purchased domain. Start with L4 (24 GB) as a candidate GPU and bounded CPU/RAM configuration (e.g. 4 vCPU / 16 GiB) only after profiling actual model/index memory and checking availability/cost; do not claim this fits until measured. Use GPU inference mode, lazy model loading and bounded concurrency, `min_containers=0`, no reservations, short idle retention tuned after measurement, strict execution timeout, bounded retries, initial GPU max containers 1, and a conservative CPU endpoint cap. Do not reserve always-on GPU. Do not enable expensive memory-snapshot or caching features without measurement. Use current Modal API parameters; verify deprecations rather than generating old syntax.

Design config for local, research, and production environments, with production disabled until real snapshot readiness and budget checks pass. Provide a documented deploy command and smoke invocation. Public liveness/readiness endpoints reveal only safe status. If data are not initialized, return explicit not-ready, not mock predictions. No automatic production deploy on every GitHub push initially. CI/CD means local/CI validation plus manually approved deployment; remote CI credentials only via approved secrets, least privilege, never a personal token in source.

### 7.2 Hard budget discipline and access control

The owner targets zero net charges for the product. Starter compute credits, storage and egress quotas are conditional and may change; budget controls and actual account balance must be verified, not inferred from marketing. Current official documentation distinguishes gross workspace usage limit from net spend limit after applicable credits. Set/verify a zero net spend limit if supported and a conservative usage cap below currently usable credits (e.g. $25 only if the full $30 credit is actually unlocked; much lower if $1 remains). Leave headroom for outstanding work, cold starts, idle time, data sync, storage, egress and retries. The owner must personally approve any payment method or billing change. No use of Modal's billed Model APIs.

Implement a default-off cloud execution gate for costly operations and a separate public-serving gate. Require explicit owner confirmation of actual usable credits and provider-side limits, with conservative per-run estimate, maximum GPU runtime and bounded job/concurrency limits before full downloads, full-corpus encoding, index builds, scheduled updates, remote research runs or public serving. Local fixture development and ordinary checks should continue without cloud access. Do not claim a local flag or estimated cost is a billing cap. If real limits cannot be verified, keep costly cloud runs and public inference disabled; deliver working code and exact instructions for the owner. Do not fabricate a provider budget API. Document manual quota review where no supported API exists.

Private testing may use a provider-supported access token or other authenticated method compatible with the actual MCP client; check the host before relying on custom headers. Do not expose Modal developer credentials to users. For a public marketplace release, use the simplest documented host-compatible authentication/access-control approach, or bounded anonymous read-only service only if abuse prevention and account-level cost protection are demonstrated. Enforce server-side request size, sequence length, result limits, per-identity rate limits where identity is reliably available, global concurrency/usage limits, timeouts, bounded queues and retry/backoff. Never trust arbitrary client-supplied identity or forwarded headers. If a hard cross-container quota counter is necessary, use a supported atomic shared mechanism (not a process-local counter or concurrent writes to DuckDB); avoid adding a new service unless justified. A local counter is adequate only for explicitly single-container private testing with documented restart behavior. Budget exhaustion returns a stable error with no worker invocation. Avoid public GPU access until these controls are verified. Do not implement a full user registration system.

### 7.3 Security, privacy and reliability

No secret keys in source, docs, command history shared with the agent, test fixtures or Git history. Use environment/platform secrets and existing local credential profiles. Redact raw user sequences, assumptions, auth headers and IDs that permit access from logs. Do not send private sequences to UniProt/QuickGO or other third parties by default. Document that the AI host and compute provider may process and retain inputs/outputs under their own policies; verify Modal function call/log retention before claiming any privacy property. No persistent user dataset, telemetry vendor, analytics or saved user history. Restrict log payloads to safe operational fields: request ID, snapshot ID, timings, counts, error category; minimize retention. Use TLS, allowlisted upstream providers, parameterized SQL, timeouts, bounded downloads, archive extraction checks (prevent path traversal), safe model sources and request validation. No arbitrary outbound URL from tool arguments. Do not return internal file paths or secrets.

Document operational steps for rollbacks, failed syncs, exhausted credits, provider downtime, model failures, data mismatch and disabling endpoint/schedule. Prefer simple standard logging and Modal metrics; no separate monitoring stack. Track cold/warm latency and actual resource use. Do not promise an SLA, permanent free hosting or zero leakage of data at the platform level.

Marketplace is the intended distribution, not an implementation blocker: first deliver a private remote MCP endpoint and test link, then prepare stable HTTPS endpoint, accurate metadata, logo asset/description, privacy/support URLs and real positive/negative test cases following the current host submission rules. Add a minimal verification route or static privacy/support page on the same deployment only when required. No invented company/support identity, public legal claims or submission without owner approval. A custom domain is not a development requirement; if domain verification or publication imposes an additional prerequisite, disclose it. Do not create marketplace listings automatically. Use GitHub documentation for permitted setup instructions and release metadata. Verify the product name before public release; ProtLoom is the owner-selected name, not a trademark clearance.

## 8. Research and scientific evaluation

Implement a reproducible experiment runner using the exact production scientific core. Research is not a second product. Use config-driven runs, immutable data snapshots, saved predictions and scripts for metrics/figures. No LLM-as-a-judge for prediction accuracy. Do not train a new foundation model. Do not make the public service run the entire benchmark. Implement the evaluation infrastructure now; expensive full experiments are a later, explicitly approved research activity.

### 8.1 Dataset and split protocol

Use official CAFA5 evaluation data and the CAFA partial-knowledge evaluator as the primary retrospective benchmark. The evaluator repository links the CAFA5 Zenodo archive (record `20186533`, with newer versions available); resolve the current authoritative version, inspect its README and pin exact version DOI, filenames and hashes. Do not assume that evaluation files contain the entire historical training/reference dataset. Obtain historical sequence and annotation releases at or before the official prediction cutoff `t0`, with recorded archival provenance, before claiming temporal validity. Use official target identities, known annotations, evaluation terms, information accretion weights and ontology under the official protocol. Evaluation ontology/term filters may be supplied to the evaluator as specified, but do not expose future-only terms or future annotations to the predictor. If the necessary historical corpus is unavailable, report that blocker and use a clearly named controlled retrospective subset only; never pass current annotations off as historical ground truth.

- Primary cohort: official partial knowledge (PK) targets per GO aspect. Secondary: official NK/LK. Follow CAFA definitions and known-term exclusion/propagation exactly; do not redefine the categories by an arbitrary annotation count.
- Validation: independent earlier temporal window or a disjoint reference-derived split, preferably grouped by sequence family/identity. Tune hyperparameters, evidence policies, context budgets, thresholds and PCA on validation only. Lock the final config before evaluating the held-out benchmark.
- Homology robustness: separate analysis using sequence alignment/identity (e.g. MMseqs2 or BLAST offline) and declared alignment coverage; predefine identity strata or family split. Embedding cosine is not sequence identity. Distinguish this stricter protocol from official CAFA comparisons.
- Rare functions: define frequency bins from eligible pre-cutoff positives, not from test outcomes. Report coverage and sample counts per aspect/tier/bin. Zero-shot GO terms with no positive reference support are out of scope for a supervised context; count applicable misses and report unsupported terms, do not drop them silently.
- Knowledge masking: for a fixed held-out set of future target annotations, reveal 0/25/50/75/100% of eligible *past* visible annotations using deterministic nested subsets and a closure-aware policy. Never reveal the evaluated future targets. Include actual partial-knowledge evaluation rather than relying solely on synthetic masking.
- Temporal adaptation: choose at least two admissible historical reference cutoffs with a final future evaluation window; update only using information available by each cutoff. Re-evaluate a consistent target cohort on subsequent unseen annotations; avoid confounding different labels/targets with improvement. Report retrospective use of newer TabICL and audit ProtT5 pretraining sources/dates where possible. Do not claim a live 2023 competition submission or fully time-blind pretrained encoder if not demonstrated.

Treat unobserved GO associations as unknown biological truth. Benchmark precision/recall is measured against available curated targets under the specified protocol, not all actual protein functions. Avoid ground truth circularity from automated labels or predicted annotations. Keep benchmark labels isolated from the engine at the process/data-path level; live network lookup disabled in research mode, including fallback paths.

### 8.2 Baselines and controlled comparisons

| Comparator | Requirement |
|---|---|
| Naive frequency | Standard sanity baseline; use official implementation/artifact or stream scores from historical frequencies. Avoid materializing a huge dense file unnecessarily. |
| BLAST annotation transfer | Strong classical sequence comparator; prefer official CAFA5 baseline predictions when compatible; otherwise run with the same temporal data. |
| ProtT5 cosine KNN | Implement same-reference weighted label transfer; also import official CAFA baseline variants where fair. |
| LightGBM | Train on eligible reference/validation history, using the same pair features and candidate set for the controlled comparison. No future labels; document supervised training cost. |
| Standard TabICLv2 | Same feature schema, candidates, B and label policy with fixed selection; include sequence-nearest selection as a strong retrieval-conditioned baseline. |
| Function-conditioned TabICLv2 | Fixed source allocation; isolates function conditioning. |
| ProtLoom adaptive | Proposed adaptive allocation/ranking; same budget and features for the primary contrast. |
| PROTEA | Closest external retrieval/reranking comparator; inspect official implementation, released artifacts and temporal PK protocol. Use the real method or verified comparable predictions; label a local LightGBM baseline as such, not as PROTEA. |
| PU-GO | Relevant incomplete-label comparator; integrate authentic implementation/predictions only if compatible with data, task, cutoff and resources. |

TabPFN is an optional secondary foundation model robustness comparator if its exact checkpoint license and compute requirements are acceptable. Do not add it to the serving stack by default. External methods that cannot be run fairly are documented as unavailable with reasons; do not invent numbers or label a placeholder as a reproduced paper. A credible manuscript still needs appropriate strong external comparisons, not just easy baselines. Use official published scores only with clearly identified protocols; do not compare leaderboard numbers across incompatible splits as if head-to-head.

### 8.3 Integrated analysis plan

Use five sections for the scientific report; a common run engine produces the supporting tables and figures.

**A. Overall predictive performance.** Evaluate each method over the same official cohort and settings, stratified by MF/BP/CC and NK/LK/PK. Primary contrast: adaptive vs fixed/function-conditioned TFM on PK, plus KNN/LightGBM and PROTEA where reproducible. Report candidate recall separately from final rankings; compare native full-system methods as well as controlled equal-candidate experiments.

**B. Component contribution / ablation.** Compare fixed, sequence-nearest, function-conditioned and adaptive contexts at identical candidate budget, feature schema, label policy and total context rows. Remove one component at a time from the full system where meaningful: protein retrieval, function prototypes, annotation relationships/features, adaptation, ontology-derived features and protein representations. If a component removal changes candidate coverage, report that explicitly and separate from reranking effects. Compare positive/unlabeled sampling ratios/seeds and optional bagging. Avoid an expensive full factorial grid; use predeclared targeted ablations.

**C. Knowledge adaptation and robustness.** Plot performance across the nested past-knowledge fractions and actual PK strata; report rare functions, low-homology proteins and relevant organisms with sample counts. Show whether adaptation helps beyond having more known labels. Do not interpret a monotonic improvement as guaranteed; report failures and heterogeneous effects.

**D. Temporal adaptation.** Compare frozen-context-updated ProtLoom with fixed supervised model, appropriately retrained LightGBM and updated KNN. Measure changes in predictive performance, update/retraining time, data preparation and total computational cost. No claim that absence of weight training is unique to ProtLoom.

**E. Computational efficiency.** Measure embedding reuse/new encoding, retrieval, DB lookup, candidate creation, context construction, TFM inference and end-to-end latency (cold/warm separated); p50/p95, throughput, peak RAM/VRAM, data/model storage and per-analysis resource cost on documented hardware. Record context/ensemble sizes, runtime versions, actual failed/timeout counts and coverage. Compare equivalent hardware/settings where possible. Measure snapshot update time/cost and realistic API latency separately from offline inference. No fabricated speedups or free-usage guarantees.

### 8.4 Metrics and reproducibility

Use the pinned official CAFA PK evaluator for primary F-max and S-min and official macro/micro or weighted variants as defined by that release; reproduce evaluator options including known-annotation exclusion, information accretion, ontology propagation and thresholds. Validate adapter output against a tiny known example. Add clearly defined AUPRC, precision/recall@K, candidate recall and prediction coverage as diagnostic measures; specify aggregation and how absent predictions count. Do not replace the official evaluator with an approximately similar metric implementation. Report paired bootstrap confidence intervals for primary differences (resample proteins, or sequence clusters where dependencies warrant; predefined seed and number of resamples), and avoid overclaiming tiny differences or multiple uncorrected comparisons. Validation-selected operational thresholds are separate from benchmark F-max computed over thresholds.

Each run stores config, code commit, dataset/model/evaluator fingerprints, seeds, hardware/software versions, elapsed times, prediction TSV (`protein_id`, `go_id`, `score`), metrics and failure/coverage counts. Write data and plots deterministically where practical; output tables should be publication-ready without manual result transcription. Keep results outside the source tree or ignored except tiny verified samples. Support resumable batches/checkpoints for long research jobs; never silently skip failed proteins. No fabricated result tables or performance claims in the README. No benchmark results unless actually executed.

### 8.5 Pilot and full-run gates

- First: deterministic unit fixtures and a small real reference subset; validate actual embedding and TabICLv2 integration with a bounded smoke test. Fixtures demonstrate wiring, not biological accuracy.
- Pilot 1: approximately 200 validation proteins, same-feature KNN/LightGBM/fixed TFM comparison; verify score distribution, candidate recall, no leakage, runtime and memory. Adjust sample size based on strata/resources. Use real data only.
- Pilot 2: approximately 1,000 independent development/validation proteins if budget allows; test function-conditioned and adaptive policies, tune context budget and PU policy. Inspect actual improvement and feasibility.
- Full benchmark: only after owner approves separate compute and data availability, freeze methodology and run official held-out cohort. The implementation is complete when the evaluation pipeline is executable and validated on an appropriate small run, not when imaginary full-benchmark numbers exist. Negative or null research results are valid; do not tune against the held-out test to manufacture improvement.

## 9. Engineering standards — non-negotiable

Write production-quality software that looks and behaves like a deliberately maintained scientific codebase, not a generated prototype. Clarity, cohesion and simplicity are the goal; do not try to disguise authorship or add artificial stylistic quirks.

- Use precise, domain-specific names; ordinary functions for transforms; small classes only for stateful resources or real contracts. Separate I/O, pure math, and orchestration. Favor composition. No gratuitous interfaces, wrappers, base classes, decorators or configuration layers.
- Consistent formatting and typing; public boundaries documented; docstrings explain scientific assumptions, shapes, units or edge cases, not obvious syntax. Comments explain why. Remove boilerplate, dead code, commented-out code, unused dependencies, debug prints and copy-pasted branches. Avoid monolithic services and excessive single-purpose files alike.
- Keep numeric operations vectorized/batched where sensible, preserve deterministic ordering and stable identifiers, handle NaN and empty arrays explicitly, use bounded memory. Profile before optimizing. Avoid dense protein × GO matrices and redundant GPU/model loads. Do not prematurely build a complex cache or distributed scheduler.
- Use narrow error types, explicit resource lifecycle, context managers and dependency injection through simple constructors/arguments. No catch-all exception that converts failure to success, no hidden retries, no hard-coded secrets, absolute personal paths or environment-specific imports in the engine. No mutable shared estimator across concurrent queries.
- Use a single validated config model with documented defaults and units. Scientific parameters belong in versioned configs; operational secrets and cloud gates belong in the environment. No undocumented magic numbers or excessive feature flags. Record decisions only when they materially affect implementation or science.
- Use the smallest frontend component set that supports the product. No generated placeholder sections, dead routes, icon libraries or dependency bloat for simple UI. Type-check at boundaries and handle real host lifecycle events. No unsolicited analytics or fake interactive functionality.
- Keep the repository navigable. `README.md` should contain a concise purpose, prerequisites, local quickstart, data/bootstrap, test and deployment instructions, research command, limitations and links to the relevant sections/docs. `AGENTS.md` should be short, point to this specification, and preserve its guardrails; do not duplicate the entire specification across several documents. Add method/data/operations docs only where code-level details need explanation. No unnecessary architectural decision bureaucracy.
- Lock Python and Node dependencies, use trustworthy official package sources, and verify licenses for model weights and data redistribution. Do not select a release license on the owner's behalf. Provide a third-party notices/source provenance inventory and flag unresolved license questions before public distribution. Never commit downloaded pretrained model weights or full datasets to GitHub.
- Prefer clean, meaningful commits per coherent milestone. No empty commits, mass generated noise, history rewriting, force pushes or changes outside the project. Do not use `--no-verify` or disable lint/tests to make a check pass. No self-congratulatory generated prose or unverified claims.

## 10. Tests and quality gates

Implement tests as part of each feature, not as a final afterthought. Tests must assert scientific behavior and real failure modes, not simply reproduce implementation internals or check that mocks return values. Use small deterministic fixtures with documented provenance. Separate offline CI, optional real-model smoke, cloud/client smoke and research jobs.

| Area | Required evidence |
|---|---|
| Input/provider contracts | Validation of accessions, ambiguous names, single sequences, special residues/length limits, GO IDs, provider pagination/timeouts, rate limiting and fallback without confusing unavailable with empty. |
| Ontology and labels | Correct relation-specific closure, obsolete/alternate IDs, root handling, evidence groups, NOT and unknown labels, target descendant masking. |
| Vectors and storage | Cosine retrieval vs direct NumPy on fixtures, stable index-ID mapping, self/duplicate exclusion, sequence hash reuse/mismatch, invalid vector rejection, read-only DB queries. |
| Candidate/context | Correct union/fusion, prototype-only candidate discovery, deterministic quota allocation, empty-pool redistribution, no duplicates, budget and diversity caps, actual adaptation as knowledge changes, same-budget fixed comparator. |
| Leakage | Hidden label cannot become a feature; query excluded from reference statistics; fold exclusions; future annotations rejected; identical feature schema; no live network in research; tests with deliberately planted target information. |
| Prediction | Official TabICL adapter smoke when model available; positive-class lookup, finite scores, insufficient classes/empty context, no fabricated fallback, valid score propagation, known vs novel separation. Test that foundation weights remain unchanged using an appropriate actual model check. |
| Snapshot lifecycle | Initial build, no-change sync, annotation-only change, changed-sequence re-encode, retired accession, incompatible embedding rejection, interrupted publish, rollback and pinned old/new reader consistency. |
| MCP integration | Real MCP initialize/list/call/resource read via supported client; schemas, metadata, valid UI MIME type, structured results, meaningful text fallback, error states, access control and request limits. |
| UI | Real contract fixture rendering, light/dark and narrow viewport, filtering without inference, assumption comparison flow, loading/error/empty states, export and keyboard accessibility. |
| Budget/security | Default-off costly operations, public gate, exhausted quota before GPU call, size/time/concurrency bounds, redacted logs, unauthorized access and job ownership/expiry if async is implemented. |
| Research | Historical cutoff, deterministic split, held-out target isolation, shared engine, evaluator smoke, prediction formatting, failure accounting and reproducible outputs. |

CI runs only bounded offline checks on pushes/PRs: Python lint/format check, typing on maintained modules, pytest, UI typecheck/tests/build and a small contract/UI smoke where feasible. Use dependency caches where safe. Never download multi-GB models or launch Modal GPU in CI by default. Run actual model, dataset, cloud and host integration checks separately when prerequisites are available. Mark skipped tests with explicit reason. Do not call fixture-only tests a production end-to-end validation.

## 11. Repository creation and developer workflow

Use the owner's existing GitHub authentication and create the repository from the coding environment. Git alone does not grant GitHub repository-creation permissions. If `gh` is available and authenticated, confirm the account and repository name availability. For a new local repository with verified files and no conflicting remote, a suitable command sequence is:

```powershell
# Example for a new project only; inspect current state first.
git init -b main
gh auth status
# Stage only inspected, non-secret, source-controlled project files.
git add -- <reviewed-files>
git diff --cached --stat
git commit -m "Initialize ProtLoom research and MCP application"
gh repo create protloom --private --source=. --remote=origin --push
```

Use actual reviewed paths in place of `<reviewed-files>`. If GitHub CLI is not authenticated, use `gh auth login` and let the owner complete the browser approval. An authorized GitHub connector may be used instead. If the repository already exists, inspect ownership, privacy and remote before connecting; never overwrite a different project or force push. If Git identity is missing, request/derive it from the authenticated account with owner consent, not an invented identity. Confirm the resulting repository is private, URL and branch are correct, and the push succeeded. Do not publish a license or change visibility without approval.

Provide verified project commands in README; these are intended shapes, not promises of preexisting entry points:

```powershell
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest
npm.cmd --prefix ui ci
npm.cmd --prefix ui run typecheck
npm.cmd --prefix ui run test
npm.cmd --prefix ui run build
```

Use real package scripts and actual dependency groups. Add one documented local MCP launch command, a fixture/reference preparation command, a dry-run sync command, a real-model smoke command, a research pilot command and a manually gated Modal deploy command. Examples must work from a fresh clone with documented prerequisites. Use normal scripts/module entry points, not a separate user-facing CLI framework. Keep platform-specific workarounds minimal and explicit. Confirm commands on the actual environment; if WSL/Linux is needed for a dependency, provide exact steps without automatically changing OS settings.

## 12. Authoritative starting references

These are verified starting points as of drafting, not immutable API contracts. Inspect current official docs when implementing. Pin exact data, code and model revisions; include proper citations/attribution in scientific outputs. Confirm licenses, source access and current hosting limits rather than inferring them. The scientific method and numeric defaults above are our proposed design, not claims made by these sources.

| Topic | Source |
|---|---|
| UniProt sequences, releases and embeddings | https://www.uniprot.org/help/downloads |
| UniProt programmatic access | https://www.uniprot.org/api-documentation |
| UniProt embedding generation background | https://research.bioinformatics.udel.edu/ProKN/uniprot_protein_embedding |
| ProtTrans / ProtT5 encoder | https://github.com/agemagician/ProtTrans · https://huggingface.co/Rostlab/prot_t5_xl_half_uniref50-enc |
| GO annotations / evidence / relation rules | https://geneontology.org/docs/go-annotations/ · https://geneontology.org/docs/guidelines-external/ · https://geneontology.org/docs/guide-go-evidence-codes/ |
| GO releases / GOA / QuickGO | https://release.geneontology.org/ · https://www.ebi.ac.uk/GOA/ · https://www.ebi.ac.uk/QuickGO/api/ |
| FAISS / DuckDB | https://github.com/facebookresearch/faiss · https://duckdb.org/docs/stable/ |
| TabICLv2 code and API | https://github.com/soda-inria/tabicl · https://tabicl.readthedocs.io/en/latest/api.html |
| CAFA5 evaluation paper | https://pmc.ncbi.nlm.nih.gov/articles/PMC13142333/ |
| CAFA5 data (follow newer-version link, pin release) | https://zenodo.org/records/20186533 |
| CAFA PK evaluator | https://github.com/claradepaolis/CAFA-evaluator-PK |
| PROTEA | https://github.com/frapercan/PROTEA · https://protea.readthedocs.io/en/stable/ |
| MCP specification and Apps SDK | https://modelcontextprotocol.io/ · https://github.com/modelcontextprotocol/ext-apps |
| FastMCP | https://gofastmcp.com/ |
| OpenAI remote MCP review / submission | https://developers.openai.com/plugins/deploy/app-review · https://developers.openai.com/plugins/deploy/submission |
| Modal | https://modal.com/docs · https://modal.com/pricing |
| Modal budgets / volumes / HTTP / schedules | https://modal.com/docs/guide/budgets · https://modal.com/docs/guide/volumes · https://modal.com/docs/guide/webhooks · https://modal.com/docs/guide/cron |
| GitHub CLI | https://cli.github.com/manual/gh_repo_create · https://cli.github.com/manual/gh_auth_status |

Before freezing the research design, perform a focused related-work check on protein embedding annotation transfer, PROTEA, positive–unlabeled GO prediction (including PU-GO), function-conditioned retrieval, tabular ICL for biomolecular tasks and adaptive ICL example selection. Establish the exact comparison/novelty boundary; do not claim global novelty from the name or use of a new model. This is a bounded literature task, not an invitation to redesign the product repeatedly.

## 13. Implementation sequence and definition of done

Work through the following increments in order. Finish each with real checks and a concise status. If an external approval is blocked, complete other independent work and clearly mark the blocked stage. Do not claim completion of the whole project if core functionality is missing. Do not wait for separate permission for routine local implementation and testing. Ask only for necessary interactive account authorization, paid/cloud actions or consequential changes to the agreed scope.

| Stage | Deliverable and exit criterion |
|---|---|
| 1. Bootstrap | Safe repository, package layout, locked dependencies, minimal CI and docs. GitHub private repository created/pushed if authorized; otherwise exact auth blocker. Local smoke checks run. |
| 2. Reference data | Actual source parsers and versioned schema, fixture plus small real-data build, index mappings, ontology rules and validation. Embedding compatibility checked or explicitly blocked. Data sync dry-run and rollback tests pass. |
| 3. Scientific core | Working candidate generation, leakage-safe feature construction, fixed/function-conditioned/adaptive context selection, PU label policy, real TabICLv2 adapter and GO-aware results. Unit/integration tests pass; bounded real-model smoke if resources authorized. No fake predictor in production. |
| 4. Research readiness | Shared-engine runner, historical dataset preparation, real baseline adapters, CAFA evaluator integration, reproducible metrics/report scripts and pilot config. Real small-data run when feasible; clearly mark unexecuted experiments and unavailable baselines. |
| 5. Product | Working MCP tools, resource and minimal interactive UI; valid text fallback, real MCP client contract test, accessibility and error states. No unrelated frontend/backend features. |
| 6. Deployment readiness | Modal app/volume/build definitions, budget/access gates, safe sync mechanism, deployment/runbook and usage checks. Actual bounded cloud deployment only after confirmed available credits, provider limits and approval. Verify endpoint and model-backed prediction; otherwise report exact blocker. |
| 7. Release readiness | Verified private GitHub push, reproducible setup, checked tests, no secrets or generated artifacts, documented limitations. Marketplace submission materials and full research compute are separate owner-approved activities; do not submit or enable anonymous public GPU access prematurely. |

### Final acceptance criteria

The agent must leave the following, not just a list of proposed future tasks:

- A coherent, maintainable repository implementing the complete agreed scope, with one reusable scientific engine and minimal adapters; dependencies locked, no placeholder business logic in production.
- Working local setup and documented commands; actual results of lint/type/build/test checks with failures fixed or specifically explained.
- A working reference preparation/sync pipeline that produces versioned FAISS and DuckDB artifacts; validated small reference data, clear full-corpus bootstrap instructions and no hidden future-data access in research.
- A real TabICLv2-based prediction path, implemented adaptive selection, documented provisional negative policy, and scientific anti-leakage tests. If genuine weights cannot be loaded due to an external limit, the implementation must remain real and that acceptance criterion must remain unverified; a fake model is not completion.
- MCP protocol/resource integration, clean embedded UI and actual local/available host smoke test, with compatibility limitations explicit.
- Reproducible research runner, evaluation adapters, baseline/pilot configs and clear distinction between real observations and planned experiments. Full benchmark outcomes are not required before compute approval and must never be fabricated.
- Modal deployment code, cost protections, private/public separation and safe operator instructions. Actual deployment status and real URL only if confirmed; no made-up endpoint. No surprise charges, no payment setting changes, no premature public release.
- A private GitHub repository and verified push where authentication permits. No secrets or large reference/model artifacts committed. If authorization is unavailable, preserve all local work and provide the exact command the owner must complete.

At handoff, give the owner a short factual summary: repository URL/branch (if created), key implementation choices and any deviations from this specification, commands executed with pass/fail/skip counts, verified data/model/snapshot versions, local run instructions, cloud cost/usage status, actual MCP endpoint/host compatibility if tested, scientific pilot results if run, and a prioritized list of remaining blockers. Distinguish **implemented**, **verified**, and **blocked/not run**. Never conceal missing functionality behind polished documentation. Do not add extra features to make the project look more impressive.

**The goal is a small, complete, scientifically defensible and professionally engineered research product — not a large generated codebase.**
