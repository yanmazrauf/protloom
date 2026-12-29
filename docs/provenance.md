# Data, model and dependency provenance

## Pinned scientific artifacts

| Artifact | Identity | How verified | Status |
|---|---|---|---|
| [ProtLoom MLPs](../deployment/model-manifest.json) | Swiss-Prot 2026_04, one full and five sequence-held-out models per aspect | Snapshot and encoder binding, SHA-256 per file, exported scores compared with PyTorch | CPU inference from NumPy weights on Modal |
| TabICLv2 classifier (research comparator) | HF `jingang/TabICL`, file `tabicl-classifier-v2-20260212.ckpt`, LFS sha256 `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0`, 110,368,038 B | Digest checked on download and at load | Offline comparisons and regression tests only |
| tabicl package | 2.2.0 (BSD-3-Clause) | `uv.lock` | Installed; API inspected |
| ProtT5 encoder | HF `Rostlab/prot_t5_xl_half_uniref50-enc`, revision `94a6abc029ae13029317b140b7424e012bf8dfbf` | HF API metadata and the snapshot's compatibility record | The public worker reuses stored reference embeddings |
| CAFA-evaluator-PK | git `claradepaolis/CAFA-evaluator-PK` @ `e386b085e204ccfbd75a4f52c1a8b25987d8b465` (cafaeval 1.2.1, GPLv3) | `uv.lock`; adapter validated on a hand-computed example | Installed (research group), run as a subprocess |
| ProteInfer | GO model 13703706 | SHA-256 checked before loading | External comparator |
| DIAMOND | Version 2.2.9 | Binary version and alignment parameters | Sequence comparison |

The [evaluation protocol](../benchmarks) identifies the GOA and PomBase
releases. [Checksums](../benchmarks/sources.json) identify the annotation
files and the exact model bundle. The repository contains derived metrics.
Protein sequences and weights remain outside Git.

Snapshot manifests record source URLs, release identifiers, checksums, the encoder
fingerprint, the evidence and propagation policy, build parameters, counts, coverage and
validation results.

## Data sources and terms

| Source | Use | Terms (verify before redistribution) |
|---|---|---|
| UniProtKB/Swiss-Prot FASTA, REST, per-protein ProtT5 embeddings | Reference proteins, identity, vectors | CC BY 4.0 (UniProt) |
| GO ontology (`go-basic.obo`) and GOA / GO annotation GAFs | Ontology, labels | CC BY 4.0 (GO Consortium / EBI GOA) |
| QuickGO REST | Live annotations for the queried accession only | EBI terms of use |
| AlphaFold DB (prediction API, PDB models) | Research structure artifact (exact-sequence matches only) | CC BY 4.0 (EMBL-EBI / DeepMind) |

## Unresolved license questions (owner decision before public distribution)

1. **ProtT5 weights**: the HF model card metadata declares no license. The ProtTrans code
   repository license does not automatically cover the weights. Confirm redistribution
   and serving terms with Rostlab.
2. **TabICL research checkpoint**. The official repository's model card lists BSD-3-Clause.
   ProtLoom checks the pinned classifier's SHA-256 at load time. [Model card](https://huggingface.co/jingang/TabICL)
3. **cafaeval (GPLv3)**: used only in the research group, as a separate process. It is not
   imported by the product package and not shipped in the deployment images.
4. **Project license**: none selected (owner decision).
5. **Foldseek (GPLv3)**: the official static Linux build is installed only in the
   research-only `structure_image` and run as a separate process. Its version and tarball
   sha256 are recorded in each structure artifact manifest. It is not shipped in serving
   images.
6. **ProDiT / generative catalogs**: license, contents and provenance have not been
   verified. No generative catalog may be published until they are reviewed.

## Third-party software (direct dependencies)

Python: duckdb (MIT), faiss-cpu (MIT), fastmcp (Apache-2.0), h5py (BSD-3), httpx (BSD-3),
numpy (BSD-3 and others), pydantic (MIT), scipy (BSD-3). The model extra adds tabicl
(BSD-3), torch (BSD-style/Apache-2.0), transformers (Apache-2.0) and sentencepiece
(Apache-2.0). Development tools are ruff, pytest, mypy and modal (Apache-2.0). The
research group adds lightgbm (MIT) and cafaeval (GPLv3).

UI: react and react-dom (MIT), @modelcontextprotocol/ext-apps (MIT), zod (MIT). Build and
test tools are vite, vitest, typescript, testing-library, jsdom and playwright.
