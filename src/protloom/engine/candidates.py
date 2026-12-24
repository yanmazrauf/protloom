"""Bounded candidate GO pool per aspect from independent evidence sources.

1. neighbor support: similarity-weighted positive labels of eligible nearest proteins;
2. function prototypes: cosine to leave-out term centroids (can surface terms absent from
   the nearest proteins);
3. known-annotation relationships: smoothed co-occurrence with visible terms plus direct
   ontology children of visible terms (proximity as evidence, never as an implied positive).

Optional channels (only when enabled, validated and applicable to the query):

4. structure: positive labels of structurally similar reference proteins (validated
   AlphaFold DB / Foldseek artifact), weighted by probability × alignment TM-score;
5. generative: cosine to vetted, pre-approved per-term generative evidence vectors.

Each source emits typed :class:`~protloom.engine.evidence.EvidenceRecord` objects and is
capped at ``per_source`` terms; all sources share the ``max_per_aspect`` limit. Sources are
fused by reciprocal rank fusion ``Σ 1/(rrf_k + rank)`` (ranks start at 1; a
missing source contributes 0) with a per-source quota for diversity. Known positive
closure, roots and terms under a query NOT annotation are removed from the novel pool.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from protloom.engine.evidence import EvidenceRecord
from protloom.engine.labels import conditional_probability, cooccurrence
from protloom.engine.request import RequestState
from protloom.ontology import ROOTS, Aspect
from protloom.schemas import CandidateOrigin


@dataclass
class Candidate:
    col: int
    go_id: str
    origins: dict[CandidateOrigin, int] = field(default_factory=dict)
    fused: float = 0.0
    rank: int = 0
    related_term: str | None = None
    evidence: dict[CandidateOrigin, EvidenceRecord] = field(default_factory=dict)


@dataclass
class CandidatePool:
    aspect: Aspect
    candidates: list[Candidate]
    source_sizes: dict[CandidateOrigin, int]
    blocked: int  # terms removed as known / root / NOT
    contributions: dict[CandidateOrigin, int] = field(default_factory=dict)


def _ranked(
    source: CandidateOrigin,
    scores: np.ndarray,
    cols: np.ndarray,
    go_ids: np.ndarray,
    limit: int,
    *,
    version: str | None = None,
    support: dict[int, tuple[str, ...]] | None = None,
) -> list[EvidenceRecord]:
    """Records ordered by descending finite positive score, ties by GO ID."""
    ok = np.isfinite(scores) & (scores > 0)
    order = sorted(np.flatnonzero(ok), key=lambda i: (-scores[i], go_ids[cols[i]]))[:limit]
    support = support or {}
    return [
        EvidenceRecord(
            source=source,
            col=int(cols[i]),
            go_id=str(go_ids[cols[i]]),
            score=float(scores[i]),
            rank=rank,
            source_version=version,
            support=support.get(int(cols[i]), ()),
        )
        for rank, i in enumerate(order, start=1)
    ]


def generate_candidates(state: RequestState, aspect: Aspect) -> CandidatePool:
    snap = state.snapshot
    cfg = state.method.candidates
    cols = state.aspect_cols(aspect)
    go_ids = snap.term_ids
    known = state.knowledge.closure[aspect]
    blocked_terms = known | ROOTS
    allowed = np.asarray(
        [
            str(go_ids[c]) not in blocked_terms
            and not (
                state.query_not
                and state.query_not & (snap.ontology.ancestors(str(go_ids[c])) | {str(go_ids[c])})
            )
            for c in cols
        ],
        dtype=bool,
    )
    eligible = cols[allowed & (state.term_counts(cols) > 0)]
    if snap.taxonomy.available and state.taxon_id is not None:
        eligible = eligible[
            np.array(
                [
                    state.taxon_decision(str(go_ids[c]), state.taxon_id) != "incompatible"
                    for c in eligible
                ],
                dtype=bool,
            )
        ]
    eligible = eligible[state.eligible_positive_counts(eligible) > 0]
    sources: dict[CandidateOrigin, list[EvidenceRecord]] = {}

    # 1. neighbor support
    rows = state.query_neighbors.rows[0]
    sims = state.query_neighbors.similarities[0]
    valid = rows >= 0
    if valid.any() and eligible.size:
        weights = np.maximum(sims[valid], 0.0)
        sub = snap.labels.propagated[rows[valid]][:, eligible]
        scores = np.asarray(sub.T @ weights).ravel()
        sources[CandidateOrigin.NEIGHBOR] = _ranked(
            CandidateOrigin.NEIGHBOR, scores, eligible, go_ids, cfg.per_source
        )

    # 2. prototypes
    if eligible.size:
        cos, _ = state.query_prototype_cosine(eligible)
        sources[CandidateOrigin.PROTOTYPE] = _ranked(
            CandidateOrigin.PROTOTYPE,
            np.where(np.isnan(cos), -np.inf, cos + 1.0),  # shifted cosine; ranking only
            eligible,
            go_ids,
            cfg.per_source,
        )

    # 3. relationships to visible knowledge
    related: dict[int, str] = {}
    visible_terms = state.informative_visible_terms(state.knowledge, 20)
    if visible_terms and eligible.size:
        given = np.asarray([snap.term_col[t] for t in visible_terms], dtype=np.int64)
        joint, marginal = cooccurrence(snap.labels.propagated_csc, given, eligible, state.excluded)
        counts = state.term_counts(eligible)
        prior = counts / max(state.annotated_total(aspect), 1)
        prob = conditional_probability(
            joint, marginal, prior, cfg.cooccurrence_smoothing, cfg.min_cooccurrence_support
        )
        has = ~np.isnan(prob).all(axis=0)
        scores = np.full(len(eligible), np.nan)
        scores[has] = np.nanmax(prob[:, has], axis=0)
        best = np.zeros(len(eligible), dtype=np.int64)
        best[has] = np.nanargmax(prob[:, has], axis=0)
        position = {int(c): i for i, c in enumerate(eligible)}
        for leaf in state.knowledge.leaves[aspect]:
            for child in snap.ontology.children(leaf):
                pos = position.get(snap.term_col.get(child, -1))
                if pos is not None and np.isnan(scores[pos]) and counts[pos] > 0:
                    scores[pos] = 1e-6 * prior[pos]  # ranked after co-occurrence evidence
                    related[int(eligible[pos])] = leaf
        for i in np.flatnonzero(has):
            related[int(eligible[i])] = visible_terms[int(best[i])]
        sources[CandidateOrigin.RELATIONSHIP] = _ranked(
            CandidateOrigin.RELATIONSHIP, scores, eligible, go_ids, cfg.per_source
        )

    # 4. structure (optional)
    s_rows, s_scores = state.structure_neighbors()
    if s_rows.size and eligible.size:
        sub_labels = snap.labels.propagated[s_rows][:, eligible]
        scores = np.asarray(sub_labels.T @ s_scores).ravel()
        accessions = state.accessions(s_rows)
        support = {
            int(eligible[j]): tuple(
                accessions[k] for k in np.flatnonzero(sub_labels[:, j].toarray().ravel())[:3]
            )
            for j in np.flatnonzero(scores > 0)
        }
        version = state.optional.structure.version if state.optional.structure else None
        sources[CandidateOrigin.STRUCTURE] = _ranked(
            CandidateOrigin.STRUCTURE,
            scores,
            eligible,
            go_ids,
            cfg.per_source,
            version=version,
            support=support,
        )

    # 5. generative (optional, vetted catalog terms only)
    catalog = state.optional.generative
    if catalog is not None and eligible.size:
        allowed_cols = {int(c) for c in eligible}
        idx = [i for i, t in enumerate(catalog.term_ids) if snap.term_col.get(t) in allowed_cols]
        if idx:
            cos = catalog.vectors[idx] @ state.query_vector
            gen_cols = np.asarray([snap.term_col[catalog.term_ids[i]] for i in idx])
            limit = min(state.method.generative.max_terms, cfg.per_source)
            ranked_scores = np.where(cos >= state.method.generative.min_cosine, cos + 1.0, -np.inf)
            sources[CandidateOrigin.GENERATIVE] = _ranked(
                CandidateOrigin.GENERATIVE,
                ranked_scores,
                gen_cols,
                go_ids,
                limit,
                version=catalog.version,
                support={int(c): (f"catalog:{catalog.version}",) for c in gen_cols},
            )

    candidates = fuse(
        {origin: [r.col for r in records] for origin, records in sources.items()},
        go_ids,
        cfg.rrf_k,
        cfg.max_per_aspect,
    )
    by_source = {origin: {r.col: r for r in records} for origin, records in sources.items()}
    for cand in candidates:
        cand.evidence = {o: by_source[o][cand.col] for o in cand.origins}
    for cand in candidates:
        cand.related_term = (
            related.get(cand.col) if CandidateOrigin.RELATIONSHIP in cand.origins else None
        )
    return CandidatePool(
        aspect=aspect,
        candidates=candidates,
        source_sizes={k: len(v) for k, v in sources.items()},
        blocked=int((~allowed).sum()),
        contributions={o: sum(o in c.origins for c in candidates) for o in sources},
    )


def fuse(
    sources: dict[CandidateOrigin, list[int]], go_ids: np.ndarray, rrf_k: int, limit: int
) -> list[Candidate]:
    """Reciprocal rank fusion with a per-source diversity quota.

    Each non-empty source first contributes its top ``limit // (2 * n_sources)`` terms;
    remaining slots are filled by fused score. Ties break by GO ID.
    """
    by_col: dict[int, Candidate] = {}
    for origin, ranked in sources.items():
        for rank, col in enumerate(ranked, start=1):
            cand = by_col.setdefault(col, Candidate(col=col, go_id=str(go_ids[col])))
            cand.origins[origin] = rank
            cand.fused += 1.0 / (rrf_k + rank)
    ordered = sorted(by_col.values(), key=lambda c: (-c.fused, c.go_id))
    active = [s for s in sources.values() if s]
    quota = limit // (2 * len(active)) if active else 0
    chosen: dict[int, Candidate] = {}
    for ranked in active:
        for col in ranked[:quota]:
            chosen.setdefault(col, by_col[col])
    for cand in ordered:
        if len(chosen) >= limit:
            break
        chosen.setdefault(cand.col, cand)
    result = sorted(chosen.values(), key=lambda c: (-c.fused, c.go_id))[:limit]
    for rank, cand in enumerate(result, start=1):
        cand.rank = rank
    return result
