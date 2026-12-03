"""Bounded context construction and the four selection policies.

All policies share the candidate pool, reference eligibility, label policy, feature
builder and total budget ``B``; they differ only in how rows are allocated and ranked:

* ``fixed``: seeded, class-stratified sampling from the union of pools (standard TFM);
* ``nearest``: sequence pool only, ranked by query similarity (retrieval baseline);
* ``function_conditioned``: equal pool allocation and fixed relevance weights;
* ``adaptive``: allocation and relevance weights driven by the visible knowledge scalar
  ``k`` and the similarity scalar ``s`` (the primary hypothesis under test).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from protloom.config import SelectionPolicy
from protloom.engine.candidates import Candidate
from protloom.engine.knowledge import Category, VisibleKnowledge, _unit_hash
from protloom.engine.labels import Label, pair_labels
from protloom.engine.request import RequestState
from protloom.ontology import Aspect


class Pool(IntEnum):
    SEQUENCE = 0
    ANNOTATION = 1
    FUNCTION = 2


@dataclass
class RowPool:
    rows: np.ndarray  # reference vector rows
    cols: np.ndarray  # term columns
    pool: np.ndarray  # Pool codes (first pool that proposed the pair)
    label: np.ndarray  # Label codes

    memberships: np.ndarray  # bitmask of every source that proposed the pair

    def __len__(self) -> int:
        return len(self.rows)

    def subset(self, mask: np.ndarray) -> RowPool:
        return RowPool(
            self.rows[mask],
            self.cols[mask],
            self.pool[mask],
            self.label[mask],
            self.memberships[mask],
        )


@dataclass
class Selection:
    rows: np.ndarray
    cols: np.ndarray
    y: np.ndarray  # 1 = positive, 0 = provisional negative
    pool: np.ndarray
    allocation: dict[str, int]
    pool_rows: dict[str, int]
    shortages: list[str] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


def _row_hash(seed: int, rows: np.ndarray, cols: np.ndarray, salt: str) -> np.ndarray:
    return np.asarray([_unit_hash(seed, salt, r, c) for r, c in zip(rows, cols, strict=True)])


def build_pools(
    state: RequestState, aspect: Aspect, candidates: list[Candidate], bag: int = 0
) -> RowPool:
    """Construct deduplicated, labeled reference pairs from the three pools."""
    snap = state.snapshot
    cfg = state.method.context
    seed = state.seed + 1000 * bag
    cand_cols = np.asarray([c.col for c in candidates], dtype=np.int64)
    annotated = snap.aspect_annotated[aspect]
    parts: list[tuple[np.ndarray, np.ndarray, Pool]] = []

    # sequence pool: query neighbors × candidates
    nbr = state.query_neighbors.rows[0]
    nbr = nbr[nbr >= 0]
    if nbr.size:
        parts.append((np.repeat(nbr, len(cand_cols)), np.tile(cand_cols, len(nbr)), Pool.SEQUENCE))

    # annotation pool: proteins sharing the query's most specific visible terms
    seeds = state.informative_visible_terms(state.knowledge, cfg.annotation_pool_terms)
    if seeds:
        csc = snap.labels.propagated_csc
        shared: dict[int, int] = {}
        for term in seeds:
            seed_col = snap.term_col[term]
            for r in csc.indices[csc.indptr[seed_col] : csc.indptr[seed_col + 1]]:
                if not state.is_excluded(int(r)):
                    shared[int(r)] = shared.get(int(r), 0) + 1
        ranked = sorted(shared, key=lambda r: (-shared[r], _unit_hash(seed, "ann", r)))
        prot = np.asarray(ranked[: cfg.annotation_pool_proteins], dtype=np.int64)
        if prot.size:
            parts.append(
                (np.repeat(prot, len(cand_cols)), np.tile(cand_cols, len(prot)), Pool.ANNOTATION)
            )

    # function pool: per-candidate positives (beyond nearest neighbors) and controlled
    # unlabeled proteins studied in the same aspect
    csc = snap.labels.propagated_csc
    near = set(nbr.tolist())
    studied = np.flatnonzero(annotated)
    for col in cand_cols:
        members = [
            int(r)
            for r in csc.indices[csc.indptr[col] : csc.indptr[col + 1]]
            if not state.is_excluded(int(r))
        ]
        members.sort(key=lambda r: (r in near, _unit_hash(seed, "pos", col, r)))
        pos = members[: cfg.function_pool_positives]
        member_set = set(members)
        unl: list[int] = []
        if cfg.function_pool_unlabeled and studied.size:
            order = sorted(
                range(min(len(studied), 4 * cfg.function_pool_unlabeled + len(member_set))),
                key=lambda i: _unit_hash(seed, "unl", col, i),
            )
            start = int(_unit_hash(seed, "offset", col) * len(studied))
            for i in order:
                r = int(studied[(start + i) % len(studied)])
                if r not in member_set and not state.is_excluded(r):
                    unl.append(r)
                if len(unl) >= cfg.function_pool_unlabeled:
                    break
        prot = np.asarray(pos + unl, dtype=np.int64)
        if prot.size:
            parts.append((prot, np.full(len(prot), col, dtype=np.int64), Pool.FUNCTION))

    if not parts:
        empty = np.zeros(0, dtype=np.int64)
        return RowPool(empty, empty, empty, empty.astype(np.int8), empty)
    rows = np.concatenate([p[0] for p in parts])
    cols = np.concatenate([p[1] for p in parts])
    pools = np.concatenate([np.full(len(p[0]), p[2], dtype=np.int64) for p in parts])
    keys = rows * (len(snap.term_ids) + 1) + cols
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    memberships = np.zeros(len(first), dtype=np.int64)
    np.bitwise_or.at(memberships, inverse, 1 << pools)
    original_order = np.argsort(first)
    memberships = memberships[original_order]
    first = first[original_order]
    rows, cols, pools = rows[first], cols[first], pools[first]
    labels = pair_labels(
        snap.labels.propagated, snap.labels.negated, snap.term_ids, snap.ontology, rows, cols
    )
    eligible = (labels == Label.POSITIVE) | ((labels == Label.UNLABELED) & annotated[rows])
    eligible &= ~np.isin(rows, state.excluded)
    if snap.taxonomy.available:
        eligible &= np.array(
            [
                state.taxon_decision(str(snap.term_ids[c]), snap.row_taxa[int(r)]) != "incompatible"
                for r, c in zip(rows, cols, strict=True)
            ],
            dtype=bool,
        )
    return RowPool(
        rows[eligible], cols[eligible], pools[eligible], labels[eligible], memberships[eligible]
    )


def _ic_jaccard(a: frozenset[str], b: frozenset[str], ic: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    inter = sum(ic.get(t, 0.0) for t in a & b)
    union = sum(ic.get(t, 0.0) for t in a | b)
    return inter / union if union > 0 else 0.0


def relevance_components(
    state: RequestState,
    aspect: Aspect,
    candidates: list[Candidate],
    pool: RowPool,
    category: Category,
    *,
    observed_only: bool = False,
) -> dict[str, np.ndarray]:
    """S (query similarity), A (visible-knowledge overlap), F (candidate suitability) and
    E (evidence reliability of the label) for every pool row, each in [0, 1]."""
    snap = state.snapshot
    proteins, protein_index = np.unique(pool.rows, return_inverse=True)
    vectors = snap.vectors.vectors(proteins) if observed_only else snap.vectors.vectors(pool.rows)
    s = np.clip(vectors @ state.query_vector, 0.0, 1.0)
    if observed_only:
        s = s[protein_index]

    query_terms = state.knowledge.terms()
    a = np.zeros(len(pool))
    if query_terms:
        ic = {t: float(snap.term_ic[snap.term_col[t]]) for t in query_terms if t in snap.term_col}
        cache: dict[tuple, float] = {}
        for i in range(len(pool)):
            target = int(pool.cols[i])
            key = (int(pool.rows[i]), target)
            if key not in cache:
                vis = state.reference_visible(int(pool.rows[i]), target, aspect, category)
                for t in vis.terms() - ic.keys():
                    if t in snap.term_col:
                        ic[t] = float(snap.term_ic[snap.term_col[t]])
                cache[key] = (
                    np.nan
                    if observed_only and not vis.terms()
                    else _ic_jaccard(vis.terms(), query_terms, ic)
                )
            a[i] = cache[key]

    rank = {c.col: c.rank for c in candidates}
    n_cand = max(len(candidates), 1)
    rank_score = np.asarray([1.0 - (rank[int(c)] - 1) / n_cand for c in pool.cols])
    unique_cols, inverse = np.unique(pool.cols, return_inverse=True)
    sums, support, available = state.prototype_view(unique_cols)
    if observed_only:
        dots = (vectors.astype(np.float64) @ sums.T)[protein_index, inverse]
    else:
        dots = np.einsum("ij,ij->i", vectors.astype(np.float64), sums[inverse])
    norms2 = np.einsum("ij,ij->i", sums, sums)[inverse]
    own = (pool.label == Label.POSITIVE).astype(np.float64)  # remove the row's own vector
    loo_norm = np.sqrt(np.maximum(norms2 - 2 * own * dots + own, 1e-12))
    proto_cos = np.where(available[inverse], (dots - own) / loo_norm, 0.0)
    f = 0.5 * np.clip(proto_cos, 0.0, 1.0) + 0.5 * rank_score

    if observed_only:
        f = np.where(
            available[inverse]
            & (support[inverse] - own >= state.method.candidates.min_prototype_support),
            f,
            rank_score,
        )
    e = np.where(pool.label == Label.POSITIVE, 1.0, 0.5)
    return {"S": s, "A": a, "F": f, "E": e}


def largest_remainder(weights: dict[Pool, float], budget: int) -> dict[Pool, int]:
    total = sum(max(w, 0.0) for w in weights.values())
    if total <= 0:
        return dict.fromkeys(weights, 0)
    exact = {p: budget * max(w, 0.0) / total for p, w in weights.items()}
    quotas = {p: math.floor(v) for p, v in exact.items()}
    remaining = budget - sum(quotas.values())
    for p in sorted(exact, key=lambda p: (-(exact[p] - quotas[p]), p.value))[:remaining]:
        quotas[p] += 1
    return quotas


def policy_weights(
    policy: SelectionPolicy,
    k: float,
    s: float,
    annotation_usable: bool,
    min_function: float,
    evidence_weight: float,
) -> tuple[dict[Pool, float], dict[str, float]]:
    """Pool allocation weights and relevance weights for a policy."""
    if policy == SelectionPolicy.ADAPTIVE:
        raw = {
            Pool.SEQUENCE: 0.2 + 0.8 * s,
            Pool.ANNOTATION: 0.9 * k if annotation_usable else 0.0,
            Pool.FUNCTION: 0.4 + 0.7 * (1.0 - s),
        }
        total = sum(raw.values())
        if raw[Pool.FUNCTION] / total < min_function:
            # Raise the function share to the floor, keeping other ratios.
            others = total - raw[Pool.FUNCTION]
            raw[Pool.FUNCTION] = min_function * others / (1.0 - min_function)
        relevance = {"S": raw[Pool.SEQUENCE], "A": raw[Pool.ANNOTATION], "F": raw[Pool.FUNCTION]}
    elif policy == SelectionPolicy.FUNCTION_CONDITIONED:
        raw = {
            Pool.SEQUENCE: 1.0,
            Pool.ANNOTATION: 1.0 if annotation_usable else 0.0,
            Pool.FUNCTION: 1.0,
        }
        relevance = {"S": 1.0, "A": 1.0 if annotation_usable else 0.0, "F": 1.0}
    elif policy == SelectionPolicy.NEAREST:
        raw = {Pool.SEQUENCE: 1.0, Pool.ANNOTATION: 0.0, Pool.FUNCTION: 0.0}
        relevance = {"S": 1.0, "A": 0.0, "F": 0.0}
    else:  # FIXED: no relevance ranking, union pool
        raw = {Pool.SEQUENCE: 1.0, Pool.ANNOTATION: 1.0, Pool.FUNCTION: 1.0}
        relevance = {"S": 0.0, "A": 0.0, "F": 0.0}
    relevance["E"] = evidence_weight if policy != SelectionPolicy.FIXED else 0.0
    total = sum(relevance.values())
    if total > 0:
        relevance = {key: v / total for key, v in relevance.items()}
    return raw, relevance


def _percentiles(values: np.ndarray) -> np.ndarray:
    """Midrank percentiles with zero for a tied universe."""
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if len(unique) <= 1:
        return np.zeros(len(values))
    midranks = counts.cumsum() - (counts + 1) / 2
    return (midranks[inverse] - midranks[0]) / (midranks[-1] - midranks[0])


def _greedy_selection(
    state: RequestState,
    candidates: list[Candidate],
    pool: RowPool,
    relevance: np.ndarray,
    weights: dict[Pool, float],
    budget: int,
    strength: float,
    seed: int,
) -> Selection:
    start = time.perf_counter()
    cfg = state.method.context
    # Stable canonical pair order makes argmax ties independent of pool construction.
    order = np.lexsort((pool.cols, pool.rows))
    pool, relevance = pool.subset(order), relevance[order]
    availability = {p: int(np.count_nonzero(pool.memberships & (1 << p))) for p in Pool}
    quotas = largest_remainder({p: w for p, w in weights.items() if availability[p]}, budget)
    remaining = np.array([quotas.get(p, 0) for p in Pool])
    debits = np.zeros(len(Pool), dtype=int)
    proteins, protein = np.unique(pool.rows, return_inverse=True)
    vectors = state.snapshot.vectors.vectors(proteins)
    sample = np.random.default_rng(seed).choice(
        len(proteins), min(len(proteins), 256), replace=False
    )
    rho = 0.0
    if len(sample) >= 2:
        gram = vectors[sample] @ vectors[sample].T
        np.fill_diagonal(gram, 0)
        rho = float(np.clip(gram.max(axis=1), 0, 1).mean())
    adaptive = cfg.objective in {"coverage", "adaptive_redundancy"}
    penalty = cfg.lambda_max * (rho if adaptive else 1)
    bonus = cfg.mu_max if cfg.objective in {"coverage", "fixed_coverage"} else 0.0
    if adaptive:
        bonus *= 1 - strength / 2

    cols = np.array([c.col for c in candidates], dtype=int)
    term_by_col = {col: i for i, col in enumerate(cols)}
    term = np.array([term_by_col[col] for col in pool.cols], dtype=int)
    positive = (pool.label == Label.POSITIVE).astype(int)
    stratum = 2 * term + positive
    support = state.eligible_positive_counts(cols)
    rarity = _percentiles(1 / np.sqrt(np.maximum(support, 1)))
    priority = (_percentiles(np.array([c.fused for c in candidates])) + rarity) / 2
    stratum_used = np.zeros(2 * len(cols), dtype=int)
    term_used = np.zeros(len(cols), dtype=int)
    term_cap = max(4, math.ceil(2 * budget / max(len(cols), 1)))
    _, seq_group = np.unique(state.snapshot.row_sequence_hash[pool.rows], return_inverse=True)
    seq_used = np.zeros(len(np.unique(seq_group)), dtype=int)
    n_pos = round(budget / (1 + cfg.negative_ratio))
    class_left = np.array([budget - n_pos, n_pos])
    available = np.ones(len(pool), dtype=bool)
    redundancy = np.zeros(len(proteins))
    visited = set()
    selected: list[int] = []
    assigned: list[int] = []
    prior_similarity: list[float] = []
    for _ in range(budget):
        feasible = (
            available & (seq_used[seq_group] < cfg.per_protein_cap) & (term_used[term] < term_cap)
        )
        balanced = feasible & (class_left[positive] > 0)
        if not balanced.any():
            break
        # Prefer the underrepresented class as caps on a shared protein can bind.
        if selected:
            need = np.argmax(class_left / np.maximum([budget - n_pos, n_pos], 1))
            preferred = balanced & (positive == need)
            if preferred.any():
                balanced = preferred
        open_sources = sum(1 << p for p in Pool if remaining[p] > 0)
        within_quota = balanced & ((pool.memberships & open_sources) != 0)
        feasible = within_quota if within_quota.any() else balanced
        objective = (
            relevance
            - penalty * redundancy[protein]
            + bonus * priority[term] / (1 + stratum_used[stratum])
        )
        i = int(np.argmax(np.where(feasible, objective, -np.inf)))
        bucket = max(
            (p for p in Pool if pool.memberships[i] & (1 << p)), key=lambda p: (remaining[p], -p)
        )
        selected.append(i)
        assigned.append(bucket)
        debits[bucket] += 1
        remaining[bucket] -= 1
        class_left[positive[i]] -= 1
        seq_used[seq_group[i]] += 1
        term_used[term[i]] += 1
        stratum_used[stratum[i]] += 1
        available[i] = False
        pr = protein[i]
        prior_similarity.append(float(redundancy[pr]))
        if pr not in visited:
            redundancy = np.maximum(redundancy, np.clip(vectors @ vectors[pr], 0, 1))
            redundancy[pr] = 1.0
            visited.add(pr)
    chosen = np.array(selected, dtype=int)
    return Selection(
        rows=pool.rows[chosen],
        cols=pool.cols[chosen],
        y=positive[chosen],
        pool=np.array(assigned, dtype=int),
        allocation={p.name.lower(): int(n) for p, n in quotas.items()},
        pool_rows={p.name.lower(): n for p, n in availability.items()},
        shortages=[
            f"{p.name.lower()} quota short by {remaining[p]}" for p in Pool if remaining[p] > 0
        ],
        diagnostics={
            "objective": cfg.objective,
            "pool_size": len(pool),
            "unique_proteins": len(visited),
            "source_debits": {p.name.lower(): int(debits[p]) for p in Pool},
            "redundancy_sample": len(sample),
            "rho": rho,
            "lambda": penalty,
            "mu": bonus,
            "seed": seed,
            "neighbor_missing": not bool((state.query_neighbors.rows >= 0).any()),
            "covered_candidates": int(np.count_nonzero(term_used)),
            "uncovered_eligible_strata": len(np.unique(stratum))
            - int(np.count_nonzero(stratum_used)),
            "max_rows_per_sequence": int(seq_used.max(initial=0)),
            "mean_redundancy": float(np.mean(prior_similarity)) if prior_similarity else 0.0,
            "selection_ms": round((time.perf_counter() - start) * 1000, 3),
        },
    )


def select_context(
    state: RequestState,
    aspect: Aspect,
    candidates: list[Candidate],
    pool: RowPool,
    policy: SelectionPolicy,
    k: float,
    s: float,
    category: Category,
    bag: int = 0,
    structure_weight: float = 0.0,
) -> Selection:
    """Allocate and rank rows under the policy and budget.

    ``structure_weight`` (λ) blends normalized structural support T(p, q) into the
    relevance of rows whose protein has validated structural evidence relative to the
    query: ``R' = (1 − λ)·R + λ·T``. Rows without structural evidence keep ``R`` (missing
    evidence is not penalized); λ = 0 reproduces the standard ranking exactly.
    """
    cfg = state.method.context
    budget = cfg.budget
    seed = state.seed + 1000 * bag
    if cfg.pu_bags > 1 and len(pool):
        # PU bagging: each bag sees an independent 70% subsample of unlabeled rows.
        keep = (pool.label == Label.POSITIVE) | (_row_hash(seed, pool.rows, pool.cols, "bag") < 0.7)
        pool = pool.subset(keep)
    if policy == SelectionPolicy.NEAREST:
        pool = pool.subset(pool.pool == Pool.SEQUENCE)
    greedy = cfg.objective != "legacy" and policy == SelectionPolicy.ADAPTIVE
    annotation_rows = (
        (pool.memberships & (1 << Pool.ANNOTATION)) if greedy else pool.pool == Pool.ANNOTATION
    )
    annotation_usable = bool(state.knowledge.terms()) and bool(annotation_rows.any())
    pool_weights, rel_weights = policy_weights(
        SelectionPolicy.FUNCTION_CONDITIONED
        if greedy and cfg.objective == "fixed_coverage"
        else policy,
        k,
        s,
        annotation_usable,
        cfg.min_function_share,
        cfg.evidence_weight,
    )
    comps = relevance_components(state, aspect, candidates, pool, category, observed_only=greedy)
    score = np.zeros(len(pool))
    available_weight = np.zeros(len(pool))
    for key, weight in rel_weights.items():
        score += weight * np.nan_to_num(comps[key])
        available_weight += weight * np.isfinite(comps[key])
    if greedy:
        score /= np.maximum(available_weight, 1e-12)
    if structure_weight > 0:
        structural = state.structure_scores()
        t_score = np.asarray([structural.get(int(r), np.nan) for r in pool.rows])
        has = np.isfinite(t_score)
        score[has] = (1 - structure_weight) * score[has] + structure_weight * t_score[has]
    if greedy:
        return _greedy_selection(state, candidates, pool, score, pool_weights, budget, s, seed)
    tiebreak = _row_hash(seed, pool.rows, pool.cols, "tie")
    if policy == SelectionPolicy.FIXED:
        score = tiebreak  # seeded random order: no relevance ranking
        group = np.zeros(len(pool), dtype=np.int64)  # single union pool
        pool_weights = {Pool.SEQUENCE: 1.0}
    else:
        group = pool.pool
    order = np.lexsort((tiebreak, -score))

    available = {p: int((group == p).sum()) for p in pool_weights}
    eligible_weights = {p: w for p, w in pool_weights.items() if available.get(p, 0) > 0}
    quotas = largest_remainder(eligible_weights, budget) if eligible_weights else {}
    is_pos = pool.label == Label.POSITIVE
    pos_share = 1.0 / (1.0 + cfg.negative_ratio)
    per_term_cap = max(4, math.ceil(2 * budget / max(len(candidates), 1)))
    snap = state.snapshot
    seq_key = snap.row_sequence_hash

    taken = np.zeros(len(pool), dtype=bool)
    protein_used: dict[str, int] = {}
    term_used: dict[int, int] = {}

    def take(mask_group: np.ndarray, want_pos: bool, n: int) -> int:
        got = 0
        for i in order:
            if got >= n:
                break
            if taken[i] or not mask_group[i] or is_pos[i] != want_pos:
                continue
            pkey = seq_key[pool.rows[i]]
            if protein_used.get(pkey, 0) >= cfg.per_protein_cap:
                continue
            if term_used.get(int(pool.cols[i]), 0) >= per_term_cap:
                continue
            taken[i] = True
            protein_used[pkey] = protein_used.get(pkey, 0) + 1
            term_used[int(pool.cols[i])] = term_used.get(int(pool.cols[i]), 0) + 1
            got += 1
        return got

    shortages: list[str] = []
    deficit = {True: 0, False: 0}
    for p, quota in quotas.items():
        n_pos = round(quota * pos_share)
        for want_pos, n in ((True, n_pos), (False, quota - n_pos)):
            got = take(group == p, want_pos, n)
            deficit[want_pos] += n - got
    everything = np.ones(len(pool), dtype=bool)
    for want_pos in (True, False):
        if deficit[want_pos]:
            got = take(everything, want_pos, deficit[want_pos])
            if got < deficit[want_pos]:
                kind = "positive" if want_pos else "provisional negative"
                shortages.append(f"{deficit[want_pos] - got} {kind} rows unavailable")

    chosen = np.flatnonzero(taken)
    return Selection(
        rows=pool.rows[chosen],
        cols=pool.cols[chosen],
        y=is_pos[chosen].astype(np.int64),
        pool=pool.pool[chosen],
        allocation={
            Pool(p).name.lower() if policy != SelectionPolicy.FIXED else "union": q
            for p, q in quotas.items()
        },
        pool_rows={Pool(p).name.lower(): int((pool.pool == p).sum()) for p in Pool},
        shortages=shortages,
    )


def visible_for(
    state: RequestState,
    rows: np.ndarray,
    cols: np.ndarray,
    positive: np.ndarray,
    aspect: Aspect,
    category: Category,
) -> list[VisibleKnowledge]:
    """Visible knowledge for selected reference rows (target hidden for positives)."""
    return [
        state.reference_visible(int(r), int(c), aspect, category)
        for r, c in zip(rows, cols, strict=True)
    ]
