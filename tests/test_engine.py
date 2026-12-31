import numpy as np
import pytest

from protloom.config import TRANSFER_TEMPERATURE, MethodConfig, SelectionPolicy
from protloom.engine.candidates import fuse, generate_candidates
from protloom.engine.context import (
    largest_remainder,
    policy_weights,
    relevance_components,
    select_context,
)
from protloom.engine.context_pool import Pool, build_pools
from protloom.engine.features import (
    compute_pair_inputs,
    descriptor_names,
    feature_names,
    pair_features,
)
from protloom.engine.knowledge import (
    Category,
    KnownTerm,
    knowledge_scalar,
    query_knowledge,
    similarity_scalar,
    simulated_visible,
)
from protloom.engine.labels import Label, conditional_probability, pair_labels
from protloom.engine.pipeline import Engine, EngineQuery
from protloom.engine.predictor import ModelUnavailableError, TabICLScorer
from protloom.engine.ranking import propagate_scores
from protloom.engine.request import RequestState
from protloom.ontology import ROOTS, Aspect
from protloom.schemas import AspectOutcome, CandidateOrigin
from tests.conftest import reference_query, ridge_scorer

ROW = 30  # a reference protein used as query (self-exclusion must apply)


def make_state(snapshot, method, row=ROW, known=(), negated=frozenset()):
    vector, sequence, accession = reference_query(snapshot, row)
    engine = Engine(snapshot, method, ridge_scorer)
    query = EngineQuery(vector=vector, sequence=sequence, accession=accession, known=known)
    from protloom.engine.features import protein_descriptors

    return RequestState(
        snapshot=snapshot,
        method=method,
        query_vector=vector,
        query_descriptor=protein_descriptors(
            [sequence], vector[None], snapshot.pca_mean, snapshot.pca_components
        )[0],
        excluded=engine.excluded_rows(query),
        knowledge=query_knowledge(snapshot.ontology, known),
        query_not=negated,
    )


def known_terms(snapshot, row, aspect=None):
    terms = [str(snapshot.term_ids[c]) for c in snapshot.labels.direct[row].indices]
    if aspect:
        terms = [t for t in terms if snapshot.ontology.aspect(t) == aspect]
    return [KnownTerm(t, 1.0) for t in terms]


# ------------------------------------------------------------------ knowledge


def test_simulated_visible_hides_target_partition_and_recomputes_closure(snapshot):
    onto = snapshot.ontology
    mf = [
        t
        for t, a in ((t, onto.aspect(t)) for t in onto.terms if not onto.terms[t].obsolete)
        if a == Aspect.MF and onto.depth.get(t) == 3
    ]
    leaf_a, leaf_b = mf[0], mf[-1]
    parent_a = onto.parents(leaf_a)[0]
    vis = simulated_visible(
        onto, [leaf_a, leaf_b], parent_a, Aspect.MF, Category.PK, seed=0, protein_key=1
    )
    assert leaf_a not in vis.closure[Aspect.MF]  # descendant of the target is hidden
    assert parent_a not in vis.closure[Aspect.MF]  # target not re-entailed
    assert not vis.closure[Aspect.MF] & ROOTS


def test_grouped_counts_match_individual_decisions(snapshot, method, monkeypatch):
    from copy import copy

    # Isolate the snapshot-level support cache from other fixture users.
    snapshot = copy(snapshot)
    snapshot.__dict__.pop("compatible_counts", None)
    monkeypatch.setattr(snapshot.taxonomy, "available", True)
    taxa = {r: r % 2 for r in snapshot.row_taxa}
    monkeypatch.setattr(snapshot, "row_taxa", taxa)
    excluded_taxon = 1
    monkeypatch.setattr(
        type(snapshot.taxonomy),
        "decide",
        lambda self, graph, term, taxon: "incompatible" if taxon == excluded_taxon else "unknown",
    )
    state = make_state(snapshot, method)
    cols = np.arange(len(snapshot.term_ids))
    matrix = snapshot.labels.propagated_csc
    expected = [
        sum(
            r not in state.excluded and taxa[r] != excluded_taxon
            for r in matrix.indices[matrix.indptr[c] : matrix.indptr[c + 1]]
        )
        for c in cols
    ]
    np.testing.assert_array_equal(state.eligible_positive_counts(cols), expected)


def test_mask_is_label_independent(snapshot):
    onto = snapshot.ontology
    terms = [t for t in onto.terms if not onto.terms[t].obsolete and onto.depth.get(t) == 3]
    other = [t for t in terms if onto.aspect(t) == Aspect.BP][:3]
    target = next(t for t in terms if onto.aspect(t) == Aspect.MF)
    with_label = simulated_visible(
        onto, [target, *other], target, Aspect.MF, Category.PK, seed=3, protein_key=9
    )
    without = simulated_visible(onto, other, target, Aspect.MF, Category.PK, seed=3, protein_key=9)
    assert with_label == without


def test_categories_and_scalars(snapshot):
    onto = snapshot.ontology
    bp_leaf = next(
        t
        for t in onto.terms
        if not onto.terms[t].obsolete and onto.aspect(t) == Aspect.BP and onto.depth.get(t) == 3
    )
    k = query_knowledge(onto, [KnownTerm(bp_leaf, 0.8)])
    assert k.category(Aspect.BP) == Category.PK
    assert k.category(Aspect.MF) == Category.LK
    assert query_knowledge(onto, []).category(Aspect.MF) == Category.NK
    assert knowledge_scalar(query_knowledge(onto, []), Aspect.BP, 5) == 0.0
    assert 0 < knowledge_scalar(k, Aspect.BP, 5) <= 0.8
    assert similarity_scalar(float("nan"), 0.2, 0.8) == 0.0
    assert similarity_scalar(0.5, 0.2, 0.8) == pytest.approx(0.5)


# ------------------------------------------------------------------ labels


def test_pair_labels_and_explicit_not(snapshot):
    labels = snapshot.labels
    row = 0
    pos_col = labels.propagated[row].indices[0]
    neg_col = next(
        c for c in range(len(snapshot.term_ids)) if c not in labels.propagated[row].indices
    )
    out = pair_labels(
        labels.propagated,
        labels.negated,
        snapshot.term_ids,
        snapshot.ontology,
        np.array([row, row]),
        np.array([pos_col, neg_col]),
    )
    assert list(out) == [Label.POSITIVE, Label.UNLABELED]
    not_rows = np.flatnonzero(labels.negated.getnnz(axis=1))
    assert not_rows.size  # fixture contains a NOT annotation
    r = not_rows[0]
    c = labels.negated[r].indices[0]
    assert pair_labels(
        labels.propagated,
        labels.negated,
        snapshot.term_ids,
        snapshot.ontology,
        np.array([r]),
        np.array([c]),
    )[0] in (Label.EXPLICIT_NOT, Label.POSITIVE)


def test_conditional_probability_requires_support():
    prob = conditional_probability(np.array([[5, 1]]), np.array([10]), np.array([0.1, 0.1]), 1.0, 3)
    assert prob[0, 0] == pytest.approx((5 + 0.1) / 11)
    assert np.isnan(prob[0, 1])


# ------------------------------------------------------------------ candidates


def test_reciprocal_rank_fusion_math():
    ids = np.array([f"GO:{i:07d}" for i in range(5)])
    cands = fuse({CandidateOrigin.NEIGHBOR: [1, 2], CandidateOrigin.PROTOTYPE: [2, 3]}, ids, 60, 10)
    by = {c.col: c for c in cands}
    assert by[2].fused == pytest.approx(1 / 62 + 1 / 61)
    assert by[1].fused == pytest.approx(1 / 61)
    assert cands[0].col == 2 and [c.rank for c in cands] == [1, 2, 3]
    assert by[3].origins == {CandidateOrigin.PROTOTYPE: 2}


def test_candidates_exclude_known_roots_and_not(snapshot, method):
    known = known_terms(snapshot, ROW)
    state = make_state(snapshot, method, known=known)
    cc_leaf = next(
        t
        for t in snapshot.term_col
        if snapshot.ontology.aspect(t) == Aspect.CC and snapshot.ontology.depth[t] == 1
    )
    state.query_not = frozenset({cc_leaf})
    for aspect in Aspect:
        pool = generate_candidates(state, aspect)
        go_ids = {c.go_id for c in pool.candidates}
        assert not go_ids & state.knowledge.closure[aspect]
        assert not go_ids & ROOTS
        assert len(pool.candidates) <= method.candidates.max_per_aspect
        if aspect == Aspect.CC:
            assert all(cc_leaf not in snapshot.ontology.ancestors(g) | {g} for g in go_ids)


def test_prototype_source_can_add_terms_absent_from_neighbors(snapshot, method):
    state = make_state(snapshot, method)
    pool = generate_candidates(state, Aspect.MF)
    rows = state.query_neighbors.rows[0]
    neighbor_terms = {
        str(snapshot.term_ids[c])
        for c in np.unique(snapshot.labels.propagated[rows[rows >= 0]].indices)
    }
    proto_only = [c for c in pool.candidates if set(c.origins) == {CandidateOrigin.PROTOTYPE}]
    assert proto_only and all(c.go_id not in neighbor_terms for c in proto_only)


def test_relationship_source_uses_visible_knowledge(snapshot, method):
    without = generate_candidates(make_state(snapshot, method), Aspect.BP)
    with_k = generate_candidates(
        make_state(snapshot, method, known=known_terms(snapshot, ROW, Aspect.MF)), Aspect.BP
    )
    assert CandidateOrigin.RELATIONSHIP not in without.source_sizes
    assert with_k.source_sizes.get(CandidateOrigin.RELATIONSHIP, 0) > 0


# ------------------------------------------------------------------ context


@pytest.mark.parametrize("objective", ["mmr", "adaptive_redundancy", "coverage", "fixed_coverage"])
def test_coverage_selector_debits_one_membership_and_respects_budget(snapshot, objective):
    method = MethodConfig.model_validate({"context": {"objective": objective, "budget": 32}})
    state = make_state(snapshot, method, known=known_terms(snapshot, ROW))
    candidates = generate_candidates(state, Aspect.MF).candidates
    pool = build_pools(state, Aspect.MF, candidates)
    args = (state, Aspect.MF, candidates, pool, SelectionPolicy.ADAPTIVE, 0.8, 0.5, Category.PK)
    chosen = select_context(*args)
    again = select_context(*args)
    np.testing.assert_array_equal(chosen.rows, again.rows)
    np.testing.assert_array_equal(chosen.cols, again.cols)
    assert len(chosen.rows) == len(set(zip(chosen.rows, chosen.cols, strict=True))) <= 32
    assert set(chosen.y) == {0, 1}
    assert sum(chosen.diagnostics["source_debits"].values()) == len(chosen.rows)
    memberships = dict(zip(zip(pool.rows, pool.cols, strict=True), pool.memberships, strict=True))
    assert all(
        memberships[r, c] & (1 << p)
        for r, c, p in zip(chosen.rows, chosen.cols, chosen.pool, strict=True)
    )
    assert chosen.diagnostics["redundancy_sample"] <= 256


def test_largest_remainder_and_redistribution():
    q = largest_remainder({Pool.SEQUENCE: 1, Pool.ANNOTATION: 1, Pool.FUNCTION: 1}, 10)
    assert sum(q.values()) == 10 and sorted(q.values()) == [3, 3, 4]
    q = largest_remainder({Pool.SEQUENCE: 1, Pool.ANNOTATION: 0, Pool.FUNCTION: 1}, 9)
    assert q[Pool.ANNOTATION] == 0 and sum(q.values()) == 9


def test_adaptive_weights_respond_to_knowledge_and_similarity():
    low_k, _ = policy_weights(SelectionPolicy.ADAPTIVE, 0.0, 0.5, True, 0.1, 0.3)
    high_k, rel = policy_weights(SelectionPolicy.ADAPTIVE, 1.0, 0.5, True, 0.1, 0.3)
    assert low_k[Pool.ANNOTATION] == 0 < high_k[Pool.ANNOTATION]
    near, _ = policy_weights(SelectionPolicy.ADAPTIVE, 0.5, 1.0, True, 0.1, 0.3)
    far, _ = policy_weights(SelectionPolicy.ADAPTIVE, 0.5, 0.0, True, 0.1, 0.3)
    assert near[Pool.SEQUENCE] > far[Pool.SEQUENCE] and far[Pool.FUNCTION] > near[Pool.FUNCTION]
    assert sum(rel.values()) == pytest.approx(1.0)
    fc_low, _ = policy_weights(SelectionPolicy.FUNCTION_CONDITIONED, 0.0, 0.0, True, 0.1, 0.3)
    fc_high, _ = policy_weights(SelectionPolicy.FUNCTION_CONDITIONED, 1.0, 1.0, True, 0.1, 0.3)
    assert fc_low == fc_high  # independent of the query knowledge state


@pytest.mark.parametrize("policy", list(SelectionPolicy))
def test_selection_respects_budget_caps_and_exclusions(snapshot, policy):
    method = MethodConfig.model_validate({"context": {"budget": 128, "per_protein_cap": 6}})
    state = make_state(snapshot, method, known=known_terms(snapshot, ROW, Aspect.BP))
    cands = generate_candidates(state, Aspect.MF).candidates
    pool = build_pools(state, Aspect.MF, cands)
    sel = select_context(
        state, Aspect.MF, cands, pool, policy, 0.5, 0.5, state.knowledge.category(Aspect.MF)
    )
    assert len(sel.y) <= 128
    pairs = set(zip(sel.rows.tolist(), sel.cols.tolist(), strict=True))
    assert len(pairs) == len(sel.y)
    assert not set(sel.rows.tolist()) & set(state.excluded.tolist())
    hashes = [snapshot.row_sequence_hash[r] for r in sel.rows]
    assert max(hashes.count(h) for h in set(hashes)) <= 6
    assert set(np.unique(sel.y)) == {0, 1}
    if policy == SelectionPolicy.NEAREST:
        assert set(sel.pool.tolist()) == {Pool.SEQUENCE}
    if policy == SelectionPolicy.FIXED:
        assert set(sel.allocation) == {"union"}


def test_adaptive_allocation_changes_with_knowledge(snapshot, method):
    def allocation(known, k):
        state = make_state(snapshot, method, known=known)
        cands = generate_candidates(state, Aspect.MF).candidates
        pool = build_pools(state, Aspect.MF, cands)
        return select_context(
            state,
            Aspect.MF,
            cands,
            pool,
            SelectionPolicy.ADAPTIVE,
            k,
            0.5,
            state.knowledge.category(Aspect.MF),
        ).allocation

    nk = allocation((), 0.0)
    pk = allocation(known_terms(snapshot, ROW), 1.0)
    assert "annotation" not in nk or nk["annotation"] == 0
    assert pk.get("annotation", 0) > 0
    assert sum(nk.values()) == sum(pk.values()) == method.context.budget


# ------------------------------------------------------------------ features & leakage


def test_feature_schema_is_stable_and_label_free():
    names = feature_names(32)
    assert names[: len(descriptor_names(32))] == descriptor_names(32)
    assert len(names) == len(set(names))
    forbidden = ("label", "accession", "evidence_code", "protein_id", "target", "date")
    assert not [n for n in names if any(f in n for f in forbidden)]


def test_query_is_excluded_from_reference_statistics(snapshot, method):
    state = make_state(snapshot, method)
    assert ROW in state.excluded
    assert ROW not in state.query_neighbors.rows[0]
    dup = snapshot.store.protein_by_identifier("X0S000").vector_row
    dup_state = make_state(snapshot, method, row=dup)
    twin = snapshot.store.protein_by_identifier("X0S001").vector_row
    assert twin in dup_state.excluded  # identical sequence under another accession
    cols = snapshot.labels.propagated[ROW].indices
    full = snapshot.term_count[cols]
    assert np.array_equal(state.term_counts(cols), full - 1)
    _, support, _ = state.prototype_view(cols)
    raw = state.snapshot.prototypes
    for i, col in enumerate(cols):
        pos = raw.position(col)
        if pos is not None:
            assert support[i] == raw.support[pos] - 1


def test_hidden_label_cannot_change_reference_features(tmp_path, method):
    """Feature vector of row (p, g) is identical whether or not p is annotated with g."""
    import gzip

    from protloom.data.snapshots import Snapshot
    from tests.snapshot_fixture import build_fixture_snapshot

    root_a = tmp_path / "a"
    path_a, _ = build_fixture_snapshot(root_a, "a", method)
    snap_a = Snapshot(path_a)
    p_row = 57
    p_acc = snap_a.store.proteins_by_rows([p_row])[p_row].accession
    leaf_cols = [
        c
        for c in snap_a.labels.direct[p_row].indices
        if snap_a.ontology.depth[str(snap_a.term_ids[c])] == 3
    ]
    g = str(snap_a.term_ids[leaf_cols[0]])

    # Snapshot B: identical except p's annotations to g (and descendants) are removed.
    sources = root_a / "fixture-sources" / "annotations.gaf.gz"
    with gzip.open(sources, "rt") as handle:
        lines = [
            ln
            for ln in handle.read().splitlines()
            if not (f"\t{p_acc}\t" in ln and f"\t{g}\t" in ln)
        ]
    root_b = tmp_path / "b"
    import tests.snapshot_fixture as synth

    original = synth.write_fixture_sources

    def patched(directory, **kwargs):
        result = original(directory, **kwargs)
        with gzip.open(directory / "annotations.gaf.gz", "wt") as handle:
            handle.write("\n".join(lines) + "\n")
        return result

    synth.write_fixture_sources = patched
    try:
        path_b, _ = build_fixture_snapshot(root_b, "b", method)
    finally:
        synth.write_fixture_sources = original
    snap_b = Snapshot(path_b)
    assert snap_a.labels.propagated[p_row, snap_a.term_col[g]] == 1
    assert snap_b.labels.propagated[p_row, snap_b.term_col[g]] == 0

    def features(snap):
        state = make_state(snap, method, row=200, known=known_terms(snap, 200))
        category = state.knowledge.category(Aspect.MF)
        aspect = snap.ontology.aspect(g)
        col = snap.term_col[g]
        vis = [state.reference_visible(p_row, col, aspect, category)]
        return pair_features(
            compute_pair_inputs(state, aspect, np.array([p_row]), np.array([col]), vis)
        )

    fa, fb = features(snap_a), features(snap_b)
    assert np.allclose(fa, fb, atol=1e-5, equal_nan=True), np.flatnonzero(
        ~np.isclose(fa, fb, atol=1e-5, equal_nan=True)
    )
    snap_a.close()
    snap_b.close()


def test_mixed_labels_and_query_share_target_statistics(snapshot, method):
    state = make_state(snapshot, method, row=200, known=known_terms(snapshot, 200))
    eligible = np.setdiff1d(np.arange(len(snapshot.vectors)), state.excluded)
    labels = snapshot.labels.propagated[eligible].toarray().astype(bool)
    for aspect in Aspect:
        cols = state.aspect_cols(aspect)
        counts = labels[:, cols].sum(axis=0)
        cols = cols[(counts >= 8) & (counts < len(labels))]
        rows = []
        for col in cols:
            positive = eligible[np.flatnonzero(labels[:, col])[0]]
            unlabeled = eligible[np.flatnonzero(~labels[:, col])[0]]
            rows.extend([positive, unlabeled, -1])
        pair_rows = np.asarray(rows)
        visible = [state.knowledge] * len(rows)
        inputs = compute_pair_inputs(state, aspect, pair_rows, np.repeat(cols, 3), visible)
        assert len(cols) > 0
        for values in (
            inputs.term_count,
            inputs.term_ic,
            inputs.proto_support,
            inputs.cooc_max,
            inputs.cooc_mean,
        ):
            grouped = values.reshape(-1, 3)
            assert np.allclose(grouped, grouped[:, :1], equal_nan=True)


def test_sequence_relevance_is_shared_by_all_pairs_for_a_protein(snapshot, method):
    state = make_state(snapshot, method)
    aspect = Aspect.CC
    candidates = generate_candidates(state, aspect).candidates
    pool = build_pools(state, aspect, candidates)
    scores = relevance_components(state, aspect, candidates, pool, Category.NK)["S"]
    assert len(pool) > len(np.unique(pool.rows))
    for protein in np.unique(pool.rows):
        assert np.unique(scores[pool.rows == protein]).size == 1


# ------------------------------------------------------------------ predictor & pipeline


def test_score_propagation(snapshot):
    onto = snapshot.ontology
    leaf = next(t for t in snapshot.term_col if onto.depth.get(t) == 3)
    parent = onto.parents(leaf)[0]
    final = propagate_scores(onto, {leaf: 0.9, parent: 0.2})
    assert final[parent] == (0.9, True)
    assert final[leaf] == (0.9, False)
    assert set(final) == {leaf, parent}  # no new terms introduced


def test_tabicl_adapter_refuses_missing_checkpoint(tmp_path):
    with pytest.raises(ModelUnavailableError):
        TabICLScorer(tmp_path / "absent.ckpt")


def test_pipeline_end_to_end_is_deterministic_and_excludes_known(snapshot, method):
    vector, sequence, accession = reference_query(snapshot, ROW)
    known = known_terms(snapshot, ROW, Aspect.CC)
    engine = Engine(snapshot, method, ridge_scorer)
    query = EngineQuery(
        vector=vector, sequence=sequence, accession=accession, known=known, limit=None
    )
    first, second = engine.predict(query), engine.predict(query)
    closure = snapshot.ontology.closure(k.go_id for k in known)
    for a, b in zip(first.aspects, second.aspects, strict=True):
        assert a.outcome == AspectOutcome.PREDICTED
        assert [(p.go_id, p.score) for p in a.predictions] == [
            (p.go_id, p.score) for p in b.predictions
        ]
        assert not {p.go_id for p in a.predictions} & (closure | ROOTS)
        scores = {p.go_id: p.score for p in a.predictions}
        for go_id, score in scores.items():
            for anc in snapshot.ontology.ancestors(go_id):
                if anc in scores:
                    assert scores[anc] >= score - 1e-9
        assert a.context.rows <= method.context.budget
        assert all(0 <= p.score <= 1 for p in a.predictions)


def test_policies_share_candidates_and_budget(snapshot, method):
    vector, sequence, accession = reference_query(snapshot, ROW)
    engine = Engine(snapshot, method, ridge_scorer)
    query = EngineQuery(
        vector=vector, sequence=sequence, accession=accession, aspects=[Aspect.BP], limit=None
    )
    results = {p: engine.predict(query, p).aspects[0] for p in SelectionPolicy}
    candidate_sets = {p: {x.go_id for x in r.predictions} for p, r in results.items()}
    assert len({frozenset(s) for s in candidate_sets.values()}) == 1
    assert {r.context.budget for r in results.values()} == {method.context.budget}


def test_insufficient_context_abstains_without_scores(snapshot):
    method = MethodConfig.model_validate({"context": {"min_rows_per_class": 4000, "budget": 4096}})
    vector, sequence, accession = reference_query(snapshot, ROW)
    result = Engine(snapshot, method, ridge_scorer).predict(
        EngineQuery(vector=vector, sequence=sequence, accession=accession, aspects=[Aspect.MF])
    )
    assert result.aspects[0].outcome == AspectOutcome.INSUFFICIENT_CONTEXT
    assert result.aspects[0].predictions == []


def test_pu_bagging_averages_independent_contexts(snapshot):
    method = MethodConfig.model_validate({"context": {"pu_bags": 3}})
    vector, sequence, accession = reference_query(snapshot, ROW)
    calls = []

    def counting(x, y, q):
        calls.append(len(y))
        return ridge_scorer(x, y, q)

    Engine(snapshot, method, counting).predict(
        EngineQuery(vector=vector, sequence=sequence, accession=accession, aspects=[Aspect.MF])
    )
    assert len(calls) == 3


def test_joint_ranking_uses_the_union_and_filters_known_terms(snapshot, method):
    from protloom.engine.ranking import rank_predictions

    state = make_state(snapshot, method, known=known_terms(snapshot, ROW, Aspect.MF))
    aspect = Aspect.MF
    engine = Engine(snapshot, method, ridge_scorer)
    prepared = engine.prepare_aspect(state, aspect, method.context.policy)
    sequence = state.sequence_vote(aspect, state.query_neighbors, TRANSFER_TEMPERATURE)
    annotation, matches = state.annotation_vote(aspect, power=1)
    assert sequence and annotation and not set(matches).intersection(state.excluded)
    votes = sequence.keys() | annotation.keys()
    known = state.knowledge.closure[aspect]
    candidate = prepared.candidates[0]
    inputs = prepared.query_inputs
    predictions = rank_predictions(state, aspect, None, [candidate], np.array([0.8]), inputs)
    scores = {p.go_id: p for p in predictions}
    assert set(scores) == (votes - known) | {candidate.go_id}
    assert scores[candidate.go_id].tabicl_score == 0.8
    for term, prediction in scores.items():
        assert prediction.neighbor_score == pytest.approx(sequence.get(term, 0), abs=1e-6)
        assert prediction.annotation_score == pytest.approx(annotation.get(term, 0), abs=1e-6)
        assert prediction.score == pytest.approx(
            (prediction.tabicl_score + prediction.neighbor_score + prediction.annotation_score) / 3,
            abs=1.1e-6,
        )


def test_absent_annotation_channel_does_not_dilute_scores(snapshot, method):
    from protloom.engine.ranking import rank_predictions

    state = make_state(snapshot, method)
    engine = Engine(snapshot, method, ridge_scorer)
    prepared = engine.prepare_aspect(state, Aspect.MF, method.context.policy)
    predictions = rank_predictions(
        state, Aspect.MF, None, prepared.candidates[:1], np.array([0.8]), prepared.query_inputs
    )
    assert predictions
    for prediction in predictions:
        assert prediction.annotation_score is None
        assert prediction.neighbor_score is not None
        assert prediction.score == pytest.approx(
            (prediction.tabicl_score + prediction.neighbor_score) / 2, abs=1.1e-6
        )


def test_transfer_ignores_missing_labels_and_excluded_sequences(snapshot, method):
    state = make_state(snapshot, method)
    assert state.excluded.size
    for aspect in Aspect:
        sequence, annotation, rows = state.transfer(aspect)
        assert not annotation and not rows.size
        assert sequence
        assert all(0 < v <= 1 for v in sequence.values())
        assert not ROOTS.intersection(sequence)
    state = make_state(snapshot, method, known=known_terms(snapshot, ROW))
    assert np.all(state.annotation_similarity[state.excluded] == 0)
    assert np.all((state.annotation_similarity >= 0) & (state.annotation_similarity <= 1))
    for aspect in Aspect:
        _, _, rows = state.transfer(aspect)
        assert snapshot.aspect_annotated[aspect][rows].all()
        assert len(rows) <= method.candidates.neighbors


def test_annotation_transfer_uses_information_weighted_overlap(snapshot, method):
    state = make_state(snapshot, method, known=known_terms(snapshot, ROW))
    known = state.knowledge.terms()
    assert known
    row = int(state.annotation_similarity.argmax())
    direct = state.direct_terms(row)
    observed = snapshot.ontology.closure(direct) - ROOTS

    def mass(terms):
        total = 0.0
        for term in terms:
            count = state.term_counts(np.array([snapshot.term_col[term]]))[0]
            n = state.annotated_total(snapshot.ontology.aspect(term))
            total += np.log2((n + 1) / (count + 1))
        return total

    assert state.annotation_similarity[row] == pytest.approx(
        mass(known & observed) / mass(known | observed)
    )


@pytest.mark.parametrize("annotated", [False, True])
def test_default_engine_only_uses_available_votes(snapshot, method, monkeypatch, annotated):
    vector, sequence, accession = reference_query(snapshot, ROW)
    known = known_terms(snapshot, ROW) if annotated else []
    query = EngineQuery(
        vector=vector, sequence=sequence, accession=accession, known=known, limit=None
    )
    engine = Engine(snapshot, method)
    monkeypatch.setattr(
        engine, "prepare_aspect", lambda *args: pytest.fail("Unexpected context construction")
    )
    state = engine.request_state(query)
    for group in engine.predict(query).aspects:
        assert group.context is None
        seq, go, _ = state.transfer(group.aspect)
        assert bool(go) == (state.knowledge.category(group.aspect) == Category.PK)
        assert group.predictions
        for r in group.predictions:
            assert r.tabicl_score is None
            assert r.go_id not in state.knowledge.closure[group.aspect]
            expected = (seq.get(r.go_id, 0) + go.get(r.go_id, 0)) / (bool(seq) + bool(go))
            assert r.score == pytest.approx(expected, abs=1e-6)
