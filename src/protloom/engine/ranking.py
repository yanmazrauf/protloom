"""Rank scored candidates and assemble the evidence shown with each prediction."""

from collections.abc import Mapping

import numpy as np

from protloom.config import TRANSFER_TEMPERATURE
from protloom.data.reference import AnnotationRecord
from protloom.data.vectors import Neighbors
from protloom.engine.candidates import Candidate
from protloom.engine.features import PairInputs
from protloom.engine.request import RequestState
from protloom.mlp import MLP_WEIGHT, Scores
from protloom.ontology import Aspect, Ontology
from protloom.schemas import (
    OPTIONAL_SOURCES,
    CandidateOrigin,
    EvidenceSummary,
    Prediction,
    PredictionEvidence,
    SupportingNeighbor,
)

OPTIONAL_LIMITATIONS = {
    CandidateOrigin.STRUCTURE: "Structural resemblance to annotated proteins (predicted "
    "AlphaFold DB models); similar structure does not establish equivalent function.",
    CandidateOrigin.GENERATIVE: "Experimental evidence from vetted generative research "
    "artifacts; a hypothesis source, not an experimental annotation.",
}

LIMITATIONS = (
    "Mean of TabICLv2 and available sequence and annotation support. This score is "
    "uncalibrated and requires experimental verification."
)


def propagate_scores(ontology: Ontology, raw: Mapping[str, float]) -> dict[str, tuple[float, bool]]:
    """Lift scored ancestors to their strongest scored descendant."""
    final = {go_id: (score, False) for go_id, score in raw.items()}
    for child, score in raw.items():
        for ancestor in ontology.ancestors(child):
            if ancestor in final and score > final[ancestor][0]:
                final[ancestor] = (score, True)
    return final


def rank_predictions(
    state: RequestState,
    aspect: Aspect,
    limit: int | None,
    candidates: list[Candidate] | None = None,
    raw: np.ndarray | None = None,
    inputs: PairInputs | None = None,
    *,
    neural: Scores | None = None,
) -> list[Prediction]:
    snap = state.snapshot
    candidates = list(candidates or [])
    raw_by_go = (
        {c.go_id: float(r) for c, r in zip(candidates, raw, strict=True)} if raw is not None else {}
    )
    if raw_by_go:
        # The archived tabular scorer uses the original neighborhoods.
        neighbors = state.query_neighbors
        sequence = state.sequence_vote(aspect, neighbors, TRANSFER_TEMPERATURE)
        annotation, matches = state.annotation_vote(aspect)
    else:
        sequence, annotation, matches = state.transfer(aspect)
        neighbors = state.transfer_neighbors(aspect)
    votes = {
        t: sequence.get(t, 0.0) + annotation.get(t, 0.0)
        for t in sequence.keys() | annotation.keys()
    }
    components = bool(raw_by_go) + bool(sequence) + bool(annotation)
    if not components:
        return []
    # A term supported only by the neighbors still competes in the final ranking.
    extra = sorted(
        votes.keys() - raw_by_go.keys() - state.knowledge.closure[aspect],
        key=lambda t: (-votes[t], t),
    )
    counts = state.eligible_positive_counts(np.array([snap.term_col[t] for t in extra], dtype=int))
    ranks = {t: i for i, t in enumerate(sorted(votes, key=lambda t: (-votes[t], t)), 1)}
    for t, count in zip(extra, counts, strict=True):
        if not count or state.query_not.intersection(snap.ontology.ancestors(t) | {t}):
            continue
        origins = {}
        if t in sequence:
            origins[CandidateOrigin.NEIGHBOR] = ranks[t]
        if t in annotation:
            origins[CandidateOrigin.RELATIONSHIP] = ranks[t]
        candidates.append(Candidate(snap.term_col[t], t, origins))
    model = {
        c.go_id: raw_by_go.get(c.go_id, 0.0)
        for c in candidates
        if state.taxon_id is None or state.taxon_decision(c.go_id, state.taxon_id) != "incompatible"
    }
    propagated_model = propagate_scores(snap.ontology, model) if raw_by_go else {}
    raw_scores = {t: (model[t] + votes.get(t, 0.0)) / components for t in model}
    final = {t: (v, False) for t, v in raw_scores.items()}
    if neural is not None:
        # Only supported terms enter the neural ranking, before the output limit.
        for t in model:
            base = (1 - MLP_WEIGHT) * round(raw_scores[t], 6)
            direct = neural.raw.get(t, 0.0)
            inherited = neural.propagated.get(t, 0.0)
            raw_scores[t] = base + MLP_WEIGHT * direct
            final[t] = (base + MLP_WEIGHT * inherited, inherited > direct)
    elif raw_by_go:
        for t, (score, lifted) in propagated_model.items():
            final[t] = ((score + votes.get(t, 0.0)) / components, lifted)
    order = sorted(
        (i for i, candidate in enumerate(candidates) if candidate.go_id in final),
        key=lambda i: (-final[candidates[i].go_id][0], candidates[i].go_id),
    )
    order = order[:limit] if limit else order
    names = snap.store.term_names(candidates[i].go_id for i in order)
    support_rows = _supporting_neighbors(state, neighbors, [candidates[i] for i in order], matches)
    eligible_counts = state.eligible_positive_counts(np.array([c.col for c in candidates]))
    predictions = []
    for rank, i in enumerate(order, start=1):
        cand = candidates[i]
        score, propagated = final[cand.go_id]
        proto = inputs.proto_cos[i] if inputs is not None and i < len(inputs.proto_cos) else np.nan
        term = cand.go_id
        mlp = neural.propagated.get(term) if neural is not None else None
        predictions.append(
            Prediction(
                go_id=cand.go_id,
                name=names.get(cand.go_id, cand.go_id),
                aspect=snap.term_aspect[cand.col],
                score=round(score, 6),
                raw_score=round(raw_scores[term], 6),
                transfer_score=round(votes[term] / components, 6) if neural is not None else None,
                mlp_score=round(mlp, 6) if mlp is not None else None,
                tabicl_score=round(propagated_model[term][0], 6) if raw_by_go else None,
                neighbor_score=round(sequence.get(cand.go_id, 0.0), 6) if sequence else None,
                annotation_score=round(annotation.get(cand.go_id, 0.0), 6) if annotation else None,
                propagated=propagated,
                rank=rank,
                evidence=PredictionEvidence(
                    origins=dict(cand.origins),
                    eligible_positives=int(eligible_counts[i]),
                    taxon_decision=state.taxon_decision(cand.go_id, state.taxon_id),
                    neighbors=support_rows.get(cand.col, []),
                    prototype_support=int(inputs.proto_support[i])
                    if inputs is not None and np.isfinite(proto)
                    else None,
                    prototype_similarity=round(float(proto), 4) if np.isfinite(proto) else None,
                    related_known_term=cand.related_term,
                    additional=[
                        EvidenceSummary(
                            source=record.source,
                            score=round(record.score, 4),
                            score_kind=record.score_kind,
                            version=record.source_version,
                            support=list(record.support),
                            experimental=record.experimental,
                            limitations=[OPTIONAL_LIMITATIONS[record.source]],
                        )
                        for origin, record in sorted(cand.evidence.items())
                        if origin in OPTIONAL_SOURCES
                    ],
                ),
                limitations=[
                    LIMITATIONS
                    if raw_by_go
                    else "No trained output for this term. Neural contribution is zero."
                    if neural is not None and mlp is None
                    else "Uncalibrated ranking score. Requires experimental verification."
                ],
            )
        )
    return predictions


def _supporting_neighbors(
    state: RequestState,
    neighbors: Neighbors,
    candidates: list[Candidate],
    matches: np.ndarray,
    per_term: int = 3,
) -> dict[int, list[SupportingNeighbor]]:
    """Nearest eligible reference proteins positive for each term, with the evidence
    codes of their annotations that entail it. Observed support, not verification."""
    snap = state.snapshot
    rows = neighbors.rows[0]
    sims = neighbors.similarities[0]
    if not candidates:
        return {}
    valid = (rows >= 0) & (sims > 0)
    rows, sims = rows[valid], sims[valid]
    cols = np.asarray([c.col for c in candidates])
    seq_labels = snap.labels.propagated[rows][:, cols].toarray()
    ann_labels = snap.labels.propagated[matches][:, cols].toarray()
    chosen: dict[int, list[tuple[int, float, str]]] = {}
    for j, cand in enumerate(candidates):
        hits = np.flatnonzero(seq_labels[:, j])[:per_term]
        support = [(int(rows[h]), float(sims[h]), "sequence") for h in hits]
        for h in np.flatnonzero(ann_labels[:, j])[:per_term]:
            row = int(matches[h])
            support.append((row, float(state.annotation_similarity[row]), "annotation"))
        chosen[cand.col] = support
    needed = sorted({r for v in chosen.values() for r, _, _ in v})
    records = snap.store.proteins_by_rows(needed)
    annotations = snap.store.annotations(r.protein_id for r in records.values())
    by_protein: dict[int, list[AnnotationRecord]] = {}
    for ann in annotations:
        if ann.policy_positive:
            by_protein.setdefault(ann.protein_id, []).append(ann)
    out: dict[int, list[SupportingNeighbor]] = {}
    for cand in candidates:
        items = []
        for row, sim, source in chosen[cand.col]:
            record = records[row]
            codes = sorted(
                {
                    a.evidence_code
                    for a in by_protein.get(record.protein_id, [])
                    if snap.ontology.entails(a.go_id, cand.go_id)
                }
            )
            items.append(
                SupportingNeighbor(
                    accession=record.accession,
                    similarity=round(sim, 4),
                    evidence_codes=codes,
                    source="sequence" if source == "sequence" else "annotation",
                )
            )
        out[cand.col] = items
    return out
