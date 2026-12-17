"""Prepare annotation summaries and ranking changes for the client."""

from itertools import islice, zip_longest

from protloom.ontology import Aspect, EvidenceGroup, Ontology
from protloom.schemas import AnalysisResult, Annotation, AnnotationCount, Prediction, TermChange

MAX_DISPLAYED_ANNOTATIONS = 300


def summarize_annotations(result: AnalysisResult) -> AnalysisResult:
    """Bound the payload: annotation lists beyond the display cap are summarized."""
    if result.annotation_counts is not None:
        return result
    groups: dict[Aspect, list[Annotation]] = {aspect: [] for aspect in Aspect}
    for annotation in result.known_annotations:
        groups[annotation.aspect].append(annotation)
    result.annotation_counts = {
        aspect: AnnotationCount(
            total=len(records),
            experimental=sum(a.evidence_group == EvidenceGroup.EXPERIMENTAL for a in records),
        )
        for aspect, records in groups.items()
    }
    total = len(result.known_annotations)
    if total > MAX_DISPLAYED_ANNOTATIONS:
        interleaved = (a for row in zip_longest(*groups.values()) for a in row if a is not None)
        result.known_annotations = list(islice(interleaved, MAX_DISPLAYED_ANNOTATIONS))
        result.warnings.append(f"Showing {MAX_DISPLAYED_ANNOTATIONS} of {total} annotations.")
    return result


def align_changes(
    before: AnalysisResult, after: AnalysisResult, ontology: Ontology | None = None
) -> list[TermChange]:
    """Compare displayed predictions by GO ID, including newly implied terms."""

    def index(result: AnalysisResult) -> dict[str, Prediction]:
        return {p.go_id: p for group in result.predictions for p in group.predictions}

    previous, current = index(before), index(after)
    now_known = {a.go_id for a in after.assumptions}
    if ontology is not None:
        now_known = ontology.closure(now_known)

    changes = []
    for go_id, term in (previous | current).items():
        old, new = previous.get(go_id), current.get(go_id)
        if old is None:
            kind = "new"
        elif new is None:
            kind = "now_known" if go_id in now_known else "removed"
        elif abs(new.score - old.score) > 1e-6 or new.rank != old.rank:
            kind = "changed"
        else:
            kind = "unchanged"
        changes.append(
            TermChange(
                go_id=go_id,
                name=term.name,
                aspect=term.aspect,
                change=kind,
                before_score=old.score if old else None,
                after_score=new.score if new else None,
                before_rank=old.rank if old else None,
                after_rank=new.rank if new else None,
            )
        )
    order = {"new": 0, "now_known": 1, "removed": 2, "changed": 3, "unchanged": 4}
    return sorted(changes, key=lambda c: (order[c.change], c.aspect.value, c.go_id))
