"""MCP tool definitions: a thin boundary over :class:`protloom.service.ProtLoomService`.

Each tool returns a concise, scientifically useful text summary (the fallback for hosts
without MCP Apps) plus typed ``structuredContent`` validated by the embedded UI.
"""

from __future__ import annotations

from typing import Annotated

from fastmcp import FastMCP
from fastmcp.apps.config import AppConfig
from fastmcp.tools.base import ToolResult
from mcp_types import TextContent, ToolAnnotations
from pydantic import Field, ValidationError

from protloom.ontology import Aspect
from protloom.schemas import (
    SCHEMA_VERSION,
    AnalysisResult,
    AspectOutcome,
    ComparisonResult,
    ProteinQuery,
    Status,
)
from protloom.service import ProtLoomService

UI_URI = "ui://protloom/analysis.html"
_ASPECT_LABELS = {
    Aspect.MF: "Possible molecular activities",
    Aspect.BP: "Possible roles in biological processes",
    Aspect.CC: "Possible cellular locations",
}
_READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=True
)
_UI = AppConfig(resource_uri=UI_URI)

AccessionArg = Annotated[str | None, Field(description="UniProtKB accession, e.g. P69905")]
NameArg = Annotated[str | None, Field(description="Protein or gene name (with organism)")]
OrganismArg = Annotated[str | None, Field(description="Organism name or NCBI taxon ID")]
SequenceArg = Annotated[
    str | None,
    Field(
        description="One amino-acid sequence (plain or single-record FASTA). Not sent to "
        "external biological databases; processed on ProtLoom's compute provider."
    ),
]
AssumptionsArg = Annotated[
    list[str],
    Field(
        max_length=25,
        description="GO IDs to treat as assumed-true knowledge for this analysis only",
    ),
]
AspectsArg = Annotated[list[Aspect], Field(description="GO aspects: MF, BP, CC (default all)")]
LimitArg = Annotated[int, Field(ge=1, le=50, description="Predictions per aspect")]
EnrichmentArg = Annotated[
    bool,
    Field(
        description="Optional: include available vetted experimental functional evidence. "
        "May take longer; additional evidence is not guaranteed. Off by default; the "
        "standard analysis is returned when it is unavailable or not enabled."
    ),
]


def _query(**kwargs: object) -> ProteinQuery | ToolResult:
    try:
        return ProteinQuery.model_validate({k: v for k, v in kwargs.items() if v is not None})
    except ValidationError as exc:
        message = "; ".join(e["msg"] for e in exc.errors())
        return _result(AnalysisResult(status=Status.INVALID_INPUT, message=message))


def _protein_line(result: AnalysisResult) -> str:
    p = result.protein
    if p is None:
        return ""
    text = p.display_name + (f" ({p.accession})" if p.accession else "")
    if p.organism:
        text += f" — {p.organism}"
    return text + (f", {p.length} aa" if p.length else "")


def summarize(result: AnalysisResult) -> str:
    lines = []
    if result.status != Status.OK:
        lines.append(f"Status: {result.status.value}. {result.message or ''}".strip())
    if result.protein:
        lines.append(_protein_line(result))
        for cand in result.protein.candidates[:10]:
            lines.append(
                f"  candidate {cand.accession}: {cand.protein_name or ''} "
                f"[{cand.organism or 'unknown organism'}]"
            )
    if result.annotation_source == "unavailable":
        lines.append("Known annotations are unavailable for this protein in the current reference.")
    elif result.known_annotations or result.annotation_source != "none":
        counts = ", ".join(
            f"{aspect.value} {count.total} ({count.experimental} experimental)"
            for aspect, count in (result.annotation_counts or {}).items()
        )
        lines.append(f"Known annotations [{result.annotation_source}]: {counts}")
    if result.assumptions:
        lines.append("User assumptions: " + ", ".join(a.go_id for a in result.assumptions))
    for rejected in result.rejected_assumptions:
        lines.append(f"Rejected assumption {rejected}")
    for aspect in result.predictions:
        if aspect.outcome != AspectOutcome.PREDICTED:
            lines.append(
                f"{_ASPECT_LABELS[aspect.aspect]}: {aspect.outcome.value}. {aspect.message or ''}"
            )
            continue
        lines.append(f"{_ASPECT_LABELS[aspect.aspect]} (model scores, not probabilities):")
        lines.extend(
            f"- {p.name} ({p.go_id}, {p.score:.2f}{', propagated' if p.propagated else ''})"
            for p in aspect.predictions[:5]
        )
    if result.predictions or result.evidence.requested_mode != "standard":
        ev = result.evidence
        line = f"Mode: {ev.effective_mode}"
        if ev.requested_mode != ev.effective_mode:
            line += f" (requested {ev.requested_mode}; not applied)"
        optional = [
            f"{c.source.value} {c.status.value}"
            for c in ev.channels
            if c.status.value != "disabled"
        ]
        lines.append(line + (f"; optional evidence: {', '.join(optional)}" if optional else ""))
    if result.versions:
        v = result.versions
        lines.append(
            f"Snapshot {v.snapshot_id} [{v.snapshot_kind}]"
            + (f", annotation cutoff {v.snapshot_cutoff}" if v.snapshot_cutoff else "")
            + (f"; policy {v.selection_policy}" if v.selection_policy else "")
        )
        if v.snapshot_kind == "synthetic_fixture":
            lines.append("DEMO DATA: synthetic fixture, not biological results.")
    lines += [f"Warning: {w}" for w in result.warnings]
    if result.predictions:
        lines.append("Research use only; predictions are not experimental evidence.")
    return "\n".join(line for line in lines if line)


def _result(result: AnalysisResult | ComparisonResult, text: str | None = None) -> ToolResult:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": type(result).__name__,
        **result.model_dump(mode="json"),
    }
    summary = text if text is not None else summarize(result)  # type: ignore[arg-type]
    return ToolResult(
        content=[TextContent(type="text", text=summary)], structured_content=payload, is_error=False
    )


def register_tools(mcp: FastMCP, service: ProtLoomService) -> None:
    @mcp.tool(
        name="search_proteins",
        title="Search reviewed proteins",
        description="Resolve a protein or gene name (optionally with organism) to reviewed "
        "UniProtKB accessions. Use before analysis when the name is ambiguous. Fast, CPU only; "
        "no prediction.",
        annotations=_READ_ONLY,
    )
    def search_proteins(
        name: Annotated[str, Field(min_length=1, max_length=200)],
        organism: OrganismArg = None,
        limit: Annotated[int, Field(ge=1, le=25)] = 10,
    ) -> ToolResult:
        status, candidates, note = service.search(name, organism, limit)
        text = "\n".join(
            [
                f"{c.accession}\t{c.protein_name or ''}\t{c.gene or ''}\t{c.organism or ''}"
                for c in candidates
            ]
            or ["No reviewed proteins matched."]
        )
        if note:
            text += f"\n{note}"
        payload = {
            "schema_version": SCHEMA_VERSION,
            "kind": "SearchResult",
            "status": status.value,
            "message": note,
            "candidates": [c.model_dump(mode="json") for c in candidates],
        }
        return ToolResult(content=[TextContent(type="text", text=text)], structured_content=payload)

    @mcp.tool(
        name="analyze_protein",
        title="View known protein annotations",
        description="Show a protein's identity and its known GO annotations with evidence and "
        "provenance, kept separate from predictions. Identify by exactly one of accession, "
        "name (+organism) or sequence. CPU only; does not run the prediction model.",
        annotations=_READ_ONLY,
        app=_UI,
    )
    def analyze_protein(
        accession: AccessionArg = None,
        name: NameArg = None,
        organism: OrganismArg = None,
        sequence: SequenceArg = None,
    ) -> ToolResult:
        query = _query(accession=accession, name=name, organism=organism, sequence=sequence)
        if isinstance(query, ToolResult):
            return query
        return _result(service.analyze(query))

    @mcp.tool(
        name="predict_functions",
        title="Predict protein functions",
        description="Rank candidate new GO functions (MF/BP/CC) for a protein with ProtLoom's "
        "TabICLv2, sequence and annotation support, averaging available scores with observed "
        "supporting evidence. The response also includes the protein's known annotations "
        "and their evidence. Optional GO IDs are treated as user assumptions for this "
        "analysis only. Uses metered GPU/CPU compute (typically tens of seconds); rate "
        "limited. Scores are research rankings, not probabilities or experimental evidence.",
        annotations=_READ_ONLY,
        app=_UI,
    )
    def predict_functions(
        accession: AccessionArg = None,
        name: NameArg = None,
        organism: OrganismArg = None,
        sequence: SequenceArg = None,
        assumptions: AssumptionsArg | None = None,
        aspects: AspectsArg | None = None,
        limit: LimitArg = 20,
        generative_enrichment: EnrichmentArg = False,
    ) -> ToolResult:
        query = _query(
            accession=accession,
            name=name,
            organism=organism,
            sequence=sequence,
            assumptions=assumptions,
            aspects=aspects,
            limit=limit,
            generative_enrichment=generative_enrichment,
        )
        if isinstance(query, ToolResult):
            return query
        return _result(service.predict(query))

    @mcp.tool(
        name="compare_predictions",
        title="Compare protein function predictions",
        description="Recompute predictions after adding assumed GO terms and compare with the "
        "baseline using the same protein, snapshot and settings. Runs the model twice; use "
        "only when the user explicitly asks how added knowledge changes the ranking.",
        annotations=_READ_ONLY,
        app=_UI,
    )
    def compare_predictions(
        additional_assumptions: Annotated[list[str], Field(min_length=1, max_length=25)],
        accession: AccessionArg = None,
        name: NameArg = None,
        organism: OrganismArg = None,
        sequence: SequenceArg = None,
        assumptions: AssumptionsArg | None = None,
        aspects: AspectsArg | None = None,
        limit: LimitArg = 20,
        generative_enrichment: EnrichmentArg = False,
    ) -> ToolResult:
        query = _query(
            accession=accession,
            name=name,
            organism=organism,
            sequence=sequence,
            assumptions=assumptions,
            aspects=aspects,
            limit=limit,
            generative_enrichment=generative_enrichment,
        )
        if isinstance(query, ToolResult):
            return query
        comparison = service.compare(query, [a.strip().upper() for a in additional_assumptions])
        lines = [f"Comparison status: {comparison.status.value}. {comparison.message or ''}"]
        if comparison.after:
            lines.append(summarize(comparison.after))
        for change in comparison.changes:
            if change.change != "unchanged":
                lines.append(
                    f"{change.change}: {change.go_id} {change.name} "
                    f"{change.before_score} -> {change.after_score}"
                )
        return _result(comparison, "\n".join(lines))
