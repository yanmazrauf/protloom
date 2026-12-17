import { useState } from "react";
import { ASPECTS, ASPECT_NAMES, type Analysis, type Aspect } from "../schema";

function summarize(analysis: Analysis, aspect: Aspect) {
  const records = analysis.known_annotations.filter((a) => a.aspect === aspect);
  const { total, experimental } = analysis.annotation_counts?.[aspect] ?? {
    total: records.length,
    experimental: records.filter((a) => a.evidence_group === "experimental").length,
  };
  const names = records
    .filter((a) => a.origin === "asserted" && !a.negated)
    .sort((a, b) => Number(b.used_as_knowledge) - Number(a.used_as_knowledge))
    .map((a) => a.name);
  return {
    aspect,
    count: `${aspect} ${total} (${experimental} experimental)`,
    highlights: [...new Set(names)].slice(0, 2),
  };
}

const sources = {
  unavailable: "Annotation source unavailable. Counts are unknown.",
  none: "No database annotations for a user-provided sequence.",
  live: "Source: live UniProt/QuickGO",
  snapshot: "Source: reference snapshot",
};

export function KnownAnnotations({ analysis }: { analysis: Analysis }) {
  const [open, setOpen] = useState(false);
  const known = analysis.known_annotations;
  const summaries = ASPECTS.map((aspect) => summarize(analysis, aspect));
  const showCounts = analysis.annotation_source === "live" || analysis.annotation_source === "snapshot";
  return (
    <section aria-labelledby="known-h">
      <div className="section-head">
        <h2 id="known-h">Known annotations</h2>
        {known.length > 0 && (
          <button type="button" className="link" aria-expanded={open} onClick={() => setOpen(!open)}>
            {open ? "Hide evidence" : "Show evidence"}
          </button>
        )}
      </div>
      <p className="muted small">
        {showCounts && summaries.map((s) => s.count).join(" · ") + " — "}
        {sources[analysis.annotation_source]}
      </p>
      <dl className="known-highlights">
        {summaries.map(({ aspect, highlights }) => highlights.length > 0 && (
          <div key={aspect}>
            <dt>{ASPECT_NAMES[aspect]}</dt>
            <dd>{highlights.join("; ")}</dd>
          </div>
        ))}
      </dl>
      {analysis.assumptions.length > 0 && (
        <p className="small">
          <span className="tag assumption">User assumptions</span>{" "}
          {analysis.assumptions.map((a) => `${a.go_id} ${a.name}`).join("; ")}
        </p>
      )}
      {analysis.rejected_assumptions.map((r) => (
        <p key={r} className="small warn">Rejected assumption {r}</p>
      ))}
      {open && (
        <table className="table">
          <caption className="sr-only">Known annotations with evidence</caption>
          <thead>
            <tr><th scope="col">GO ID</th><th scope="col">Term</th><th scope="col">Aspect</th><th scope="col">Evidence</th><th scope="col">Reference</th></tr>
          </thead>
          <tbody>
            {known.map((k, i) => (
              <tr key={`${k.go_id}-${k.evidence_code}-${k.reference}-${i}`} className={k.negated ? "negated" : undefined}>
                <td className="mono">{k.go_id}</td>
                <td>{k.negated ? `NOT ${k.name}` : k.name}</td>
                <td>{k.aspect}</td>
                <td>{k.evidence_code ?? "—"}{k.used_as_knowledge ? "" : " (not used)"}</td>
                <td className="small">{k.reference ?? "—"}{k.assigned_by ? ` · ${k.assigned_by}` : ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
