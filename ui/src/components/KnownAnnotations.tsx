import { useState } from "react";
import type { Analysis, Aspect } from "../schema";
import { ASPECT_NAMES } from "../schema";

const ASPECTS: Aspect[] = ["MF", "BP", "CC"];

export function KnownAnnotations({ analysis }: { analysis: Analysis }) {
  const [open, setOpen] = useState(false);
  const known = analysis.known_annotations;
  const sourceText =
    analysis.annotation_source === "unavailable"
      ? "Annotation source unavailable (this is not the same as no annotations)."
      : analysis.annotation_source === "none"
        ? "No database annotations for a user-provided sequence."
        : `Source: ${analysis.annotation_source === "live" ? "live UniProt/QuickGO" : "reference snapshot"}`;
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
        {ASPECTS.map((a) => {
          const items = known.filter((k) => k.aspect === a);
          return `${a} ${items.length} (${items.filter((k) => k.used_as_knowledge).length} experimental)`;
        }).join(" · ")}
        {" — "}
        {sourceText}
      </p>
      <dl className="known-highlights">
        {ASPECTS.map((aspect) => {
          const recorded = known.filter((a) => a.aspect === aspect && a.origin === "asserted" && !a.negated);
          const ordered = [...recorded].sort((a, b) => Number(b.used_as_knowledge) - Number(a.used_as_knowledge));
          const names = [...new Set(ordered.map((a) => a.name))].slice(0, 2);
          return names.length ? (
            <div key={aspect}><dt>{ASPECT_NAMES[aspect]}</dt><dd>{names.join("; ")}</dd></div>
          ) : null;
        })}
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
