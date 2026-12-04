import { useState } from "react";
import type { Comparison } from "../schema";

const GO = /^GO:\d{7}$/;

type Props = {
  comparison: Comparison | null;
  busy: boolean;
  error: string | null;
  hasPredictions: boolean;
  enrichmentAvailable: boolean;
  onPredict?: (generativeEnrichment: boolean) => void;
  onCompare?: (terms: string[], generativeEnrichment: boolean) => void;
};

export const ENRICHMENT_HELP =
  "Include available experimental functional evidence. May take longer; additional evidence is not guaranteed.";

export function Compare({ comparison, busy, error, hasPredictions, enrichmentAvailable, onCompare, onPredict }: Props) {
  const [text, setText] = useState("");
  const [enrichment, setEnrichment] = useState(false);
  const terms = text.split(/[\s,;]+/).map((t) => t.trim().toUpperCase()).filter(Boolean);
  const invalid = terms.filter((t) => !GO.test(t));
  const changes = comparison?.changes.filter((c) => c.change !== "unchanged") ?? [];
  return (
    <section aria-label="Prediction actions">
      {!hasPredictions && onPredict && (
        <button type="button" disabled={busy} onClick={() => onPredict(enrichmentAvailable && enrichment)}>
          {busy ? "Running prediction…" : "Predict functions"}
        </button>
      )}
      {error && <p className="small warn" role="alert">{error}</p>}
      <details className="disclosure" open={comparison ? true : undefined}>
        <summary>Compare with an added hypothesis</summary>
        <form className="controls" onSubmit={(e) => { e.preventDefault(); if (onCompare && terms.length && !invalid.length) onCompare(terms, enrichmentAvailable && enrichment); }}>
          <label className="small grow">
            Assume additional GO terms
            <input value={text} onChange={(e) => setText(e.target.value)} placeholder="GO:0005515, GO:0006355" aria-invalid={invalid.length > 0} />
          </label>
          {enrichmentAvailable && (
            <label className="small toggle" title={ENRICHMENT_HELP}>
              <input type="checkbox" checked={enrichment} onChange={(e) => setEnrichment(e.target.checked)} aria-describedby="enrichment-help" />
              Generative enrichment
              <span id="enrichment-help" className="sr-only">{ENRICHMENT_HELP}</span>
            </label>
          )}
          {hasPredictions && onPredict && <button type="button" disabled={busy || terms.length > 0} onClick={() => onPredict(enrichmentAvailable && enrichment)}>Predict functions</button>}
          <button type="submit" disabled={!onCompare || busy || !terms.length || invalid.length > 0}>
            {busy ? "Recomputing…" : "Recompute"}
          </button>
        </form>
        {enrichmentAvailable && enrichment && <p className="muted small">{ENRICHMENT_HELP} Applies to the next recompute.</p>}
        {invalid.length > 0 && <p className="small warn">Not GO identifiers: {invalid.join(", ")}</p>}
        {!onCompare && <p className="muted small">Comparison requires a host that supports tool calls from the view.</p>}
        {comparison && (
          <>
            <p className="small">
              Assumed: {comparison.added_assumptions.join(", ") || "none accepted"}.{" "}
              {comparison.comparable ? "Same snapshot and settings." : "Not directly comparable."}
            </p>
            {comparison.after?.rejected_assumptions.map((r) => <p key={r} className="small warn">Rejected {r}</p>)}
            <table className="table">
              <caption className="sr-only">Changes after adding assumptions</caption>
              <thead><tr><th scope="col">Change</th><th scope="col">GO ID</th><th scope="col">Term</th><th scope="col" className="num">Before</th><th scope="col" className="num">After</th></tr></thead>
              <tbody>
                {changes.map((c) => (
                  <tr key={c.go_id}>
                    <td>{c.change.replace("_", " ")}</td>
                    <td className="mono">{c.go_id}</td>
                    <td>{c.name}</td>
                    <td className="num mono">{c.before_score != null ? `${c.before_score.toFixed(3)} (#${c.before_rank})` : "—"}</td>
                    <td className="num mono">{c.after_score != null ? `${c.after_score.toFixed(3)} (#${c.after_rank})` : "—"}</td>
                  </tr>
                ))}
                {changes.length === 0 && <tr><td colSpan={5} className="muted">No ranking changes in the displayed results.</td></tr>}
              </tbody>
            </table>
          </>
        )}
      </details>
    </section>
  );
}
