import type { Analysis } from "../schema";

export function Header({ analysis }: { analysis: Analysis }) {
  const p = analysis.protein;
  const v = analysis.versions;
  return (
    <header className="header">
      <div>
        <h1>
          {p?.display_name ?? "Protein"}
          {p?.accession && <span className="muted"> {p.accession}</span>}
        </h1>
        <p className="muted">
          {[p?.organism, p?.length ? `${p.length} aa` : null].filter(Boolean).join(" · ")}
        </p>
      </div>
      {v && (
        <p className="muted small" aria-label="Reference snapshot">
          Snapshot {v.snapshot_cutoff ?? v.snapshot_id}
        </p>
      )}
    </header>
  );
}
