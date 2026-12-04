import type { Analysis } from "../schema";

export function Header({ analysis }: { analysis: Analysis }) {
  const p = analysis.protein;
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
    </header>
  );
}
