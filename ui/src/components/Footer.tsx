import type { Analysis } from "../schema";

export function Footer({ analysis, onExport, exportNote }: { analysis: Analysis; onExport: () => void; exportNote: string | null }) {
  const v = analysis.versions;
  return (
    <footer className="footer small">
      {analysis.warnings.map((w) => <p key={w} className="warn">{w}</p>)}
      {v && (
        <details className="disclosure">
          <summary>Data and model details</summary>
          <p className="muted">
            Snapshot {v.snapshot_id} ({v.snapshot_kind}{v.snapshot_cutoff ? `, ${v.snapshot_cutoff}` : ""})
            {v.selection_policy ? ` · ${v.selection_policy} context` : ""}
            {v.model ? ` · ${v.model}` : ""}
          </p>
        </details>
      )}
      <div className="controls">
        <button type="button" onClick={onExport}>Export TSV</button>
        {exportNote && <span className="muted" role="status">{exportNote}</span>}
      </div>
    </footer>
  );
}
