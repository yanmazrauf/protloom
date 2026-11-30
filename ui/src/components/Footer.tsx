import type { Analysis } from "../schema";

export function Footer({ analysis, onExport, exportNote }: { analysis: Analysis; onExport: () => void; exportNote: string | null }) {
  const v = analysis.versions;
  return (
    <footer className="footer small">
      {analysis.warnings.map((w) => <p key={w} className="warn">{w}</p>)}
      <p className="muted">
        {v ? `Snapshot ${v.snapshot_id} (${v.snapshot_kind}${v.snapshot_cutoff ? `, ${v.snapshot_cutoff}` : ""})` : ""}
        {v?.selection_policy ? ` · ${v.selection_policy} context` : ""}
        {v?.model ? ` · ${v.model}` : ""}
      </p>
      <p className="muted">Research use only. Predictions are not experimental evidence or clinical guidance.</p>
      <div className="controls">
        <button type="button" onClick={onExport}>Export TSV</button>
        {exportNote && <span className="muted" role="status">{exportNote}</span>}
      </div>
    </footer>
  );
}
