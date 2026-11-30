import { STATUS_TEXT, type Analysis, type Comparison } from "./schema";
import { Header } from "./components/Header";
import { KnownAnnotations } from "./components/KnownAnnotations";
import { Predictions } from "./components/Predictions";
import { Compare } from "./components/Compare";
import { Footer } from "./components/Footer";

export type ViewProps = {
  analysis: Analysis;
  comparison: Comparison | null;
  comparing: boolean;
  compareError: string | null;
  onCompare?: (terms: string[]) => void;
  onExport: () => void;
  exportNote: string | null;
};

export function View(props: ViewProps) {
  const { analysis } = props;
  const demo = analysis.versions?.snapshot_kind === "synthetic_fixture";
  const candidates = analysis.protein?.candidates ?? [];
  return (
    <main className="app">
      {demo && <p className="banner" role="note">Demo data: synthetic fixture snapshot, not biological results.</p>}
      <Header analysis={analysis} />
      {analysis.status !== "ok" && (
        <p className="notice" role="alert">
          {STATUS_TEXT[analysis.status]} {analysis.message}
        </p>
      )}
      {candidates.length > 0 && (
        <ul className="small">
          {candidates.map((c) => (
            <li key={c.accession}><span className="mono">{c.accession}</span> {c.protein_name} — {c.organism}</li>
          ))}
        </ul>
      )}
      {analysis.protein && analysis.status !== "ambiguous_identity" && <KnownAnnotations analysis={analysis} />}
      <Predictions analysis={analysis} />
      {analysis.predictions.length > 0 && (
        <Compare comparison={props.comparison} busy={props.comparing} error={props.compareError} onCompare={props.onCompare} />
      )}
      <Footer analysis={analysis} onExport={props.onExport} exportNote={props.exportNote} />
    </main>
  );
}
