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
  onCompare?: (terms: string[], generativeEnrichment: boolean) => void;
  onPredict?: (generativeEnrichment: boolean) => void;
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
      <ModeNotice analysis={analysis} />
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
      <Predictions analysis={analysis} />
      {analysis.protein && analysis.status !== "ambiguous_identity" && <KnownAnnotations analysis={analysis} />}
      {analysis.status === "ok" && analysis.protein && (
        <Compare
          comparison={props.comparison}
          busy={props.comparing}
          error={props.compareError}
          hasPredictions={analysis.predictions.length > 0}
          enrichmentAvailable={analysis.evidence.generative_capability}
          onCompare={props.onCompare}
          onPredict={props.onPredict}
        />
      )}
      <Footer analysis={analysis} onExport={props.onExport} exportNote={props.exportNote} />
    </main>
  );
}

function ModeNotice({ analysis }: { analysis: Analysis }) {
  const ev = analysis.evidence;
  if (ev.requested_mode === "standard" && ev.effective_mode === "standard") return null;
  if (ev.requested_mode === ev.effective_mode) {
    return <p className="muted small" role="status">Generative enrichment applied (experimental evidence is labeled in term details).</p>;
  }
  const reason = ev.channels.find((c) => c.source === "generative")?.reason;
  return (
    <p className="small warn" role="status">
      Generative enrichment was requested but not applied; standard analysis shown{reason ? ` (${reason})` : ""}.
    </p>
  );
}
