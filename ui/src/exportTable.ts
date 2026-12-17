import type { Analysis } from "./schema";

const clean = (value: string) => value.replace(/[\t\r\n]+/g, " ");

/** TSV of the displayed analysis: known annotations, assumptions and predictions. */
export function analysisToTsv(analysis: Analysis): string {
  const snapshot = analysis.versions?.snapshot_id ?? "unknown";
  const rows: string[][] = [["go_id", "name", "aspect", "score", "provenance", "snapshot_id"]];
  for (const a of analysis.known_annotations) {
    if (a.negated) continue;
    const provenance = a.evidence_group === "experimental" ? "known_experimental" : `known_${a.evidence_code ?? "other"}`;
    rows.push([a.go_id, a.name, a.aspect, "", provenance, snapshot]);
  }
  for (const a of analysis.assumptions) rows.push([a.go_id, a.name, a.aspect, "", "user_assumption", snapshot]);
  for (const group of analysis.predictions) {
    for (const p of group.predictions) {
      rows.push([p.go_id, p.name, p.aspect, p.score.toFixed(4), p.propagated ? "predicted_propagated" : "predicted", snapshot]);
    }
  }
  return rows.map((r) => r.map(clean).join("\t")).join("\n") + "\n";
}

export function exportFilename(analysis: Analysis): string {
  const id = (analysis.protein?.accession ?? "sequence").replace(/[^A-Za-z0-9_-]/g, "");
  const snapshot = (analysis.versions?.snapshot_id ?? "snapshot").replace(/[^A-Za-z0-9._-]/g, "");
  return `protloom-${id}-${snapshot}.tsv`;
}

/** Companion JSON with provenance and mode metadata for the exported table. */
export function analysisMetadata(analysis: Analysis): string {
  return JSON.stringify(
    {
      protein: analysis.protein
        ? { accession: analysis.protein.accession ?? null, name: analysis.protein.display_name, organism: analysis.protein.organism ?? null }
        : null,
      versions: analysis.versions ?? null,
      evidence: analysis.evidence,
      annotation_source: analysis.annotation_source,
      warnings: analysis.warnings,
      score_kind: "model_score (uncalibrated ranking score, not a probability)",
    },
    null,
    2,
  );
}
