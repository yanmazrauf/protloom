import { z } from "zod";

export const SCHEMA_VERSION = "1.1";

export const ASPECTS = ["MF", "BP", "CC"] as const;
const aspect = z.enum(ASPECTS);
export const ASPECT_NAMES = {
  MF: "Molecular function",
  BP: "Biological process",
  CC: "Cellular component",
} as const;
const status = z.enum([
  "ok",
  "invalid_input",
  "ambiguous_identity",
  "not_found",
  "unsupported_sequence",
  "provider_unavailable",
  "incomplete_data",
  "insufficient_context",
  "model_unavailable",
  "not_ready",
  "capacity_exhausted",
  "timeout",
  "unauthorized",
]);

const source = z.enum(["neighbor", "prototype", "relationship", "structure", "generative"]);
const channel = z.object({
  source,
  status: z.enum(["disabled", "available", "unavailable", "ineligible", "budget_blocked", "failed"]),
  version: z.string().nullish(),
  candidates: z.number(),
  reason: z.string().nullish(),
});
const mode = z.enum(["standard", "generative_enrichment"]);
const evidenceStatus = z.object({
  requested_mode: mode,
  effective_mode: mode,
  generative_capability: z.boolean(),
  channels: z.array(channel),
});

const candidate = z.object({
  accession: z.string(),
  entry_name: z.string().nullish(),
  protein_name: z.string().nullish(),
  gene: z.string().nullish(),
  organism: z.string().nullish(),
  taxon_id: z.number().nullish(),
  length: z.number().nullish(),
  reviewed: z.boolean().nullish(),
});

const protein = z.object({
  status: z.enum(["resolved", "ambiguous", "sequence_only"]),
  accession: z.string().nullish(),
  display_name: z.string(),
  organism: z.string().nullish(),
  taxon_id: z.number().nullish(),
  length: z.number().nullish(),
  source: z.enum(["live", "snapshot", "user_sequence"]),
  candidates: z.array(candidate),
});

const annotation = z.object({
  go_id: z.string(),
  name: z.string(),
  aspect,
  origin: z.enum(["asserted", "inherited", "user_assumption"]),
  evidence_code: z.string().nullish(),
  evidence_group: z.string().nullish(),
  relation: z.string().nullish(),
  negated: z.boolean(),
  reference: z.string().nullish(),
  assigned_by: z.string().nullish(),
  date: z.string().nullish(),
  source: z.enum(["live", "snapshot", "user"]),
  used_as_knowledge: z.boolean(),
});

const prediction = z.object({
  go_id: z.string(),
  name: z.string(),
  aspect,
  score: z.number().min(0).max(1),
  raw_score: z.number().nullish(),
  transfer_score: z.number().min(0).max(1).nullish(),
  mlp_score: z.number().min(0).max(1).nullish(),
  neighbor_score: z.number().min(0).max(1).nullish(),
  annotation_score: z.number().min(0).max(1).nullish(),
  score_kind: z.literal("model_score"),
  propagated: z.boolean(),
  rank: z.number().int().min(1),
  evidence: z.object({
    origins: z.record(z.string(), z.number()),
    neighbors: z.array(
      z.object({ accession: z.string(), similarity: z.number(), source: z.enum(["sequence", "annotation"]).optional(), evidence_codes: z.array(z.string()) }),
    ),
    eligible_positives: z.number().int().nonnegative().nullish(),
    taxon_decision: z.enum(['compatible', 'incompatible', 'unknown']).optional(),
    prototype_support: z.number().nullish(),
    prototype_similarity: z.number().nullish(),
    related_known_term: z.string().nullish(),
    additional: z
      .array(
        z.object({
          source,
          score: z.number(),
          score_kind: z.string(),
          version: z.string().nullish(),
          support: z.array(z.string()),
          experimental: z.boolean(),
          limitations: z.array(z.string()),
        }),
      )
      .default([]),
  }),
  limitations: z.array(z.string()),
});

const context = z.object({
  policy: z.string(),
  budget: z.number(),
  rows: z.number(),
  positives: z.number(),
  negatives: z.number(),
  pool_rows: z.record(z.string(), z.number()),
  knowledge_scalar: z.number(),
  similarity_scalar: z.number(),
  knowledge_category: z.enum(["NK", "LK", "PK"]),
  candidates: z.number(),
  unsupported_candidates: z.number(),
  shortages: z.array(z.string()),
  candidate_sources: z.record(z.string(), z.number()).default({}),
});

const aspectPredictions = z.object({
  aspect,
  mlp_head: z.string().nullish(),
  outcome: z.enum(["predicted", "insufficient_context", "no_candidates"]),
  predictions: z.array(prediction),
  context: context.nullish(),
  message: z.string().nullish(),
});

const versions = z.object({
  schema_version: z.string(),
  snapshot_id: z.string(),
  snapshot_cutoff: z.string().nullish(),
  snapshot_created_at: z.string().nullish(),
  uniprot_release: z.string().nullish(),
  snapshot_kind: z.enum(["production", "research", "synthetic_fixture", "real_subset"]),
  model_bundle: z.string().nullish(),
  method_fingerprint: z.string().nullish(),
  selection_policy: z.string().nullish(),
  model: z.string().nullish(),
  encoder: z.string().nullish(),
});

export const analysisSchema = z.object({
  status,
  message: z.string().nullish(),
  protein: protein.nullish(),
  known_annotations: z.array(annotation),
  annotation_counts: z.object({
    MF: z.object({ total: z.number(), experimental: z.number() }),
    BP: z.object({ total: z.number(), experimental: z.number() }),
    CC: z.object({ total: z.number(), experimental: z.number() }),
  }).nullish(),
  assumptions: z.array(annotation),
  rejected_assumptions: z.array(z.string()),
  predictions: z.array(aspectPredictions),
  versions: versions.nullish(),
  evidence: evidenceStatus,
  annotation_source: z.enum(["live", "snapshot", "unavailable", "none"]),
  lookup_time: z.string().nullish(),
  warnings: z.array(z.string()),
  timing_ms: z.record(z.string(), z.number()),
});

const termChange = z.object({
  go_id: z.string(),
  name: z.string(),
  aspect,
  change: z.enum(["new", "removed", "changed", "unchanged", "now_known"]),
  before_score: z.number().nullish(),
  after_score: z.number().nullish(),
  before_rank: z.number().nullish(),
  after_rank: z.number().nullish(),
});

export const comparisonSchema = z.object({
  status,
  message: z.string().nullish(),
  before: analysisSchema.nullish(),
  after: analysisSchema.nullish(),
  added_assumptions: z.array(z.string()),
  changes: z.array(termChange),
  comparable: z.boolean(),
});

export type Aspect = z.infer<typeof aspect>;
export type Status = z.infer<typeof status>;
export type Analysis = z.infer<typeof analysisSchema>;
export type Comparison = z.infer<typeof comparisonSchema>;
export type Prediction = z.infer<typeof prediction>;
export type AnnotationT = z.infer<typeof annotation>;
export type TermChange = z.infer<typeof termChange>;
export type EvidenceStatusT = z.infer<typeof evidenceStatus>;

export type Payload =
  | { kind: "analysis"; data: Analysis }
  | { kind: "comparison"; data: Comparison }
  | { kind: "invalid"; error: string };

export function parsePayload(raw: unknown): Payload {
  if (!raw || typeof raw !== "object") return { kind: "invalid", error: "No structured result" };
  const { schema_version: version, kind, ...rest } = raw as Record<string, unknown>;
  if (version !== SCHEMA_VERSION) {
    return { kind: "invalid", error: `Unsupported result schema version: ${String(version)}` };
  }
  const schema = kind === "ComparisonResult" ? comparisonSchema : kind === "AnalysisResult" ? analysisSchema : null;
  if (!schema) return { kind: "invalid", error: `Unsupported result kind: ${String(kind)}` };
  const parsed = schema.safeParse(rest);
  if (!parsed.success) return { kind: "invalid", error: "Result failed validation" };
  return kind === "ComparisonResult"
    ? { kind: "comparison", data: parsed.data as Comparison }
    : { kind: "analysis", data: parsed.data as Analysis };
}

export const STATUS_TEXT: Record<Status, string> = {
  ok: "",
  invalid_input: "The request was not valid.",
  ambiguous_identity: "Several proteins match; choose one accession.",
  not_found: "Protein not found.",
  unsupported_sequence: "This sequence is not supported.",
  provider_unavailable: "A data provider is unavailable.",
  incomplete_data: "Data are incomplete.",
  insufficient_context: "Not enough reference evidence to score.",
  model_unavailable: "The prediction model is unavailable.",
  not_ready: "The reference data are not ready.",
  capacity_exhausted: "Prediction capacity is currently unavailable.",
  timeout: "The analysis timed out.",
  unauthorized: "Not authorized.",
};
