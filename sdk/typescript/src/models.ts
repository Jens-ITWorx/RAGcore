/**
 * Typed request/response models mirroring RAGCore's real
 * `/v1/{search,context,answers}` Pydantic schemas
 * (`ragcore.api.v1.search.schemas`, `.context.schemas`, `.answers.schemas`).
 *
 * Kept in lockstep with the server by hand (this SDK is handwritten, not
 * generated) -- field names and shapes here must match those modules
 * exactly. UUIDs and timestamps are plain `string` (the JSON wire shape),
 * not wrapped types, to keep this dependency-free and browser-safe.
 */

export type TrustLevel =
  | "trusted_internal"
  | "trusted_external"
  | "unverified"
  | "user_uploaded"
  | "internet";

export type AnswerabilityStatus =
  | "answerable"
  | "partially_answerable"
  | "not_answerable"
  | "conflicting_evidence";

export interface SearchFilter {
  content_types?: string[];
  languages?: string[];
  source_ids?: string[];
  document_ids?: string[];
  trust_levels?: TrustLevel[];
}

export interface Citation {
  id: string;
  document_id: string;
  document_version_id: string;
  title: string;
  section: string | null;
  page_start: number | null;
  page_end: number | null;
  line_start: number | null;
  line_end: number | null;
  excerpt: string;
  excerpt_sha256: string;
  source_uri: string;
  /** Provenance presentation (RAGCore >= 1.2.0); absent on older servers. */
  source_id?: string | null;
  source_name?: string | null;
  source_kind?: "upload" | "folder" | "git" | "website" | null;
  locator?: string | null;
  revision?: string | null;
  display?: string;
}

export interface SearchScores {
  dense: number | null;
  sparse: number | null;
  fused: number | null;
  rerank: number | null;
}

export interface SearchResult {
  chunk_id: string;
  parent_chunk_id: string | null;
  text: string;
  rank: number;
  scores: SearchScores;
  citation: Citation;
}

export interface SearchResponse {
  retrieval_run_id: string;
  effective_space_ids: string[];
  results: SearchResult[];
  degraded: boolean;
  degradation_codes: string[];
  timings_ms: Record<string, number>;
}

export interface ContextBlock {
  text: string;
  citation_ids: string[];
  token_count: number;
}

export interface ContextResponse {
  retrieval_run_id: string;
  answerability: AnswerabilityStatus;
  answerability_reasons: string[];
  blocks: ContextBlock[];
  citations: Citation[];
  token_count: number;
  degraded: boolean;
  degradation_reasons: string[];
}

export interface AnswerClaim {
  text: string;
  citation_ids: string[];
}

export interface AnswerResponse {
  answer_id: string;
  retrieval_run_id: string;
  answerability: AnswerabilityStatus;
  answer: string;
  citations: Citation[];
  claims: AnswerClaim[];
  degraded: boolean;
  degradation_reasons: string[];
}

export type AnswerStreamEventType = "retrieval_metadata" | "done" | "error";

/**
 * One parsed SSE frame from a streaming `/v1/answers` call. `data` is the
 * raw decoded JSON payload -- its shape depends on `type` (see
 * `ragcore.api.v1.answers.service._metadata_event/_done_event/_error_event`
 * for the three real shapes). Use `asDoneAnswer()` for a typed view of a
 * `done` event rather than re-parsing `data` by hand.
 */
export interface AnswerStreamEvent {
  type: AnswerStreamEventType;
  data: Record<string, unknown>;
}

export function asDoneAnswer(event: AnswerStreamEvent): AnswerResponse | null {
  if (event.type !== "done") {
    return null;
  }
  return event.data as unknown as AnswerResponse;
}
