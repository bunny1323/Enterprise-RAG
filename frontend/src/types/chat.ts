export interface Citation {
  document_id: string;
  document_name?: string;
  manual_title?: string;
  page_number?: number;
  printed_page_number?: string | number | null;
  pdf_page_number?: number;
  section?: string | null;
  bbox?: [number, number, number, number];
  snippet: string;
  weight?: number;
  chunk_id?: string;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  confidence_score?: number;
  confidence_percentage?: number | null;
  confidence?: string;
  hallucination_status?: boolean;
  verification_status?: string;
  reasoning_trace?: string[];
  latency_ms?: number;
  query_id?: string;
  images?: Array<{
    url: string;
    page: number;
    source?: string | null;
    caption?: string | null;
    chunk_id?: string;
  }>;
}

export interface ChatRequest {
  query: string;
  industry?: string | null;
  document_id?: string | null;
  document_group_ids?: string[];
  top_k?: number;
  stream?: boolean;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  confidence?: number;
  confidenceLabel?: string;
  confidencePercentage?: number | null;
  hallucinationStatus?: boolean;
  verificationStatus?: string;
  latencyMs?: number;
  queryId?: string;
  reasoningStatus?: string[];
  isStreaming?: boolean;
  error?: string;
  images?: ChatResponse["images"];
}

export interface Conversation {
  id: string;
  title: string;
  createdAt: string;
  messages: Message[];
}

/** SSE event payload shapes documented by the backend. */
export interface ReasoningEvent {
  step: string;
  status?: string;
  [key: string]: unknown;
}

export interface TokenEvent {
  token: string;
}
