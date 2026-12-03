// Same-origin by default (single-container deploy). Set VITE_API_URL when the
// frontend is hosted separately (e.g. Vercel → Hugging Face Space).
const BASE = (import.meta.env.VITE_API_URL ?? "").replace(/\/$/, "");

export type Keyphrase = {
  id: number;
  phrase: string;
  score: number;
  strength: number;
  count: number;
  ngram: number;
  cluster: number;
  x: number;
  y: number;
};
export type Cluster = { id: number; label: string; blurb: string; phrases: string[] };
export type Dust = { phrase: string; score: number; x: number; y: number };
export type Edge = { a: number; b: number; w: number };
export type LLMInfo = { enabled: boolean; provider: string; model: string };

export type Analysis = {
  doc_id: string;
  text: string;
  keyphrases: Keyphrase[];
  clusters: Cluster[];
  dust: Dust[];
  edges: Edge[];
  stats: {
    words: number;
    sentences: number;
    chunks: number;
    candidates: number;
    reading_minutes: number;
    candidate_method: "pos" | "stopword-runs";
    truncated: boolean;
    timings_ms: Record<string, number>;
  };
  llm: LLMInfo;
};

export type Source = { chunk_id: number; text: string; start: number; dense: number; bm25: number; rrf: number };

export type StreamEvent =
  | { type: "meta"; mode: "llm" | "extractive"; model?: string }
  | { type: "token"; text: string }
  | { type: "sources"; sources: Source[]; retrieval_ms: number }
  | { type: "error"; message: string }
  | { type: "done"; ms: number };

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* keep status text */
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetch(`${BASE}/api/health`).then((r) => json<{ ok: boolean; llm: LLMInfo }>(r)),

  analyze: (body: { text: string; top_n: number; diversity: number; max_ngram: number }) =>
    fetch(`${BASE}/api/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => json<Analysis>(r)),

  extractFile: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return fetch(`${BASE}/api/extract-file`, { method: "POST", body: fd }).then((r) =>
      json<{ filename: string; pages: number | null; text: string }>(r),
    );
  },

  themes: (doc_id: string) =>
    fetch(`${BASE}/api/themes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doc_id }),
    }).then((r) => json<{ clusters: Cluster[]; source: "llm" | "heuristic" }>(r)),
};

/** POST + Server-Sent Events, parsed incrementally from the fetch body stream. */
export async function streamSSE(
  path: string,
  body: unknown,
  onEvent: (e: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) await json(res);
  const reader = res.body!.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) >= 0) {
      const frame = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      for (const line of frame.split("\n")) {
        if (line.startsWith("data: ")) onEvent(JSON.parse(line.slice(6)) as StreamEvent);
      }
    }
  }
}
