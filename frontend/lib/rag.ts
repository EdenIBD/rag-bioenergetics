export type Source = {
  n: number;
  id: string;
  source: string;
  cluster: string;
  text: string;
  rerank_score: number;
  dense_score: number;
};

export type Meta = {
  rerank_method: string;
  latency: Record<string, number>;
  cost_usd: number;
};

export type RerankMethod = "cross_encoder" | "gemini" | "none";

export const API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export const RERANK_LABELS: Record<RerankMethod, string> = {
  cross_encoder: "Cross-encoder (local)",
  gemini: "Gemini-as-reranker",
  none: "Dense only (no rerank)",
};

type Handlers = {
  onSources: (s: Source[]) => void;
  onToken: (t: string) => void;
  onDone: (m: Meta) => void;
  onError: (message: string) => void;
};

/** POST /query and dispatch the SSE events. EventSource can't POST, so we parse
 *  the stream by hand — the format is small enough that a library is overkill. */
export async function streamQuery(
  query: string,
  rerankMethod: RerankMethod,
  handlers: Handlers,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_URL}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, rerank_method: rerankMethod }),
    signal,
  });
  if (!res.ok || !res.body) {
    handlers.onError(`API returned ${res.status}`);
    return;
  }

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    // SSE frames are separated by a blank line; keep the trailing partial one
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      const event = frame.match(/^event: (.*)$/m)?.[1];
      const raw = frame.match(/^data: (.*)$/m)?.[1];
      if (!event || !raw) continue;
      const data = JSON.parse(raw);
      if (event === "token") handlers.onToken(data.t);
      else if (event === "sources") handlers.onSources(data);
      else if (event === "done") handlers.onDone(data);
      else if (event === "error") handlers.onError(data.message);
    }
  }
}
