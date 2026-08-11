"use client";

import { useEffect, useRef, useState } from "react";
import { ArrowUp, Loader2 } from "lucide-react";
import Markdown from "react-markdown";

import { SourcesPanel } from "@/components/sources-panel";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import {
  RERANK_LABELS,
  streamQuery,
  type Meta,
  type RerankMethod,
  type Source,
} from "@/lib/rag";

type Message = {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  meta?: Meta;
  error?: string;
};

const EXAMPLES = [
  "What converts T4 into T3, and where does it happen?",
  "How does CO2 affect oxygen release from hemoglobin?",
  "Which enzyme converts pregnenolone into progesterone?",
  "What links cortisol to the conversion of T4 to T3?",
];

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [method, setMethod] = useState<RerankMethod>("cross_encoder");
  const [busy, setBusy] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function send(text: string) {
    const query = text.trim();
    if (!query || busy) return;
    setInput("");
    setBusy(true);
    setMessages((m) => [
      ...m,
      { role: "user", content: query },
      { role: "assistant", content: "" },
    ]);

    // every update targets the last message, which is the assistant turn
    const patch = (fn: (m: Message) => Message) =>
      setMessages((msgs) => msgs.map((m, i) => (i === msgs.length - 1 ? fn(m) : m)));

    try {
      await streamQuery(query, method, {
        onSources: (sources) => patch((m) => ({ ...m, sources })),
        onToken: (t) => patch((m) => ({ ...m, content: m.content + t })),
        onDone: (meta) => patch((m) => ({ ...m, meta })),
        onError: (error) => patch((m) => ({ ...m, error })),
      });
    } catch (e) {
      patch((m) => ({ ...m, error: e instanceof Error ? e.message : String(e) }));
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="mx-auto flex h-dvh max-w-3xl flex-col px-4">
      <header className="flex items-center gap-3 border-b py-4">
        <div className="flex-1">
          <h1 className="text-lg font-semibold tracking-tight">
            Bioenergetics RAG
          </h1>
          <p className="text-muted-foreground text-xs">
            Q&amp;A over 21 Wikipedia pages on steroidogenesis, thyroid, stress,
            CO<sub>2</sub> and gut/fats.
          </p>
        </div>
        <Select
          value={method}
          onValueChange={(v) => setMethod(v as RerankMethod)}
          disabled={busy}
        >
          <SelectTrigger className="w-[210px]" aria-label="Reranking method">
            <SelectValue>
              {(v) => RERANK_LABELS[v as RerankMethod]}
            </SelectValue>
          </SelectTrigger>
          <SelectContent>
            {Object.entries(RERANK_LABELS).map(([value, label]) => (
              <SelectItem key={value} value={value}>
                {label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </header>

      <div className="flex-1 space-y-6 overflow-x-hidden overflow-y-auto py-6 pr-1">
        {messages.length === 0 && (
          <div className="space-y-3 pt-10">
            <p className="text-muted-foreground text-sm">Try one of these:</p>
            {EXAMPLES.map((q) => (
              <button
                key={q}
                onClick={() => send(q)}
                className="hover:bg-muted block w-full rounded-md border p-3 text-left text-sm transition-colors"
              >
                {q}
              </button>
            ))}
          </div>
        )}

        {messages.map((m, i) =>
          m.role === "user" ? (
            <div key={i} className="flex justify-end">
              <p className="bg-primary text-primary-foreground max-w-[85%] rounded-2xl px-4 py-2 text-sm wrap-anywhere">
                {m.content}
              </p>
            </div>
          ) : (
            <div key={i} className="min-w-0">
              {m.error ? (
                <p className="text-destructive text-sm">Error: {m.error}</p>
              ) : m.content ? (
                <div className="space-y-3 text-sm leading-relaxed [&_li]:ml-4 [&_li]:list-disc [&_ol]:space-y-1 [&_strong]:font-semibold [&_ul]:space-y-1">
                  <Markdown>{m.content}</Markdown>
                </div>
              ) : (
                <Loader2 className="text-muted-foreground size-4 animate-spin" />
              )}
              <SourcesPanel sources={m.sources ?? []} meta={m.meta} />
            </div>
          ),
        )}
        <div ref={endRef} />
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          send(input);
        }}
        className="flex items-end gap-2 border-t py-4"
      >
        <Textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              send(input);
            }
          }}
          placeholder="Ask about thyroid, steroids, CO2, cortisol…"
          rows={1}
          className="max-h-40 min-h-10 resize-none"
          aria-label="Question"
        />
        <Button type="submit" size="icon" disabled={busy || !input.trim()}>
          {busy ? (
            <Loader2 className="size-4 animate-spin" />
          ) : (
            <ArrowUp className="size-4" />
          )}
          <span className="sr-only">Send</span>
        </Button>
      </form>
    </main>
  );
}
