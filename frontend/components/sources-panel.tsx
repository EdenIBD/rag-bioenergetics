"use client";

import { useState } from "react";
import { ChevronDown } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import type { Meta, Source } from "@/lib/rag";
import { RERANK_LABELS, type RerankMethod } from "@/lib/rag";

export function SourcesPanel({
  sources,
  meta,
}: {
  sources: Source[];
  meta?: Meta;
}) {
  const [open, setOpen] = useState(false);
  if (!sources.length) return null;

  const method = (meta?.rerank_method ?? "none") as RerankMethod;
  const totalLatency = meta
    ? Object.values(meta.latency).reduce((a, b) => a + b, 0)
    : null;

  return (
    <Collapsible open={open} onOpenChange={setOpen} className="mt-3">
      <div className="flex flex-wrap items-center gap-2">
        <CollapsibleTrigger
          render={<Button variant="outline" size="sm" className="h-7 gap-1 text-xs" />}
        >
          <ChevronDown
            className={`size-3 transition-transform ${open ? "rotate-180" : ""}`}
            aria-hidden
          />
          {sources.length} sources
        </CollapsibleTrigger>
        <Badge variant="secondary" className="text-xs font-normal">
          {RERANK_LABELS[method] ?? method}
        </Badge>
        {totalLatency !== null && (
          <span className="text-muted-foreground text-xs tabular-nums">
            {totalLatency.toFixed(2)}s · ${meta!.cost_usd.toFixed(5)}
          </span>
        )}
      </div>

      <CollapsibleContent className="mt-2 space-y-2">
        {meta && (
          <p className="text-muted-foreground text-xs tabular-nums">
            {Object.entries(meta.latency)
              .map(([k, v]) => `${k.replace(/_s$/, "")} ${v.toFixed(2)}s`)
              .join(" · ")}
          </p>
        )}
        {sources.map((s) => (
          <div key={s.id} className="bg-muted/40 rounded-md border p-3 text-xs">
            <div className="mb-1 flex flex-wrap items-center gap-2">
              <span className="font-mono font-semibold">[{s.n}]</span>
              <a
                className="font-medium underline underline-offset-2"
                href={`https://en.wikipedia.org/wiki/${encodeURIComponent(s.source)}`}
                target="_blank"
                rel="noopener noreferrer"
              >
                {s.source.replace(/_/g, " ")}
              </a>
              <Badge variant="outline" className="text-[10px] font-normal">
                {s.cluster}
              </Badge>
              <span className="text-muted-foreground ml-auto tabular-nums">
                dense {s.dense_score.toFixed(3)} · rerank{" "}
                {s.rerank_score.toFixed(3)}
              </span>
            </div>
            <p className="text-muted-foreground leading-relaxed">{s.text}</p>
          </div>
        ))}
      </CollapsibleContent>
    </Collapsible>
  );
}
