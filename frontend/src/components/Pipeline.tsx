import { useEffect, useState } from "react";
import { motion } from "motion/react";
import { Check } from "lucide-react";

export const STAGES = [
  { key: "chunk_embed", label: "Chunk + embed", hint: "sentence-aware chunks → BGE vectors (ONNX)" },
  { key: "candidates", label: "Mine candidates", hint: "POS patterns (ADJ|NOUN)* NOUN, lemmatised" },
  { key: "embed_candidates", label: "Embed phrases", hint: "same 384-d space as the document" },
  { key: "mmr", label: "Rank with MMR", hint: "relevance vs. redundancy trade-off" },
  { key: "cluster_project", label: "Cluster + map", hint: "Ward clustering · PCA projection" },
] as const;

const LEAN_HINT = "stop-word-bounded runs, plurals folded (lean mode)";

/** While loading: stages light up on a timer. After: real per-stage timings from the API. */
export function Pipeline({
  timings,
  method,
  compact = false,
}: {
  timings?: Record<string, number>;
  method?: "pos" | "stopword-runs";
  compact?: boolean;
}) {
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (timings) return;
    const id = setInterval(() => setTick((t) => t + 1), 520);
    return () => clearInterval(id);
  }, [timings]);

  const active = timings ? STAGES.length : Math.min(tick, STAGES.length - 1);
  const total = timings?.total;

  return (
    <div className={compact ? "" : "card p-5"}>
      {!compact && (
        <div className="mb-4 flex items-center justify-between">
          <span className="label-caps">NLP pipeline</span>
          {total !== undefined && <span className="font-mono text-xs text-cyan-200">{Math.round(total)} ms total</span>}
        </div>
      )}
      <ol className="relative grid grid-cols-5 gap-2">
        {STAGES.map((s, i) => {
          const done = i < active || !!timings;
          const running = !timings && i === active;
          return (
            <li key={s.key} className="relative">
              <div className="mb-2 flex items-center gap-2">
                <motion.span
                  className="relative grid h-6 w-6 shrink-0 place-items-center rounded-full ring-1"
                  animate={{
                    backgroundColor: done ? "rgba(167,139,250,0.25)" : running ? "rgba(34,211,238,0.18)" : "rgba(255,255,255,0.03)",
                    borderColor: "transparent",
                  }}
                  style={{ boxShadow: running ? "0 0 22px rgba(34,211,238,.6)" : done ? "0 0 14px rgba(167,139,250,.45)" : "none" }}
                >
                  {done ? (
                    <Check className="h-3.5 w-3.5 text-violet-100" />
                  ) : (
                    <span className={`h-1.5 w-1.5 rounded-full ${running ? "bg-cyan-300 animate-ping" : "bg-white/20"}`} />
                  )}
                </motion.span>
                {i < STAGES.length - 1 && (
                  <span className="relative h-px flex-1 overflow-hidden bg-white/10">
                    <motion.span
                      className="absolute inset-y-0 left-0 bg-gradient-to-r from-violet-400 to-cyan-300"
                      initial={{ width: 0 }}
                      animate={{ width: done ? "100%" : running ? "45%" : 0 }}
                      transition={{ duration: 0.5 }}
                    />
                  </span>
                )}
              </div>
              <div className={`text-xs font-medium ${done || running ? "text-white" : "text-haze/60"}`}>{s.label}</div>
              {!compact && (
                <div className="mt-0.5 hidden text-[11px] leading-snug text-haze/70 md:block">
                  {s.key === "candidates" && method === "stopword-runs" ? LEAN_HINT : s.hint}
                </div>
              )}
              {timings && (
                <div className="mt-1 font-mono text-[11px] text-cyan-200/90">{(timings[s.key] ?? 0).toFixed(0)} ms</div>
              )}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
