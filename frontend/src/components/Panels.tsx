import { useState, type ReactNode } from "react";
import { motion } from "motion/react";
import { Check, Copy, Download, Layers, Sparkles } from "lucide-react";
import type { Analysis, Cluster, Keyphrase } from "../lib/api";
import { clusterColor, Markdown } from "../lib/markdown";

export function CardHeader({ icon, title, right }: { icon: ReactNode; title: string; right?: ReactNode }) {
  return (
    <div className="mb-4 flex items-center gap-2.5">
      <span className="grid h-7 w-7 place-items-center rounded-lg bg-white/5 text-violet-200 ring-1 ring-white/10">{icon}</span>
      <h2 className="text-sm font-medium tracking-tight text-white">{title}</h2>
      <div className="ml-auto flex items-center gap-2">{right}</div>
    </div>
  );
}

export function IconButton({ onClick, label, children }: { onClick: () => void; label: string; children: ReactNode }) {
  return (
    <button
      onClick={onClick}
      title={label}
      aria-label={label}
      className="grid h-7 w-7 place-items-center rounded-lg text-haze ring-1 ring-white/10 transition hover:bg-white/5 hover:text-white"
    >
      {children}
    </button>
  );
}

/* ------------------------------------------------------------------ Keyphrases */
export function KeyphraseList({
  data,
  active,
  onHover,
  onPick,
}: {
  data: Analysis;
  active: string | null;
  onHover: (p: string | null) => void;
  onPick: (p: string) => void;
}) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(data.keyphrases.map((k) => k.phrase).join(", "));
    setCopied(true);
    setTimeout(() => setCopied(false), 1400);
  };
  const download = () => {
    const blob = new Blob(
      [JSON.stringify({ keyphrases: data.keyphrases, themes: data.clusters, stats: data.stats }, null, 2)],
      { type: "application/json" },
    );
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "lumen-keyphrases.json";
    a.click();
    URL.revokeObjectURL(a.href);
  };

  return (
    <div className="card flex h-full flex-col p-5">
      <CardHeader
        icon={<Sparkles className="h-3.5 w-3.5" />}
        title="Keyphrases"
        right={
          <>
            <IconButton onClick={copy} label="Copy keyphrases">
              {copied ? <Check className="h-3.5 w-3.5 text-emerald-300" /> : <Copy className="h-3.5 w-3.5" />}
            </IconButton>
            <IconButton onClick={download} label="Download JSON">
              <Download className="h-3.5 w-3.5" />
            </IconButton>
          </>
        }
      />
      <ol className="-mx-2 flex-1 space-y-0.5 overflow-y-auto pr-1" style={{ maxHeight: 520 }}>
        {data.keyphrases.map((k, i) => (
          <KeyphraseRow key={k.id} k={k} i={i} active={active} onHover={onHover} onPick={onPick} />
        ))}
      </ol>
      <p className="mt-4 border-t border-white/5 pt-3 text-[11px] leading-relaxed text-haze/70">
        Score = cosine(phrase, document centroid) in BGE space, blended with a frequency prior and re-ranked
        with Maximal Marginal Relevance.
      </p>
    </div>
  );
}

function KeyphraseRow({
  k,
  i,
  active,
  onHover,
  onPick,
}: {
  k: Keyphrase;
  i: number;
  active: string | null;
  onHover: (p: string | null) => void;
  onPick: (p: string) => void;
}) {
  const color = clusterColor(k.cluster);
  const isActive = active?.toLowerCase() === k.phrase.toLowerCase();
  return (
    <motion.li
      initial={{ opacity: 0, x: -10 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: 0.25 + i * 0.035 }}
      onMouseEnter={() => onHover(k.phrase)}
      onMouseLeave={() => onHover(null)}
      onClick={() => onPick(k.phrase)}
      className={`group relative cursor-pointer rounded-xl px-2 py-2 transition ${isActive ? "bg-white/[0.06]" : "hover:bg-white/[0.04]"}`}
    >
      <div className="flex items-center gap-3">
        <span className="w-5 text-right font-mono text-[11px] text-haze/50">{String(i + 1).padStart(2, "0")}</span>
        <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: color, boxShadow: `0 0 10px ${color}` }} />
        <span className="min-w-0 flex-1 truncate text-[13.5px] text-mist group-hover:text-white">{k.phrase}</span>
        {k.count > 1 && (
          <span className="rounded-md bg-white/5 px-1.5 py-0.5 font-mono text-[10px] text-haze">×{k.count}</span>
        )}
        <span className="w-11 text-right font-mono text-[11px] text-haze">{k.score.toFixed(3)}</span>
      </div>
      <div className="ml-[3.25rem] mt-1.5 h-[3px] overflow-hidden rounded-full bg-white/5">
        <motion.div
          className="h-full rounded-full"
          style={{ background: `linear-gradient(90deg, ${color}, ${color}55)`, boxShadow: `0 0 8px ${color}` }}
          initial={{ width: 0 }}
          animate={{ width: `${k.strength * 100}%` }}
          transition={{ duration: 0.9, delay: 0.35 + i * 0.035, ease: [0.2, 0.8, 0.2, 1] }}
        />
      </div>
    </motion.li>
  );
}

/* ------------------------------------------------------------------ Themes */
export function Themes({
  clusters,
  loading,
  source,
  activeCluster,
  onCluster,
}: {
  clusters: Cluster[];
  loading: boolean;
  source: "llm" | "heuristic" | null;
  activeCluster: number | null;
  onCluster: (id: number | null) => void;
}) {
  return (
    <div className="card p-5">
      <CardHeader
        icon={<Layers className="h-3.5 w-3.5" />}
        title="Themes"
        right={
          <span className="label-caps">
            {loading ? "naming…" : source === "llm" ? "clustered · named by LLM" : "clustered · Ward linkage"}
          </span>
        }
      />
      <div className="grid gap-3 sm:grid-cols-2">
        {clusters.map((c, i) => {
          const color = clusterColor(c.id);
          const on = activeCluster === c.id;
          return (
            <motion.button
              key={c.id}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.1 * i }}
              onMouseEnter={() => onCluster(c.id)}
              onMouseLeave={() => onCluster(null)}
              className={`relative overflow-hidden rounded-2xl p-4 text-left ring-1 transition ${on ? "bg-white/[0.06] ring-white/20" : "bg-white/[0.02] ring-white/[0.06] hover:bg-white/[0.04]"}`}
            >
              <span
                className="pointer-events-none absolute -right-10 -top-10 h-32 w-32 rounded-full blur-2xl transition-opacity"
                style={{ background: color, opacity: on ? 0.35 : 0.16 }}
              />
              <div className="relative flex items-center gap-2">
                <span className="h-2 w-2 rounded-full" style={{ background: color, boxShadow: `0 0 10px ${color}` }} />
                {loading ? (
                  <span className="h-4 w-32 animate-pulse rounded bg-white/10" />
                ) : (
                  <span className="font-serif text-xl leading-none text-white">{c.label}</span>
                )}
                <span className="ml-auto font-mono text-[10px] text-haze">{c.phrases.length}</span>
              </div>
              <div className="relative mt-2 min-h-[2.4em] text-[12.5px] leading-snug text-haze">
                {loading ? <span className="block h-3 w-4/5 animate-pulse rounded bg-white/5" /> : c.blurb}
              </div>
              <div className="relative mt-3 flex flex-wrap gap-1.5">
                {c.phrases.slice(0, 6).map((p) => (
                  <span
                    key={p}
                    className="rounded-full px-2 py-0.5 text-[11px] text-mist/90 ring-1"
                    style={{ background: `${color}14`, borderColor: `${color}33`, ["--tw-ring-color" as string]: `${color}30` }}
                  >
                    {p}
                  </span>
                ))}
              </div>
            </motion.button>
          );
        })}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ Brief */
export function Brief({ text, streaming, mode, model, ms, error }: {
  text: string;
  streaming: boolean;
  mode: "llm" | "extractive" | null;
  model?: string;
  ms?: number;
  error?: string | null;
}) {
  return (
    <div className="card relative overflow-hidden p-6">
      <div className="pointer-events-none absolute -left-20 -top-24 h-64 w-64 rounded-full bg-violet-600/20 blur-3xl" />
      <CardHeader
        icon={<Sparkles className="h-3.5 w-3.5" />}
        title="AI Brief"
        right={
          <span className="label-caps">
            {mode === "llm" ? model : mode === "extractive" ? "extractive · local" : "…"}
            {ms !== undefined && !streaming ? ` · ${(ms / 1000).toFixed(1)}s` : ""}
          </span>
        }
      />
      {!text && streaming ? (
        <div className="space-y-2.5">
          {[92, 78, 85, 60].map((w, i) => (
            <div key={i} className="h-3 animate-pulse rounded bg-white/[0.06]" style={{ width: `${w}%`, animationDelay: `${i * 120}ms` }} />
          ))}
        </div>
      ) : (
        <Markdown text={text} className={`relative text-[14.5px] ${streaming ? "streaming" : ""}`} />
      )}
      {error && <p className="mt-3 text-xs text-rose-300">{error}</p>}
    </div>
  );
}
