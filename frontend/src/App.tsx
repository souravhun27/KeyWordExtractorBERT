import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Brain, Network, Orbit, Plus, Quote, Zap } from "lucide-react";
import { api, streamSSE, type Analysis, type Cluster, type LLMInfo, type Source } from "./lib/api";
import { Background } from "./components/Background";
import { Composer, type Options } from "./components/Composer";
import { Pipeline } from "./components/Pipeline";
import { Constellation } from "./components/Constellation";
import { Brief, CardHeader, KeyphraseList, Themes } from "./components/Panels";
import { DocumentLens, type LensHandle } from "./components/DocumentLens";
import { Chat } from "./components/Chat";

type Phase = "idle" | "analyzing" | "ready";

export default function App() {
  const [phase, setPhase] = useState<Phase>("idle");
  const [data, setData] = useState<Analysis | null>(null);
  const [docLabel, setDocLabel] = useState<string | undefined>();
  const [error, setError] = useState<string | null>(null);
  const [llm, setLlm] = useState<LLMInfo | null>(null);

  const [active, setActive] = useState<string | null>(null);
  const [activeCluster, setActiveCluster] = useState<number | null>(null);
  const [flash, setFlash] = useState<{ start: number; end: number; nonce: number } | null>(null);

  const [clusters, setClusters] = useState<Cluster[]>([]);
  const [themesLoading, setThemesLoading] = useState(false);
  const [themesSource, setThemesSource] = useState<"llm" | "heuristic" | null>(null);

  const [brief, setBrief] = useState({ text: "", streaming: false, mode: null as "llm" | "extractive" | null, model: "", ms: undefined as number | undefined, error: null as string | null });

  const lens = useRef<LensHandle>(null);
  const briefAbort = useRef<AbortController | null>(null);

  useEffect(() => {
    api.health().then((h) => setLlm(h.llm)).catch(() => setLlm(null));
  }, []);

  async function run(text: string, opts: Options, label?: string) {
    setError(null);
    setPhase("analyzing");
    setDocLabel(label);
    briefAbort.current?.abort();
    window.scrollTo({ top: 0, behavior: "smooth" });
    try {
      const [res] = await Promise.all([api.analyze({ text, ...opts }), new Promise((r) => setTimeout(r, 1400))]);
      setData(res);
      setClusters(res.clusters);
      setActive(null);
      setActiveCluster(null);
      setFlash(null);
      setPhase("ready");
      loadThemes(res.doc_id);
      loadBrief(res.doc_id);
    } catch (e) {
      setError((e as Error).message);
      setPhase(data ? "ready" : "idle");
    }
  }

  async function loadThemes(id: string) {
    setThemesLoading(true);
    try {
      const r = await api.themes(id);
      setClusters(r.clusters);
      setThemesSource(r.source);
    } catch {
      setThemesSource("heuristic");
    } finally {
      setThemesLoading(false);
    }
  }

  async function loadBrief(id: string) {
    const ctrl = (briefAbort.current = new AbortController());
    setBrief({ text: "", streaming: true, mode: null, model: "", ms: undefined, error: null });
    try {
      await streamSSE(
        "/api/summary",
        { doc_id: id },
        (e) => {
          if (e.type === "meta") setBrief((b) => ({ ...b, mode: e.mode, model: e.model ?? "" }));
          else if (e.type === "token") setBrief((b) => ({ ...b, text: b.text + e.text }));
          else if (e.type === "error") setBrief((b) => ({ ...b, error: e.message }));
          else if (e.type === "done") setBrief((b) => ({ ...b, ms: e.ms }));
        },
        ctrl.signal,
      );
    } catch (e) {
      if ((e as Error).name !== "AbortError") setBrief((b) => ({ ...b, error: (e as Error).message }));
    } finally {
      if (!ctrl.signal.aborted) setBrief((b) => ({ ...b, streaming: false }));
    }
  }

  const cite = (s: Source) => {
    setFlash({ start: s.start, end: Math.min(s.start + s.text.length, data?.text.length ?? 0), nonce: Date.now() });
  };
  const pick = (p: string) => {
    setActive(p);
    lens.current?.jumpTo(p);
  };

  return (
    <div className="relative min-h-screen">
      <Background />
      <Nav llm={llm} onHome={phase === "ready" ? () => setPhase("idle") : undefined} />

      <main className="mx-auto max-w-[1360px] px-5 pb-24 md:px-8">
        <AnimatePresence mode="wait">
          {phase !== "ready" ? (
            <motion.section
              key="hero"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0, y: -20, filter: "blur(8px)" }}
              transition={{ duration: 0.5 }}
            >
              <Hero />
              <div className="mx-auto mt-10 max-w-4xl">
                {phase === "analyzing" ? (
                  <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
                    <Pipeline />
                    <Scanning label={docLabel} />
                  </motion.div>
                ) : (
                  <Composer busy={false} onSubmit={run} />
                )}
                {error && <p className="mt-4 text-center text-sm text-rose-300">{error}</p>}
              </div>
              {phase === "idle" && <HowItWorks />}
            </motion.section>
          ) : (
            data && (
              <motion.section key="results" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.6 }}>
                <ResultsHeader data={data} label={docLabel} onNew={() => setPhase("idle")} />

                <div className="grid grid-cols-12 gap-5">
                  <motion.div layout className="card col-span-12 overflow-hidden p-5 lg:col-span-8">
                    <CardHeader
                      icon={<Orbit className="h-3.5 w-3.5" />}
                      title="Semantic constellation"
                      right={<span className="label-caps hidden sm:inline">PCA of 384-d embeddings · hover · click</span>}
                    />
                    <Constellation
                      keyphrases={data.keyphrases}
                      clusters={clusters}
                      dust={data.dust}
                      edges={data.edges}
                      active={active}
                      activeCluster={activeCluster}
                      onHover={setActive}
                      onPick={pick}
                    />
                    <Legend clusters={clusters} activeCluster={activeCluster} onCluster={setActiveCluster} />
                  </motion.div>
                  <div className="col-span-12 lg:col-span-4">
                    <KeyphraseList data={data} active={active} onHover={setActive} onPick={pick} />
                  </div>

                  <div className="col-span-12 lg:col-span-5">
                    <Brief {...brief} />
                  </div>
                  <div className="col-span-12 lg:col-span-7">
                    <Themes
                      clusters={clusters}
                      loading={themesLoading}
                      source={themesSource}
                      activeCluster={activeCluster}
                      onCluster={setActiveCluster}
                    />
                  </div>

                  <div className="col-span-12 lg:col-span-7">
                    <DocumentLens
                      ref={lens}
                      text={data.text}
                      keyphrases={data.keyphrases}
                      active={active}
                      activeCluster={activeCluster}
                      flash={flash}
                      onHover={setActive}
                      title={docLabel}
                    />
                  </div>
                  <div className="col-span-12 lg:col-span-5">
                    <Chat key={data.doc_id} data={data} onCite={cite} />
                  </div>

                  <div className="col-span-12">
                    <Pipeline timings={data.stats.timings_ms} method={data.stats.candidate_method} />
                  </div>
                </div>
              </motion.section>
            )
          )}
        </AnimatePresence>
      </main>

      <footer className="border-t border-white/5 py-8 text-center text-xs text-haze/60">
        Lumen · BGE embeddings on ONNX · spaCy · MMR · hybrid RAG · FastAPI · React — runs entirely on free tiers.
      </footer>
    </div>
  );
}

/* ------------------------------------------------------------------ pieces */

function Nav({ llm, onHome }: { llm: LLMInfo | null; onHome?: () => void }) {
  return (
    <header className="sticky top-0 z-30 border-b border-white/[0.04] bg-ink-950/55 backdrop-blur-xl [mask-image:linear-gradient(#000_80%,transparent)]">
      <div className="mx-auto flex max-w-[1360px] items-center gap-4 px-5 py-3.5 md:px-8">
      <button onClick={onHome} className="flex items-center gap-2.5" aria-label="Lumen home">
        <span className="relative grid h-8 w-8 place-items-center">
          <span className="absolute inset-0 rounded-full bg-[radial-gradient(circle,#fff_0%,#a78bfa_35%,transparent_70%)] blur-[2px]" />
          <span className="absolute inset-0 animate-[spin_9s_linear_infinite] rounded-full border border-dashed border-cyan-200/30" />
        </span>
        <span className="font-serif text-2xl tracking-tight text-white">Lumen</span>
      </button>
      <div className="glass ml-auto flex items-center gap-2 rounded-full px-3 py-1.5 text-xs text-haze">
        <span className={`h-1.5 w-1.5 rounded-full ${llm?.enabled ? "bg-emerald-400 shadow-[0_0_8px_#34d399]" : "bg-amber-300 shadow-[0_0_8px_#fcd34d]"}`} />
        {llm === null ? "connecting…" : llm.enabled ? <>GenAI · <span className="text-mist">{llm.model}</span></> : "Local mode · no LLM key"}
      </div>
      </div>
    </header>
  );
}

function Hero() {
  return (
    <div className="pt-14 text-center md:pt-20">
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        className="glass mx-auto mb-7 inline-flex items-center gap-2 rounded-full px-3.5 py-1.5 text-xs text-haze"
      >
        <span className="rounded-full bg-violet-400/20 px-2 py-0.5 font-mono text-[10px] text-violet-100">NLP × GenAI</span>
        Semantic document intelligence
      </motion.div>
      <motion.h1
        initial={{ opacity: 0, y: 20, filter: "blur(10px)" }}
        animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
        transition={{ duration: 0.9, ease: [0.2, 0.8, 0.2, 1] }}
        className="font-serif text-[clamp(3.2rem,9vw,7.5rem)] leading-[0.92] tracking-[-0.02em] text-white"
      >
        Read between
        <br />
        the <em className="text-aurora pr-2">lines.</em>
      </motion.h1>
      <motion.p
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 0.35 }}
        className="mx-auto mt-6 max-w-xl text-[15.5px] leading-relaxed text-haze"
      >
        Drop in any document. Lumen finds what it's <span className="text-mist">really</span> about with transformer
        embeddings, maps its themes as a constellation, writes a brief, and answers your questions with citations.
      </motion.p>
    </div>
  );
}

function Scanning({ label }: { label?: string }) {
  return (
    <div className="card relative h-40 overflow-hidden p-6">
      <div className="space-y-3 opacity-60">
        {[96, 88, 92, 70, 84].map((w, i) => (
          <div key={i} className="h-2.5 rounded bg-white/[0.06]" style={{ width: `${w}%` }} />
        ))}
      </div>
      <motion.div
        className="absolute inset-x-0 h-16 bg-gradient-to-b from-transparent via-cyan-300/20 to-transparent"
        initial={{ top: "-30%" }}
        animate={{ top: "110%" }}
        transition={{ duration: 1.6, repeat: Infinity, ease: "easeInOut" }}
      />
      <div className="absolute bottom-4 left-6 font-mono text-xs text-cyan-200/80">
        embedding {label ? `“${label}”` : "document"}…
      </div>
    </div>
  );
}

function ResultsHeader({ data, label, onNew }: { data: Analysis; label?: string; onNew: () => void }) {
  const s = data.stats;
  const chips = [
    [s.words.toLocaleString(), "words"],
    [`${s.reading_minutes} min`, "read"],
    [s.chunks, "chunks"],
    [`${s.candidates} → ${data.keyphrases.length}`, "candidates → kept"],
    [`${Math.round(s.timings_ms.total)} ms`, "analysis"],
  ];
  return (
    <div className="mb-6 flex flex-wrap items-end gap-4 pt-4">
      <div>
        <div className="label-caps mb-1.5">Analysis</div>
        <h1 className="font-serif text-4xl leading-none text-white md:text-5xl">
          {label?.replace(/^Sample · /, "") ?? data.keyphrases[0]?.phrase ?? "Your document"}
        </h1>
      </div>
      <div className="flex flex-wrap gap-2 md:ml-6">
        {chips.map(([v, k]) => (
          <div key={k as string} className="glass rounded-xl px-3 py-1.5">
            <div className="font-mono text-sm text-white">{v}</div>
            <div className="text-[10px] uppercase tracking-wider text-haze/70">{k}</div>
          </div>
        ))}
      </div>
      {s.truncated && (
        <div className="glass rounded-xl px-3 py-1.5 text-xs text-amber-200">
          Long document: analysed the first {s.words.toLocaleString()} words
        </div>
      )}
      <button
        onClick={onNew}
        className="ml-auto flex items-center gap-2 rounded-xl bg-white/[0.04] px-4 py-2.5 text-sm text-mist ring-1 ring-white/10 transition hover:bg-white/[0.08] hover:text-white"
      >
        <Plus className="h-4 w-4" /> New document
      </button>
    </div>
  );
}

function Legend({ clusters, activeCluster, onCluster }: { clusters: Cluster[]; activeCluster: number | null; onCluster: (c: number | null) => void }) {
  const colors = ["#a78bfa", "#22d3ee", "#f472b6", "#fbbf24", "#34d399", "#fb923c"];
  return (
    <div className="mt-2 flex flex-wrap items-center gap-2 border-t border-white/5 pt-4">
      {clusters.map((c) => (
        <button
          key={c.id}
          onMouseEnter={() => onCluster(c.id)}
          onMouseLeave={() => onCluster(null)}
          className={`flex items-center gap-2 rounded-full px-3 py-1 text-xs ring-1 transition ${activeCluster === c.id ? "bg-white/10 text-white ring-white/20" : "text-haze ring-white/10 hover:text-white"}`}
        >
          <span className="h-2 w-2 rounded-full" style={{ background: colors[c.id % 6], boxShadow: `0 0 8px ${colors[c.id % 6]}` }} />
          {c.label}
        </button>
      ))}
      <span className="ml-auto flex items-center gap-1.5 text-[11px] text-haze/60">
        <span className="h-1 w-1 rounded-full bg-slate-300/60" /> runner-up candidates
      </span>
    </div>
  );
}

function HowItWorks() {
  const steps = [
    { icon: <Zap className="h-4 w-4" />, title: "Embed", body: "Sentence-aware chunks are encoded by BGE-small (ONNX, CPU). Their centroid becomes the document's meaning vector." },
    { icon: <Brain className="h-4 w-4" />, title: "Extract", body: "spaCy POS patterns mine noun phrases; each is scored by cosine similarity to the centroid, then MMR removes redundancy." },
    { icon: <Network className="h-4 w-4" />, title: "Organise", body: "Ward clustering groups keyphrases into themes; PCA projects them to 2-D; an LLM names each theme." },
    { icon: <Quote className="h-4 w-4" />, title: "Ground", body: "Questions run hybrid retrieval (dense + BM25 fused with RRF) and the LLM answers only from cited passages." },
  ];
  return (
    <section className="mx-auto mt-24 max-w-6xl">
      <div className="mb-8 text-center">
        <div className="label-caps mb-2">How it works</div>
        <h2 className="font-serif text-4xl text-white md:text-5xl">
          Classic NLP precision, <em className="text-aurora">generative</em> fluency.
        </h2>
      </div>
      <div className="grid gap-4 md:grid-cols-4">
        {steps.map((s, i) => (
          <motion.div
            key={s.title}
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ delay: i * 0.1 }}
            className="card p-5"
          >
            <div className="mb-4 flex items-center justify-between">
              <span className="grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-violet-500/30 to-cyan-400/10 text-violet-100 ring-1 ring-white/10">
                {s.icon}
              </span>
              <span className="font-mono text-xs text-haze/50">0{i + 1}</span>
            </div>
            <h3 className="mb-1.5 font-serif text-2xl text-white">{s.title}</h3>
            <p className="text-[13px] leading-relaxed text-haze">{s.body}</p>
          </motion.div>
        ))}
      </div>
      <div className="mt-8 flex flex-wrap justify-center gap-2">
        {["BGE-small-en-v1.5", "ONNX Runtime", "spaCy", "MMR", "Ward clustering", "PCA", "BM25", "RRF", "Gemini · Llama 3.3 · Claude", "FastAPI · SSE", "React · Motion"].map((t) => (
          <span key={t} className="rounded-full bg-white/[0.03] px-3 py-1 font-mono text-[11px] text-haze ring-1 ring-white/10">
            {t}
          </span>
        ))}
      </div>
    </section>
  );
}
