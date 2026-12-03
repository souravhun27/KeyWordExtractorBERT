import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { ArrowUp, LoaderCircle, MessageCircle, Search } from "lucide-react";
import { streamSSE, type Analysis, type Source } from "../lib/api";
import { Markdown } from "../lib/markdown";
import { CardHeader } from "./Panels";

type Msg = {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  retrievalMs?: number;
  streaming?: boolean;
  error?: string;
};

export function Chat({ data, onCite }: { data: Analysis; onCite: (s: Source) => void }) {
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const scroller = useRef<HTMLDivElement>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => () => abort.current?.abort(), []);
  useEffect(() => {
    scroller.current?.scrollTo({ top: scroller.current.scrollHeight, behavior: "smooth" });
  }, [msgs]);

  const kp = data.keyphrases.map((k) => k.phrase);
  const suggestions = [
    "What is the central argument?",
    kp[0] && `What does it say about ${kp[0]}?`,
    kp[1] && kp[2] && `How do ${kp[1]} and ${kp[2]} relate?`,
  ].filter(Boolean) as string[];

  async function ask(q: string) {
    const question = q.trim();
    if (!question || busy) return;
    setInput("");
    setBusy(true);
    const history = msgs.filter((m) => !m.error).map((m) => ({ role: m.role, content: m.content }));
    setMsgs((m) => [...m, { role: "user", content: question }, { role: "assistant", content: "", streaming: true }]);
    const patch = (fn: (m: Msg) => Msg) => setMsgs((all) => [...all.slice(0, -1), fn(all[all.length - 1])]);

    abort.current = new AbortController();
    try {
      await streamSSE(
        "/api/chat",
        { doc_id: data.doc_id, question, history },
        (e) => {
          if (e.type === "sources") patch((m) => ({ ...m, sources: e.sources, retrievalMs: e.retrieval_ms }));
          else if (e.type === "token") patch((m) => ({ ...m, content: m.content + e.text }));
          else if (e.type === "error") patch((m) => ({ ...m, error: e.message }));
        },
        abort.current.signal,
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") patch((m) => ({ ...m, error: (err as Error).message }));
    } finally {
      patch((m) => ({ ...m, streaming: false }));
      setBusy(false);
    }
  }

  return (
    <div className="card flex h-full min-h-[560px] flex-col p-5">
      <CardHeader
        icon={<MessageCircle className="h-3.5 w-3.5" />}
        title="Ask the document"
        right={<span className="label-caps">hybrid RAG · dense + BM25 · RRF</span>}
      />

      <div ref={scroller} className="-mx-1 flex-1 space-y-5 overflow-y-auto px-1 pb-2" style={{ maxHeight: 520 }}>
        {msgs.length === 0 && (
          <div className="flex h-full flex-col items-center justify-center gap-5 py-10 text-center">
            <div className="relative grid h-14 w-14 place-items-center rounded-2xl bg-gradient-to-br from-violet-500/30 to-cyan-400/20 ring-1 ring-white/10">
              <Search className="h-6 w-6 text-violet-100" />
              <span className="absolute inset-0 animate-ping rounded-2xl ring-1 ring-violet-300/20" />
            </div>
            <p className="max-w-xs text-sm text-haze">
              Questions are answered only from retrieved passages, with clickable citations back to the source.
            </p>
            <div className="flex flex-col gap-2">
              {suggestions.map((s) => (
                <button
                  key={s}
                  onClick={() => ask(s)}
                  className="rounded-xl bg-white/[0.03] px-3.5 py-2 text-left text-[13px] text-mist ring-1 ring-white/10 transition hover:bg-white/[0.07] hover:ring-violet-300/40"
                >
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}

        {msgs.map((m, i) =>
          m.role === "user" ? (
            <motion.div key={i} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="flex justify-end">
              <div className="max-w-[85%] rounded-2xl rounded-br-md bg-gradient-to-br from-violet-500/30 to-violet-500/10 px-4 py-2.5 text-[14px] text-white ring-1 ring-violet-300/20">
                {m.content}
              </div>
            </motion.div>
          ) : (
            <motion.div key={i} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="space-y-3">
              {m.sources && <SourceTray sources={m.sources} ms={m.retrievalMs} onCite={onCite} />}
              {m.content ? (
                <Markdown
                  text={m.content}
                  className={`text-[14px] ${m.streaming ? "streaming" : ""}`}
                  cite={(n, key) => {
                    const s = m.sources?.[n - 1];
                    return s ? <Cite key={key} n={n} source={s} onCite={onCite} /> : <span key={key}>[{n}]</span>;
                  }}
                />
              ) : (
                m.streaming && (
                  <div className="flex items-center gap-2 text-xs text-haze">
                    <LoaderCircle className="h-3.5 w-3.5 animate-spin" /> {m.sources ? "Generating answer…" : "Retrieving passages…"}
                  </div>
                )
              )}
              {m.error && <p className="text-xs text-rose-300">{m.error}</p>}
            </motion.div>
          ),
        )}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          ask(input);
        }}
        className="mt-3 flex items-center gap-2 rounded-2xl bg-ink-950/70 p-1.5 pl-4 ring-1 ring-white/10 transition focus-within:ring-violet-300/40"
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask anything about this document…"
          className="flex-1 bg-transparent text-[14px] text-white placeholder:text-haze/50 focus:outline-none"
        />
        <button
          disabled={!input.trim() || busy}
          className="grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-violet-400 to-cyan-400 text-ink-950 shadow-[0_0_20px_rgba(167,139,250,.5)] transition hover:brightness-110 disabled:opacity-30 disabled:shadow-none"
          aria-label="Send"
        >
          {busy ? <LoaderCircle className="h-4 w-4 animate-spin" /> : <ArrowUp className="h-4 w-4" />}
        </button>
      </form>
    </div>
  );
}

function SourceTray({ sources, ms, onCite }: { sources: Source[]; ms?: number; onCite: (s: Source) => void }) {
  return (
    <div>
      <div className="mb-1.5 flex items-center gap-2 label-caps">
        <span>Retrieved {sources.length} passages</span>
        {ms !== undefined && <span className="text-cyan-200/80">{ms.toFixed(0)} ms</span>}
      </div>
      <div className="flex gap-2 overflow-x-auto pb-1">
        {sources.map((s, i) => (
          <button
            key={s.chunk_id}
            onClick={() => onCite(s)}
            className="group w-48 shrink-0 rounded-xl bg-white/[0.03] p-2.5 text-left ring-1 ring-white/[0.07] transition hover:bg-white/[0.06] hover:ring-cyan-300/40"
          >
            <div className="mb-1 flex items-center gap-1.5">
              <span className="grid h-4 w-4 place-items-center rounded bg-cyan-300/15 font-mono text-[10px] text-cyan-200">{i + 1}</span>
              <span className="font-mono text-[9.5px] text-haze/70">
                cos {s.dense.toFixed(2)} · bm25 {s.bm25.toFixed(1)}
              </span>
            </div>
            <p className="line-clamp-2 text-[11.5px] leading-snug text-haze group-hover:text-mist">{s.text}</p>
          </button>
        ))}
      </div>
    </div>
  );
}

function Cite({ n, source, onCite }: { n: number; source: Source; onCite: (s: Source) => void }) {
  const [open, setOpen] = useState(false);
  return (
    <span className="relative inline-block" onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}>
      <button
        onClick={() => onCite(source)}
        className="mx-0.5 inline-grid h-[18px] min-w-[18px] place-items-center rounded-md bg-cyan-300/15 px-1 align-[1px] font-mono text-[10.5px] text-cyan-100 ring-1 ring-cyan-300/30 transition hover:bg-cyan-300/30"
      >
        {n}
      </button>
      <AnimatePresence>
        {open && (
          <motion.span
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            className="glass absolute bottom-full left-1/2 z-20 mb-2 block w-72 -translate-x-1/2 rounded-xl p-3 text-[12px] leading-snug text-mist"
          >
            <span className="mb-1 block label-caps">passage {n} · click to locate</span>
            <span className="line-clamp-5 block">{source.text}</span>
          </motion.span>
        )}
      </AnimatePresence>
    </span>
  );
}
