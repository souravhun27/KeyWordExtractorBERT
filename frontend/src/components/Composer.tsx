import { useEffect, useRef, useState, type DragEvent } from "react";
import { AnimatePresence, motion } from "motion/react";
import { ArrowRight, FileUp, LoaderCircle, Sparkles, X } from "lucide-react";
import { api } from "../lib/api";
import { SAMPLES } from "../lib/samples";

export type Options = { top_n: number; diversity: number; max_ngram: number };

export function Composer({
  busy,
  onSubmit,
  compact = false,
}: {
  busy: boolean;
  onSubmit: (text: string, opts: Options, label?: string) => void;
  compact?: boolean;
}) {
  const [text, setText] = useState("");
  const [label, setLabel] = useState<string | undefined>();
  const [opts, setOpts] = useState<Options>({ top_n: 12, diversity: 0.5, max_ngram: 3 });
  const [drag, setDrag] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  const ready = words >= 12 && !busy && !uploading;

  async function loadFile(f: File) {
    setErr(null);
    setUploading(true);
    try {
      const r = await api.extractFile(f);
      setText(r.text);
      setLabel(r.filename + (r.pages ? ` · ${r.pages} pages` : ""));
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setUploading(false);
    }
  }

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDrag(false);
    const f = e.dataTransfer.files?.[0];
    if (f) loadFile(f);
  };

  const submit = () => ready && onSubmit(text, opts, label);

  // Ctrl/⌘ + Enter submits from anywhere on the page.
  const submitRef = useRef(submit);
  submitRef.current = submit;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        submitRef.current();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <motion.div
      layout
      className="card relative w-full p-2"
      onDragOver={(e) => {
        e.preventDefault();
        setDrag(true);
      }}
      onDragLeave={() => setDrag(false)}
      onDrop={onDrop}
    >
      <div className="relative rounded-[1.15rem] bg-ink-950/60 ring-1 ring-white/5">
        {label && (
          <div className="flex items-center gap-2 px-5 pt-4 text-xs text-haze">
            <FileUp className="h-3.5 w-3.5 text-violet-300" />
            <span className="truncate">{label}</span>
            <button
              className="ml-auto rounded-md p-1 hover:bg-white/5"
              onClick={() => {
                setLabel(undefined);
                setText("");
              }}
              aria-label="Clear document"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
        <textarea
          value={text}
          onChange={(e) => {
            setText(e.target.value);
            if (label?.startsWith("Sample")) setLabel(undefined);
          }}
          placeholder="Paste an article, a paper, meeting notes… or drop a PDF anywhere here."
          className={`w-full resize-none bg-transparent px-5 py-4 text-[15px] leading-relaxed text-mist placeholder:text-haze/50 focus:outline-none ${
            compact ? "h-28" : "h-52"
          }`}
          spellCheck={false}
        />

        <AnimatePresence>
          {(drag || uploading) && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="absolute inset-0 grid place-items-center rounded-[1.15rem] border border-dashed border-violet-400/50 bg-violet-500/10 backdrop-blur-sm"
            >
              <div className="flex items-center gap-3 text-sm text-violet-100">
                {uploading ? <LoaderCircle className="h-5 w-5 animate-spin" /> : <FileUp className="h-5 w-5" />}
                {uploading ? "Reading document…" : "Drop PDF, TXT or Markdown"}
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Controls */}
        <div className="flex flex-wrap items-center gap-x-6 gap-y-3 border-t border-white/5 px-5 py-3.5">
          <Slider
            label="Keyphrases"
            value={opts.top_n}
            min={5}
            max={25}
            step={1}
            display={String(opts.top_n)}
            onChange={(v) => setOpts({ ...opts, top_n: v })}
          />
          <Slider
            label="Diversity"
            value={opts.diversity}
            min={0}
            max={0.9}
            step={0.05}
            display={opts.diversity < 0.3 ? "focused" : opts.diversity < 0.65 ? "balanced" : "diverse"}
            onChange={(v) => setOpts({ ...opts, diversity: v })}
          />
          <div className="flex items-center gap-2.5">
            <span className="label-caps">N-gram</span>
            <div className="flex rounded-lg bg-white/5 p-0.5 ring-1 ring-white/5">
              {[1, 2, 3].map((n) => (
                <button
                  key={n}
                  onClick={() => setOpts({ ...opts, max_ngram: n })}
                  className={`relative rounded-md px-2.5 py-1 font-mono text-xs transition ${
                    opts.max_ngram === n ? "text-white" : "text-haze hover:text-mist"
                  }`}
                >
                  {opts.max_ngram === n && (
                    <motion.span layoutId="ngram" className="absolute inset-0 rounded-md bg-violet-500/30 ring-1 ring-violet-300/30" />
                  )}
                  <span className="relative">1–{n}</span>
                </button>
              ))}
            </div>
          </div>

          <div className="ml-auto flex items-center gap-3">
            <input
              ref={fileRef}
              type="file"
              accept=".pdf,.txt,.md,.markdown"
              hidden
              onChange={(e) => e.target.files?.[0] && loadFile(e.target.files[0])}
            />
            <button
              onClick={() => fileRef.current?.click()}
              className="flex items-center gap-2 rounded-xl px-3 py-2 text-sm text-haze ring-1 ring-white/10 transition hover:bg-white/5 hover:text-white"
            >
              <FileUp className="h-4 w-4" /> Upload
            </button>
            <IlluminateButton disabled={!ready} busy={busy} onClick={submit} />
          </div>
        </div>
      </div>

      {/* Footer: samples + status */}
      <div className="flex flex-wrap items-center gap-2 px-3 pb-1.5 pt-3">
        <span className="label-caps mr-1">Try</span>
        {SAMPLES.map((s) => (
          <button
            key={s.title}
            onClick={() => {
              setText(s.text);
              setLabel(`Sample · ${s.title}`);
              setErr(null);
            }}
            className="group flex items-center gap-2 rounded-full bg-white/[0.03] px-3 py-1.5 text-xs text-haze ring-1 ring-white/10 transition hover:bg-white/[0.07] hover:text-white hover:ring-violet-300/40"
          >
            <span className="h-1.5 w-1.5 rounded-full bg-gradient-to-br from-violet-300 to-cyan-300 shadow-[0_0_8px_rgba(167,139,250,.9)]" />
            {s.title}
            <span className="text-haze/50 group-hover:text-haze">{s.tag}</span>
          </button>
        ))}
        <span className="ml-auto font-mono text-[11px] text-haze/60">
          {err ? <span className="text-rose-300">{err}</span> : words ? `${words.toLocaleString()} words · Ctrl ↵` : ""}
        </span>
      </div>
    </motion.div>
  );
}

function Slider(props: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  display: string;
  onChange: (v: number) => void;
}) {
  const fill = ((props.value - props.min) / (props.max - props.min)) * 100;
  return (
    <label className="flex items-center gap-3">
      <span className="label-caps">{props.label}</span>
      <input
        type="range"
        className="slider w-28"
        style={{ ["--fill" as string]: `${fill}%` }}
        min={props.min}
        max={props.max}
        step={props.step}
        value={props.value}
        onChange={(e) => props.onChange(Number(e.target.value))}
      />
      <span className="w-14 font-mono text-xs text-violet-200">{props.display}</span>
    </label>
  );
}

function IlluminateButton({ disabled, busy, onClick }: { disabled: boolean; busy: boolean; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className="group relative overflow-hidden rounded-xl p-px transition disabled:cursor-not-allowed disabled:opacity-40"
    >
      <span className="absolute inset-[-100%] animate-[spin_4s_linear_infinite] bg-[conic-gradient(from_0deg,#a78bfa,#22d3ee,#f472b6,#a78bfa)] opacity-80 group-disabled:opacity-30" />
      <span className="relative flex items-center gap-2 rounded-[11px] bg-ink-900/90 px-4 py-2 text-sm font-medium text-white backdrop-blur transition group-hover:bg-ink-900/60">
        {busy ? <LoaderCircle className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4 text-violet-200" />}
        Illuminate
        <ArrowRight className="h-4 w-4 transition group-hover:translate-x-0.5" />
      </span>
    </button>
  );
}
