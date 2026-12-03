import { forwardRef, useEffect, useImperativeHandle, useMemo, useRef, type ReactNode } from "react";
import { ScanText } from "lucide-react";
import type { Keyphrase } from "../lib/api";
import { clusterColor } from "../lib/markdown";
import { CardHeader } from "./Panels";

export type LensHandle = { jumpTo: (phrase: string) => void };

const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** The source text with every keyphrase occurrence marked in its theme colour. */
export const DocumentLens = forwardRef<
  LensHandle,
  {
    text: string;
    keyphrases: Keyphrase[];
    active: string | null;
    activeCluster: number | null;
    flash: { start: number; end: number; nonce: number } | null;
    onHover: (p: string | null) => void;
    title?: string;
  }
>(function DocumentLens({ text, keyphrases, active, activeCluster, flash, onHover, title }, ref) {
  const box = useRef<HTMLDivElement>(null);
  const cursor = useRef<Record<string, number>>({});

  const { re, lookup } = useMemo(() => {
    const sorted = [...keyphrases].sort((a, b) => b.phrase.length - a.phrase.length);
    const lookup = new Map<string, Keyphrase>();
    sorted.forEach((k) => lookup.set(k.phrase.toLowerCase(), k));
    // Allow simple plural/possessive variants: "galaxy" matches "galaxies"? (handled by y→ies)
    const alts = sorted.map((k) => {
      const p = esc(k.phrase);
      const plural = /y$/i.test(k.phrase) ? `${p.slice(0, -1)}(?:y|ies)` : `${p}(?:s|es|'s)?`;
      return plural;
    });
    return { re: alts.length ? new RegExp(`\\b(${alts.join("|")})\\b`, "gi") : null, lookup };
  }, [keyphrases]);

  const resolve = (m: string) => {
    const low = m.toLowerCase();
    return (
      lookup.get(low) ||
      lookup.get(low.replace(/ies$/, "y")) ||
      lookup.get(low.replace(/'s$/, "")) ||
      lookup.get(low.replace(/es$/, "")) ||
      lookup.get(low.replace(/s$/, ""))
    );
  };

  const mark = (chunk: string, keyBase: string): ReactNode[] => {
    if (!re) return [chunk];
    const out: ReactNode[] = [];
    let last = 0;
    let i = 0;
    for (const m of chunk.matchAll(re)) {
      const k = resolve(m[0]);
      if (!k) continue;
      if (m.index! > last) out.push(chunk.slice(last, m.index));
      const isActive = !!active && active.toLowerCase() === k.phrase.toLowerCase();
      const dim = (activeCluster !== null && k.cluster !== activeCluster) || (!!active && !isActive);
      out.push(
        <mark
          key={`${keyBase}-${i++}`}
          className="kp"
          data-phrase={k.phrase.toLowerCase()}
          data-active={isActive}
          data-dim={dim}
          style={{ ["--c" as string]: clusterColor(k.cluster) }}
          onMouseEnter={() => onHover(k.phrase)}
          onMouseLeave={() => onHover(null)}
        >
          {m[0]}
        </mark>,
      );
      last = m.index! + m[0].length;
    }
    if (last < chunk.length) out.push(chunk.slice(last));
    return out;
  };

  const body = useMemo(() => {
    if (!flash) return mark(text, "t");
    const { start, end } = flash;
    return [
      ...mark(text.slice(0, start), "a"),
      <span key={`flash-${flash.nonce}`} data-flash className="flash">
        {mark(text.slice(start, end), "b")}
      </span>,
      ...mark(text.slice(end), "c"),
    ];
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [text, re, active, activeCluster, flash]);

  // Scroll inside the lens only — never yank the whole page.
  const centerInBox = (el: Element | null | undefined) => {
    const b = box.current;
    if (!b || !el) return;
    const top = (el as HTMLElement).getBoundingClientRect().top - b.getBoundingClientRect().top + b.scrollTop;
    b.scrollTo({ top: top - b.clientHeight / 3, behavior: "smooth" });
  };

  useEffect(() => {
    if (flash) centerInBox(box.current?.querySelector("[data-flash]"));
  }, [flash]);

  useImperativeHandle(ref, () => ({
    jumpTo(phrase: string) {
      const nodes = box.current?.querySelectorAll<HTMLElement>(`mark[data-phrase="${CSS.escape(phrase.toLowerCase())}"]`);
      if (!nodes?.length) return;
      const n = (cursor.current[phrase] = ((cursor.current[phrase] ?? -1) + 1) % nodes.length);
      centerInBox(nodes[n]);
      nodes[n].animate(
        [{ transform: "scale(1)" }, { transform: "scale(1.12)" }, { transform: "scale(1)" }],
        { duration: 500, easing: "ease-out" },
      );
    },
  }));

  return (
    <div className="card flex h-full flex-col p-5">
      <CardHeader
        icon={<ScanText className="h-3.5 w-3.5" />}
        title="Document lens"
        right={<span className="label-caps max-w-[14rem] truncate">{title ?? "source text"}</span>}
      />
      <div
        ref={box}
        className="relative flex-1 overflow-y-auto whitespace-pre-line pr-3 text-[14.5px] leading-[1.85] text-mist/80 [mask-image:linear-gradient(transparent,#000_24px,#000_calc(100%-40px),transparent)]"
        style={{ maxHeight: 560 }}
      >
        <div className="py-4">{body}</div>
      </div>
    </div>
  );
});
