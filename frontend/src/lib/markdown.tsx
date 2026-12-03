import { Fragment, type ReactNode } from "react";

export const CLUSTER_COLORS = ["#a78bfa", "#22d3ee", "#f472b6", "#fbbf24", "#34d399", "#fb923c"];
export const clusterColor = (i: number) => CLUSTER_COLORS[i % CLUSTER_COLORS.length];

type CiteRenderer = (n: number, key: string) => ReactNode;

/** Inline: **bold**, *italic* / _italic_, `code`, and [n] citations. */
function inline(text: string, cite?: CiteRenderer, kp = "i"): ReactNode[] {
  const out: ReactNode[] = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\[\d+\]|(?<![\w*])[*_][^*_\n]+[*_](?![\w*]))/g;
  let last = 0;
  let m: RegExpExecArray | null;
  let i = 0;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(text.slice(last, m.index));
    const tok = m[0];
    const key = `${kp}-${i++}`;
    if (tok.startsWith("**")) out.push(<strong key={key}>{tok.slice(2, -2)}</strong>);
    else if (tok.startsWith("`")) out.push(<code key={key}>{tok.slice(1, -1)}</code>);
    else if (tok.startsWith("[")) {
      const n = Number(tok.slice(1, -1));
      out.push(cite ? cite(n, key) : tok);
    } else out.push(<em key={key}>{tok.slice(1, -1)}</em>);
    last = m.index + tok.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

/** Tiny streaming-safe Markdown renderer (headings, bullets, paragraphs, inline). */
export function Markdown({ text, cite, className = "" }: { text: string; cite?: CiteRenderer; className?: string }) {
  const blocks: ReactNode[] = [];
  let list: ReactNode[] = [];
  let para: string[] = [];

  const flushList = () => {
    if (list.length) blocks.push(<ul key={`ul-${blocks.length}`}>{list}</ul>);
    list = [];
  };
  const flushPara = () => {
    if (para.length) blocks.push(<p key={`p-${blocks.length}`}>{inline(para.join(" "), cite, `p${blocks.length}`)}</p>);
    para = [];
  };

  text.split("\n").forEach((raw, li) => {
    const line = raw.trimEnd();
    const h = line.match(/^#{1,6}\s+(.*)/);
    const b = line.match(/^\s*(?:[-*•]|\d+[.)])\s+(.*)/);
    if (h) {
      flushPara();
      flushList();
      blocks.push(<h3 key={`h-${li}`}>{inline(h[1], cite, `h${li}`)}</h3>);
    } else if (b) {
      flushPara();
      list.push(<li key={`li-${li}`}>{inline(b[1], cite, `l${li}`)}</li>);
    } else if (!line.trim()) {
      flushPara();
      flushList();
    } else {
      flushList();
      para.push(line);
    }
  });
  flushPara();
  flushList();
  return <div className={`prose-lumen space-y-3 ${className}`}>{blocks.map((b, i) => <Fragment key={i}>{b}</Fragment>)}</div>;
}
