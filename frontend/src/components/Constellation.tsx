import { useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import type { Cluster, Dust, Edge, Keyphrase } from "../lib/api";
import { clusterColor } from "../lib/markdown";

const W = 1000;
const H = 600;
const PAD_X = 120;
const PAD_Y = 70;

const px = (x: number) => W / 2 + (x / 1.15) * (W / 2 - PAD_X);
const py = (y: number) => H / 2 + (y / 1.15) * (H / 2 - PAD_Y);

type Props = {
  keyphrases: Keyphrase[];
  clusters: Cluster[];
  dust: Dust[];
  edges: Edge[];
  active: string | null;
  activeCluster: number | null;
  onHover: (phrase: string | null) => void;
  onPick: (phrase: string) => void;
};

/** Semantic map: PCA-projected keyphrase embeddings drawn as a constellation. */
export function Constellation({ keyphrases, clusters, dust, edges, active, activeCluster, onHover, onPick }: Props) {
  const [hover, setHover] = useState<Keyphrase | null>(null);

  // Edges reference MMR rank ids; map id -> node.
  const byId = useMemo(() => new Map(keyphrases.map((k) => [k.id, k])), [keyphrases]);

  // Relax label positions so they don't stack on top of each other.
  const labels = useMemo(() => {
    const items = keyphrases.map((k) => {
      const x = px(k.x), y = py(k.y);
      const left = x > W - 260;
      const w = k.phrase.length * 7.4 + 8;
      return { k, x, y, lx: left ? x - 14 - w : x + 14, ly: y + 4, w, left };
    });
    for (let iter = 0; iter < 60; iter++) {
      let moved = false;
      for (let i = 0; i < items.length; i++)
        for (let j = i + 1; j < items.length; j++) {
          const a = items[i], b = items[j];
          const overlapX = a.lx < b.lx + b.w && b.lx < a.lx + a.w;
          const dy = b.ly - a.ly;
          if (overlapX && Math.abs(dy) < 15) {
            const push = (15 - Math.abs(dy)) / 2 + 0.5;
            a.ly -= dy >= 0 ? push : -push;
            b.ly += dy >= 0 ? push : -push;
            moved = true;
          }
        }
      if (!moved) break;
    }
    return items;
  }, [keyphrases]);

  const nebulae = useMemo(
    () =>
      clusters.map((c) => {
        const members = keyphrases.filter((k) => k.cluster === c.id);
        const cx = members.reduce((s, k) => s + px(k.x), 0) / Math.max(members.length, 1);
        const cy = members.reduce((s, k) => s + py(k.y), 0) / Math.max(members.length, 1);
        const r = Math.max(90, ...members.map((k) => Math.hypot(px(k.x) - cx, py(k.y) - cy) + 60));
        return { id: c.id, cx, cy, r: Math.min(r, 300) };
      }),
    [clusters, keyphrases],
  );

  const focusCluster = hover?.cluster ?? activeCluster;
  const isLit = (k: Keyphrase) =>
    (active ? k.phrase.toLowerCase() === active.toLowerCase() : false) ||
    (focusCluster !== null && focusCluster !== undefined ? k.cluster === focusCluster : !active);

  return (
    <div className="relative -mx-2 overflow-x-auto px-2 sm:mx-0 sm:overflow-visible sm:px-0">
      <div className="relative min-w-[680px] sm:min-w-0">
      <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none" role="img" aria-label="Semantic map of keyphrases">
        <defs>
          <filter id="glow" x="-200%" y="-200%" width="500%" height="500%">
            <feGaussianBlur stdDeviation="6" result="b" />
            <feMerge>
              <feMergeNode in="b" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
          <filter id="nebula" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="28" />
          </filter>
          {clusters.map((c) => (
            <radialGradient key={c.id} id={`neb-${c.id}`}>
              <stop offset="0%" stopColor={clusterColor(c.id)} stopOpacity="0.32" />
              <stop offset="100%" stopColor={clusterColor(c.id)} stopOpacity="0" />
            </radialGradient>
          ))}
          <radialGradient id="core">
            <stop offset="0%" stopColor="#fff" stopOpacity="0.9" />
            <stop offset="30%" stopColor="#c4b5fd" stopOpacity="0.35" />
            <stop offset="100%" stopColor="#22d3ee" stopOpacity="0" />
          </radialGradient>
        </defs>

        {/* Orbits */}
        <g opacity="0.5">
          {[120, 220, 320, 430].map((r, i) => (
            <ellipse
              key={r}
              cx={W / 2}
              cy={H / 2}
              rx={r}
              ry={r * 0.62}
              fill="none"
              stroke="rgba(255,255,255,0.06)"
              strokeDasharray={i % 2 ? "2 8" : "1 5"}
            />
          ))}
          <line x1={PAD_X / 2} x2={W - PAD_X / 2} y1={H / 2} y2={H / 2} stroke="rgba(255,255,255,0.04)" />
          <line y1={PAD_Y / 2} y2={H - PAD_Y / 2} x1={W / 2} x2={W / 2} stroke="rgba(255,255,255,0.04)" />
        </g>
        <circle cx={W / 2} cy={H / 2} r={60} fill="url(#core)" opacity={0.35} />

        {/* Nebulae per theme */}
        {nebulae.map((n) => (
          <motion.circle
            key={n.id}
            cx={n.cx}
            cy={n.cy}
            r={n.r}
            fill={`url(#neb-${n.id})`}
            filter="url(#nebula)"
            initial={{ opacity: 0, scale: 0.6 }}
            animate={{ opacity: focusCluster === null || focusCluster === undefined || focusCluster === n.id ? 1 : 0.25, scale: 1 }}
            transition={{ duration: 1.2 }}
            style={{ transformOrigin: `${n.cx}px ${n.cy}px` }}
          />
        ))}

        {/* Stardust: runners-up candidates */}
        {dust.map((d, i) => (
          <motion.circle
            key={d.phrase}
            cx={px(d.x)}
            cy={py(d.y)}
            r={1.6}
            fill="#cbd5e1"
            initial={{ opacity: 0 }}
            animate={{ opacity: 0.35 }}
            transition={{ delay: 0.4 + i * 0.01 }}
          >
            <title>{`${d.phrase} · ${d.score.toFixed(3)} (not selected)`}</title>
          </motion.circle>
        ))}

        {/* Edges */}
        {edges.map((e, i) => {
          const a = byId.get(e.a), b = byId.get(e.b);
          if (!a || !b) return null;
          const lit = isLit(a) && isLit(b);
          return (
            <motion.line
              key={`${e.a}-${e.b}`}
              x1={px(a.x)}
              y1={py(a.y)}
              x2={px(b.x)}
              y2={py(b.y)}
              stroke={a.cluster === b.cluster ? clusterColor(a.cluster) : "#94a3b8"}
              strokeWidth={0.6 + (e.w - 0.5) * 3}
              initial={{ pathLength: 0, opacity: 0 }}
              animate={{ pathLength: 1, opacity: lit ? 0.45 : 0.08 }}
              transition={{ duration: 1, delay: 0.6 + i * 0.03 }}
            />
          );
        })}

        {/* Nodes */}
        {labels.map(({ k, x, y, lx, ly }, i) => {
          const color = clusterColor(k.cluster);
          const lit = isLit(k);
          const isActive = active?.toLowerCase() === k.phrase.toLowerCase() || hover?.id === k.id;
          const r = 4 + k.strength * 7;
          return (
            <motion.g
              key={k.id}
              initial={{ x: W / 2 - x, y: H / 2 - y, opacity: 0 }}
              animate={{ x: 0, y: 0, opacity: lit ? 1 : 0.22 }}
              transition={{ type: "spring", stiffness: 60, damping: 14, delay: 0.15 + i * 0.045 }}
              className="cursor-pointer"
              onMouseEnter={() => {
                setHover(k);
                onHover(k.phrase);
              }}
              onMouseLeave={() => {
                setHover(null);
                onHover(null);
              }}
              onClick={() => onPick(k.phrase)}
            >
              <circle cx={x} cy={y} r={r * 2.6} fill={color} opacity={isActive ? 0.25 : 0.08} />
              <circle cx={x} cy={y} r={r} fill={color} filter="url(#glow)" />
              <circle cx={x} cy={y} r={r * 0.42} fill="#fff" opacity={0.9} />
              {isActive && (
                <circle cx={x} cy={y} r={r + 7} fill="none" stroke={color} strokeWidth={1}>
                  <animate attributeName="r" from={r + 3} to={r + 16} dur="1.4s" repeatCount="indefinite" />
                  <animate attributeName="opacity" from="0.8" to="0" dur="1.4s" repeatCount="indefinite" />
                </circle>
              )}
              {Math.abs(ly - (y + 4)) > 6 && (
                <line x1={x} y1={y} x2={lx + (lx < x ? labels[i].w - 4 : 0)} y2={ly - 4} stroke={color} strokeOpacity={0.3} strokeWidth={0.6} />
              )}
              <text
                x={lx}
                y={ly}
                fill={isActive ? "#fff" : "rgba(226,232,240,0.88)"}
                fontSize={k.strength > 0.75 ? 14 : 12.5}
                fontWeight={k.strength > 0.75 ? 600 : 450}
                style={{ paintOrder: "stroke", stroke: "rgba(4,5,10,0.85)", strokeWidth: 4, fontFamily: "Inter" }}
              >
                {k.phrase}
              </text>
            </motion.g>
          );
        })}
      </svg>

      {/* Tooltip */}
      <AnimatePresence>
        {hover && (
          <motion.div
            key={hover.id}
            initial={{ opacity: 0, y: 6, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0 }}
            className="glass pointer-events-none absolute z-10 w-56 rounded-xl p-3 text-xs"
            style={{
              left: `${Math.min(Math.max((px(hover.x) / W) * 100, 12), 78)}%`,
              top: `${(py(hover.y) / H) * 100}%`,
              transform: "translate(-50%, 18px)",
            }}
          >
            <div className="mb-1.5 flex items-center gap-2">
              <span className="h-2 w-2 rounded-full" style={{ background: clusterColor(hover.cluster), boxShadow: `0 0 10px ${clusterColor(hover.cluster)}` }} />
              <span className="font-medium text-white">{hover.phrase}</span>
            </div>
            <div className="grid grid-cols-3 gap-2 font-mono text-[10.5px] text-haze">
              <Stat k="cosine" v={hover.score.toFixed(3)} />
              <Stat k="mentions" v={String(hover.count)} />
              <Stat k="n-gram" v={String(hover.ngram)} />
            </div>
            <div className="mt-2 truncate text-[11px] text-haze/80">
              theme · {clusters.find((c) => c.id === hover.cluster)?.label}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
      </div>
    </div>
  );
}

function Stat({ k, v }: { k: string; v: string }) {
  return (
    <div>
      <div className="text-[9.5px] uppercase tracking-wider text-haze/60">{k}</div>
      <div className="text-mist">{v}</div>
    </div>
  );
}
