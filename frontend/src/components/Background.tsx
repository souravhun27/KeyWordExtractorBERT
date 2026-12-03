import { useEffect, useRef } from "react";

/** Layered cosmic backdrop: starfield canvas, aurora blobs, grid, cursor spotlight, film grain. */
export function Background() {
  const canvas = useRef<HTMLCanvasElement>(null);

  // Cursor-reactive lighting: page spotlight + gradient borders on the hovered card.
  useEffect(() => {
    const root = document.documentElement;
    let raf = 0;
    const onMove = (e: PointerEvent) => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        root.style.setProperty("--mx", `${e.clientX}px`);
        root.style.setProperty("--my", `${e.clientY}px`);
        const card = (e.target as Element | null)?.closest?.(".card") as HTMLElement | null;
        if (card) {
          const r = card.getBoundingClientRect();
          card.style.setProperty("--cx", `${e.clientX - r.left}px`);
          card.style.setProperty("--cy", `${e.clientY - r.top}px`);
        }
      });
    };
    window.addEventListener("pointermove", onMove, { passive: true });
    return () => window.removeEventListener("pointermove", onMove);
  }, []);

  // Twinkling starfield with slow parallax drift.
  useEffect(() => {
    const c = canvas.current!;
    const ctx = c.getContext("2d")!;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    let w = 0, h = 0, raf = 0;
    const stars = Array.from({ length: 160 }, () => ({
      x: Math.random(), y: Math.random(), z: Math.random() * 0.8 + 0.2,
      p: Math.random() * Math.PI * 2, s: Math.random() * 0.02 + 0.004,
    }));
    const resize = () => {
      w = c.width = window.innerWidth * dpr;
      h = c.height = window.innerHeight * dpr;
    };
    resize();
    window.addEventListener("resize", resize);
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const draw = (t: number) => {
      ctx.clearRect(0, 0, w, h);
      for (const st of stars) {
        const x = ((st.x + (reduce ? 0 : t * 0.0000025 * st.z)) % 1) * w;
        const y = st.y * h;
        const a = 0.25 + 0.75 * Math.abs(Math.sin(st.p + t * 0.001 * st.s * 40));
        ctx.globalAlpha = a * st.z;
        ctx.fillStyle = st.z > 0.85 ? "#e9d5ff" : "#cbd5e1";
        ctx.beginPath();
        ctx.arc(x, y, st.z * 1.1 * dpr, 0, Math.PI * 2);
        ctx.fill();
      }
      if (!reduce) raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", resize);
    };
  }, []);

  return (
    <div aria-hidden className="pointer-events-none fixed inset-0 -z-10 overflow-hidden">
      <canvas ref={canvas} className="absolute inset-0 h-full w-full opacity-70" />
      <div className="absolute -top-[30%] left-[10%] h-[70vmax] w-[70vmax] rounded-full bg-[radial-gradient(circle,rgba(124,58,237,0.30),transparent_60%)] blur-3xl animate-aurora" />
      <div className="absolute -top-[20%] right-[-15%] h-[60vmax] w-[60vmax] rounded-full bg-[radial-gradient(circle,rgba(6,182,212,0.20),transparent_60%)] blur-3xl animate-aurora [animation-delay:-7s]" />
      <div className="absolute bottom-[-35%] left-[-10%] h-[60vmax] w-[60vmax] rounded-full bg-[radial-gradient(circle,rgba(236,72,153,0.13),transparent_60%)] blur-3xl animate-aurora [animation-delay:-13s]" />
      <div className="grid-lines absolute inset-0" />
      <div className="spotlight absolute inset-0" />
      <div className="grain absolute inset-0" />
      <div className="absolute inset-x-0 bottom-0 h-40 bg-gradient-to-t from-ink-950 to-transparent" />
    </div>
  );
}
