import { useMemo, useRef, useState } from "react";
import type { TimelinePoint } from "../lib/types";
import { duration, pct } from "../lib/format";

const W = 600;
const H = 180;
const PAD = { l: 34, r: 10, t: 10, b: 24 };
const LABELS: Record<string, string> = { face: "Face", frame: "Frame", audio: "Voice" };

/** Single-series line of the per-moment deepfake score, with a crosshair tooltip showing the signal breakdown. */
export default function TimelineChart({ points }: { points: TimelinePoint[] }) {
  const ref = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<number | null>(null);

  const { path, area, xs, ys, maxT } = useMemo(() => {
    const maxT = Math.max(...points.map((p) => p.end ?? p.t), 0.001);
    const x = (t: number) => PAD.l + (t / maxT) * (W - PAD.l - PAD.r);
    const y = (s: number) => PAD.t + (1 - s) * (H - PAD.t - PAD.b);
    const xs = points.map((p) => x(p.end != null ? (p.t + p.end) / 2 : p.t));
    const ys = points.map((p) => y(p.score));
    const path = xs.map((px, i) => `${i ? "L" : "M"}${px.toFixed(1)},${ys[i].toFixed(1)}`).join(" ");
    const area = points.length
      ? `${path} L${xs[xs.length - 1].toFixed(1)},${y(0)} L${xs[0].toFixed(1)},${y(0)} Z`
      : "";
    return { path, area, xs, ys, maxT };
  }, [points]);

  if (points.length < 2) {
    return <p className="disclaimer">Not enough segments to draw a timeline for this clip.</p>;
  }

  const onMove = (e: React.PointerEvent) => {
    const rect = ref.current!.getBoundingClientRect();
    const vx = ((e.clientX - rect.left) / rect.width) * W;
    let best = 0;
    xs.forEach((px, i) => {
      if (Math.abs(px - vx) < Math.abs(xs[best] - vx)) best = i;
    });
    setHover(best);
  };

  const yTick = (s: number) => PAD.t + (1 - s) * (H - PAD.t - PAD.b);
  const hp = hover != null ? points[hover] : null;
  const leftPct = hover != null ? (xs[hover] / W) * 100 : 0;

  return (
    <div
      className="chart"
      ref={ref}
      onPointerMove={onMove}
      onPointerLeave={() => setHover(null)}
      role="img"
      aria-label={`Deepfake score over time. Peak ${pct(Math.max(...points.map((p) => p.score)))}.`}
    >
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
        <defs>
          <linearGradient id="areaGrad" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="#C6F432" stopOpacity="0.28" />
            <stop offset="100%" stopColor="#C6F432" stopOpacity="0" />
          </linearGradient>
        </defs>
        {[0, 0.5, 1].map((s) => (
          <g key={s}>
            <line className="grid-line" x1={PAD.l} x2={W - PAD.r} y1={yTick(s)} y2={yTick(s)} />
            <text className="axis-label" x={PAD.l - 8} y={yTick(s) + 3} textAnchor="end">
              {s * 100}%
            </text>
          </g>
        ))}
        <line className="threshold" x1={PAD.l} x2={W - PAD.r} y1={yTick(0.65)} y2={yTick(0.65)} />
        <text className="axis-label" x={PAD.l} y={H - 6}>
          0s
        </text>
        <text className="axis-label" x={W - PAD.r} y={H - 6} textAnchor="end">
          {duration(maxT)}
        </text>
        <path className="area" d={area} />
        <path className="line" d={path} vectorEffect="non-scaling-stroke" />
        {hover != null && (
          <>
            <line className="crosshair" x1={xs[hover]} x2={xs[hover]} y1={PAD.t} y2={H - PAD.b} vectorEffect="non-scaling-stroke" />
            <circle className="marker" cx={xs[hover]} cy={ys[hover]} r={5} />
          </>
        )}
      </svg>
      {hp && (
        <div
          className="tooltip"
          style={{ left: `${leftPct}%`, transform: `translateX(${leftPct > 60 ? "-105%" : "8px"})` }}
        >
          <div className="row">
            <span>{hp.end != null ? `${duration(hp.t)}–${duration(hp.end)}` : `at ${duration(hp.t)}`}</span>
            <b>{pct(hp.score)}</b>
          </div>
          {(["face", "frame", "audio"] as const)
            .filter((k) => hp[k] != null && !(hp.end != null && k === "audio"))
            .map((k) => (
              <div className="row" key={k}>
                <span>{LABELS[k]}</span>
                <span>{pct(hp[k])}</span>
              </div>
            ))}
        </div>
      )}
    </div>
  );
}
