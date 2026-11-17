import { useEffect, useState } from "react";
import type { Analysis } from "../lib/types";
import { VERDICT, duration, pct, toneFor } from "../lib/format";
import TimelineChart from "./TimelineChart";
import { AudioIcon, FaceIcon, FrameIcon, InfoIcon, ShieldIcon, WarnIcon } from "./Icons";

const SIGNAL_ICON = { face: FaceIcon, frame: FrameIcon, audio: AudioIcon };
const TONE_COLOR = { real: "var(--real)", warn: "var(--warn)", fake: "var(--fake)" };

function Gauge({ score }: { score: number }) {
  const [shown, setShown] = useState(0);
  useEffect(() => {
    let raf = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const k = Math.min(1, (now - start) / 1100);
      setShown(score * (1 - Math.pow(1 - k, 3)));
      if (k < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [score]);
  const r = 70;
  const c = 2 * Math.PI * r;
  const tone = toneFor(score);
  return (
    <div className="gauge" aria-label={`Deepfake probability ${pct(score)}`}>
      <svg viewBox="0 0 168 168">
        <circle cx="84" cy="84" r={r} fill="none" stroke="rgba(255,255,255,0.07)" strokeWidth="10" />
        <circle
          cx="84"
          cy="84"
          r={r}
          fill="none"
          stroke={TONE_COLOR[tone]}
          strokeWidth="10"
          strokeLinecap="round"
          strokeDasharray={`${c * shown} ${c}`}
          style={{ filter: `drop-shadow(0 0 10px ${TONE_COLOR[tone]})` }}
        />
      </svg>
      <div className="gauge-center">
        <div>
          <div className="gauge-num">
            {Math.round(shown * 100)}
            <small>%</small>
          </div>
          <div className="gauge-cap">Deepfake prob.</div>
        </div>
      </div>
    </div>
  );
}

export default function ResultView({ analysis }: { analysis: Analysis }) {
  const r = analysis.result!;
  const v = VERDICT[r.verdict];
  const VIcon = v.tone === "real" ? ShieldIcon : WarnIcon;
  const evidence = analysis.evidence ?? [];

  return (
    <div className="result">
      <div className={`result-top tone-${v.tone}`}>
        <Gauge score={r.score} />
        <div style={{ position: "relative", zIndex: 1 }}>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", justifyContent: "inherit" }}>
            <span className={`chip tone-${v.tone}`}>
              <VIcon size={13} /> {v.label}
            </span>
            <span className="chip">confidence · {r.confidence}</span>
            {analysis.processingMs != null && <span className="chip">{(analysis.processingMs / 1000).toFixed(1)}s</span>}
          </div>
          <div className="verdict-title">
            {r.score < 0.35 ? (
              <>
                Looks <em className="lime">real.</em>
              </>
            ) : r.score < 0.65 ? (
              <>
                Hard to <em style={{ color: "var(--warn)" }}>call.</em>
              </>
            ) : (
              <>
                Likely <em style={{ color: "var(--fake)" }}>synthetic.</em>
              </>
            )}
          </div>
          <p className="verdict-blurb">{v.blurb}</p>
          <div className="scale" aria-hidden>
            <div className="scale-marker" style={{ left: `${r.score * 100}%` }} />
          </div>
          <div className="scale-labels" aria-hidden>
            <span>Real</span>
            <span>Uncertain</span>
            <span>Deepfake</span>
          </div>
        </div>
      </div>

      <div className="result-grid">
        <div className="card">
          <div className="card-title">
            <h4>Signal breakdown</h4>
            <span className="eyebrow">{analysis.kind === "video" ? `${r.framesAnalysed ?? "—"} frames` : duration(analysis.file.duration)}</span>
          </div>
          <div className="signals">
            {r.signals.map((s) => {
              const Icon = SIGNAL_ICON[s.key];
              const tone = s.score != null ? toneFor(s.score) : "real";
              return (
                <div className={`signal ${s.status === "skipped" ? "skipped" : ""}`} key={s.key}>
                  <div className="signal-name">
                    <Icon size={16} /> {s.label}
                  </div>
                  <div className="signal-score">{s.status === "skipped" ? "skipped" : pct(s.score)}</div>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{ width: `${(s.score ?? 0) * 100}%`, background: TONE_COLOR[tone] }}
                    />
                  </div>
                  <div className="signal-detail">
                    {s.detail}
                    {s.status === "ok" && analysis.kind === "video" ? ` · weight ${Math.round(s.weight * 100)}%` : ""}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <h4>Score over time</h4>
            <span className="eyebrow">hover to inspect</span>
          </div>
          <TimelineChart points={r.timeline} />
        </div>
      </div>

      {evidence.length > 0 && (
        <div className="card">
          <div className="card-title">
            <h4>{evidence[0].kind === "face" ? "Most suspicious faces" : "Most suspicious frames"}</h4>
            <span className="eyebrow">not stored</span>
          </div>
          <div className="evidence">
            {evidence.map((e, i) => (
              <figure key={i}>
                <img src={e.image} alt={`Frame at ${duration(e.t)} scored ${pct(e.score)}`} loading="lazy" />
                <figcaption>
                  <span>{duration(e.t)}</span>
                  <span className={`tone-${toneFor(e.score)}`}>{pct(e.score)}</span>
                </figcaption>
              </figure>
            ))}
          </div>
        </div>
      )}

      <div className="card">
        {r.notes.length > 0 && (
          <ul className="notes" style={{ marginBottom: 14 }}>
            {r.notes.map((n, i) => (
              <li key={i}>
                <InfoIcon /> {n}
              </li>
            ))}
          </ul>
        )}
        <p className="disclaimer">
          TrueSight gives a probability, not proof. Heavy compression, filters, screen recordings and background music can
          shift scores, and new generators appear constantly. Use the result as one signal alongside source checks.
        </p>
      </div>
    </div>
  );
}
