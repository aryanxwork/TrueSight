import { useEffect, useState } from "react";
import type { Health, Stats } from "../lib/types";
import { BENCHMARKED_COUNT, MODEL_CARDS } from "../lib/models";
import { ArrowIcon, Logo } from "./Icons";

export function Nav({ health }: { health: Health | null }) {
  const [scrolled, setScrolled] = useState(false);
  const [active, setActive] = useState("analyze");
  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 8);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    const ids = ["analyze", "how", "models", "history"];
    const io = new IntersectionObserver(
      (entries) => entries.forEach((e) => e.isIntersecting && setActive(e.target.id)),
      { rootMargin: "-45% 0px -50% 0px" },
    );
    ids.forEach((id) => {
      const el = document.getElementById(id);
      if (el) io.observe(el);
    });
    return () => {
      window.removeEventListener("scroll", onScroll);
      io.disconnect();
    };
  }, []);

  const m = health?.models;
  const status = !health
    ? { tone: "", text: "connecting" }
    : m?.state === "ready" || m?.state === "degraded"
      ? { tone: "tone-real", text: "models online" }
      : m?.state === "error"
        ? { tone: "tone-fake", text: "models offline" }
        : { tone: "tone-warn", text: "warming up" };

  return (
    <header className={`nav ${scrolled ? "scrolled" : ""}`}>
      <div className="container nav-inner">
        <a href="#top" className="brand" aria-label="TrueSight home">
          <span className="brand-mark">
            <Logo size={18} color="#0B0B0C" />
          </span>
          TrueSight
        </a>
        <nav aria-label="Primary">
          <ul className="nav-links">
            {[
              ["analyze", "Analyze"],
              ["how", "How it works"],
              ["models", "Models"],
              ["history", "History"],
            ].map(([id, label]) => (
              <li key={id}>
                <a href={`#${id}`} className={active === id ? "active" : ""}>
                  {label}
                </a>
              </li>
            ))}
          </ul>
        </nav>
        <div className="nav-right">
          <span className={`chip nav-status ${status.tone}`} title={health ? `database: ${health.database.mode}` : ""}>
            <span className={`dot ${status.text === "warming up" ? "pulse" : ""}`} /> {status.text}
          </span>
          <a href="#scan-video" className="btn btn-white btn-sm">
            Start scan
          </a>
        </div>
      </div>
    </header>
  );
}

function fmtCount(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(n >= 1e4 ? 0 : 1)}K`;
  return String(n);
}

export function Hero({ stats }: { stats: Stats | null }) {
  const flaggedPct = stats && stats.total ? Math.round((stats.flagged / stats.total) * 100) : null;
  const left = [
    { v: stats ? fmtCount(stats.total) : "—", k: "Clips analysed" },
    { v: flaggedPct != null ? `${flaggedPct}%` : "—", k: "Flagged as fake" },
  ];
  const right = [
    { v: "5", k: "Forensic models" },
    { v: stats?.avgProcessingMs ? `${(stats.avgProcessingMs / 1000).toFixed(0)}s` : "—", k: "Avg. scan time" },
  ];
  return (
    <section className="hero" id="top">
      <div className="hero-glow" aria-hidden />
      <div className="container">
        <div className="hero-grid">
          <div className="hero-stats left">
            {left.map((s) => (
              <div key={s.k}>
                <div className="stat-num">{s.v}</div>
                <div className="stat-label">{s.k}</div>
              </div>
            ))}
          </div>
          <div className="hero-center">
            <span className="chip">
              <span className="dot tone-real" /> no sign-up · files deleted after scan
            </span>
            <h1>
              Trust what you <em>see</em>
              <br />
              <em>and</em> hear.
            </h1>
            <p className="hero-sub">
              Upload a video or voice clip. Forensic AI checks faces, frames and voice, then gives you one honest number:
              the chance it's a deepfake.
            </p>
            <div className="hero-cta">
              <a className="btn btn-primary" href="#scan-video">
                Scan a video <ArrowIcon />
              </a>
              <a className="btn btn-ghost" href="#scan-audio">
                Scan audio
              </a>
            </div>
          </div>
          <div className="hero-stats right">
            {right.map((s) => (
              <div key={s.k}>
                <div className="stat-num">{s.v}</div>
                <div className="stat-label">{s.k}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="hero-preview" aria-hidden>
          <div className="preview-card">
            <div className="eyebrow">
              <span className="dot" /> Recent verdicts
            </div>
            {[
              ["VD", "press_conference.mp4", "Real", "tone-real"],
              ["AU", "ceo_voicemail.m4a", "Fake", "tone-fake"],
              ["VD", "viral_clip_03.webm", "Unsure", "tone-warn"],
              ["AU", "podcast_intro.mp3", "Real", "tone-real"],
            ].map(([a, n, v, t]) => (
              <div className="pv-row" key={n}>
                <span className="avatar">{a}</span>
                <span className="name">{n}</span>
                <span className={`chip ${t}`} style={{ height: 20, fontSize: 10 }}>
                  {v}
                </span>
              </div>
            ))}
          </div>
          <div className="preview-card">
            <div className="eyebrow">
              <span className="dot" /> Deepfake probability
            </div>
            <div className="pv-score">
              <span className="big">92</span>
              <span className="mono" style={{ color: "var(--muted)", fontSize: 12 }}>
                / 100 · likely synthetic
              </span>
            </div>
            <div className="bars" style={{ marginTop: 18 }}>
              {[
                ["Face", 94],
                ["Frames", 71],
                ["Voice", 97],
              ].map(([k, v]) => (
                <div className="bar-row" key={k}>
                  <span>{k}</span>
                  <div className="bar-track">
                    <div className="bar-fill" style={{ width: `${v}%` }} />
                  </div>
                  <span>{v}%</span>
                </div>
              ))}
            </div>
          </div>
          <div className="preview-card">
            <div className="eyebrow">
              <span className="dot" /> Segment timeline
            </div>
            <svg viewBox="0 0 200 100" style={{ width: "100%", height: 120 }}>
              {[20, 50, 80].map((y) => (
                <line key={y} x1="0" x2="200" y1={y} y2={y} stroke="rgba(255,255,255,0.06)" />
              ))}
              <path
                d="M0,80 L25,76 L50,70 L75,72 L100,45 L125,30 L150,34 L175,22 L200,25"
                fill="none"
                stroke="#C6F432"
                strokeWidth="2"
              />
            </svg>
          </div>
        </div>
      </div>
    </section>
  );
}

export function HowItWorks() {
  const steps = [
    ["01", "Upload", "Drop a clip. It's validated in your browser, then checked again on the server: format, size, length and decodability."],
    ["02", "Decompose", "Video is sampled into frames. Faces are found and aligned. Audio is resampled to 16 kHz and split into overlapping windows."],
    ["03", "Inspect", "Specialised detectors look for face-swap artefacts, AI-generator fingerprints and synthetic-voice traces."],
    ["04", "Score", "Signals are fused into one calibrated probability, with a timeline that shows where in the clip it gets suspicious."],
  ];
  return (
    <section className="section" id="how">
      <div className="container">
        <div className="section-head">
          <span className="eyebrow">How it works</span>
          <h2>
            Four steps. <em>One</em> number.
          </h2>
          <p>No account, no tracking. Uploads are deleted as soon as the analysis finishes. Only the score is kept, for 30 days.</p>
        </div>
        <div className="steps-grid">
          {steps.map(([n, t, d]) => (
            <div className="step-card" key={n}>
              <span className="n">{n}</span>
              <h3>{t}</h3>
              <p>{d}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

export function Models() {
  return (
    <section className="section" id="models">
      <div className="container">
        <div className="section-head">
          <span className="eyebrow">Models & benchmarks</span>
          <h2>
            Chosen by <em>testing</em>, not hype.
          </h2>
          <p>
            We benchmarked {BENCHMARKED_COUNT} open detectors on public datasets they were not trained on, then kept the
            winners. Most popular community models scored close to a coin flip (AUC ≈ 0.5) once tested outside their own
            training data. Every number below comes from our own runs.
          </p>
        </div>
        <div className="models-grid">
          {MODEL_CARDS.map((m) => (
            <article className="model-card" key={m.repo}>
              <span className="eyebrow">{m.role}</span>
              <h3>{m.name}</h3>
              <a className="repo" href={m.href} target="_blank" rel="noreferrer">
                {m.repo} ↗
              </a>
              <p>{m.blurb}</p>
              <div className="metric-row">
                {m.metrics.map((x) => (
                  <div className="metric" key={x.k}>
                    <div className="v">{x.v}</div>
                    <div className="k">{x.k}</div>
                  </div>
                ))}
              </div>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}

export function Footer({ health }: { health: Health | null }) {
  return (
    <footer className="footer">
      <div className="container footer-inner">
        <div>
          <a href="#top" className="brand">
            <span className="brand-mark">
              <Logo size={18} color="#0B0B0C" />
            </span>
            TrueSight
          </a>
          <p>
            A probability, not proof. Detectors can be fooled and can make mistakes. Always verify important media with the
            original source.
          </p>
        </div>
        <div className="mono" style={{ fontSize: 11, textAlign: "right" }}>
          <div>storage · {health?.database.mode ?? "—"}</div>
          <div>models · {health?.models.state ?? "—"}</div>
          <div>
            <a href="/api/docs" style={{ color: "var(--muted)" }}>
              API docs
            </a>
          </div>
        </div>
      </div>
    </footer>
  );
}
