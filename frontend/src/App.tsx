import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./lib/api";
import { DEFAULT_LIMITS } from "./lib/format";
import type { Health, Limits, Stats } from "./lib/types";
import History from "./components/History";
import { Footer, Hero, HowItWorks, Models, Nav } from "./components/Sections";
import UploadPanel from "./components/UploadPanel";

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [limits, setLimits] = useState<Limits>(DEFAULT_LIMITS);
  const [stats, setStats] = useState<Stats | null>(null);
  const [historyKey, setHistoryKey] = useState(0);
  const [toast, setToast] = useState<string | null>(null);
  const toastTimer = useRef<ReturnType<typeof setTimeout>>(undefined);

  const notify = useCallback((msg: string) => {
    setToast(msg);
    clearTimeout(toastTimer.current);
    toastTimer.current = setTimeout(() => setToast(null), 3200);
  }, []);

  // Health polling: fast while models warm up, slow afterwards.
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>;
    let alive = true;
    const tick = async () => {
      let delay = 30000;
      try {
        const h = await api.health();
        if (!alive) return;
        setHealth(h);
        if (h.models.state === "loading" || h.models.state === "idle") delay = 4000;
      } catch {
        delay = 8000;
      }
      timer = setTimeout(tick, delay);
    };
    tick();
    api.config().then((c) => setLimits(c.limits)).catch(() => undefined);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, []);

  const refreshStats = useCallback(() => {
    api.stats().then(setStats).catch(() => undefined);
  }, []);
  useEffect(refreshStats, [refreshStats]);

  const onComplete = useCallback(() => {
    setHistoryKey((k) => k + 1);
    refreshStats();
  }, [refreshStats]);

  // Reveal-on-scroll for sections.
  useEffect(() => {
    const els = document.querySelectorAll(".reveal");
    const io = new IntersectionObserver((entries) => entries.forEach((e) => e.isIntersecting && e.target.classList.add("in")), {
      threshold: 0.08,
    });
    els.forEach((el) => io.observe(el));
    return () => io.disconnect();
  }, []);

  const videoReady = !!health?.models.videoReady;
  const audioReady = !!health?.models.audioReady;

  return (
    <>
      <Nav health={health} />
      <main>
        <Hero stats={stats} />
        <section className="section" id="analyze" style={{ paddingTop: 56 }}>
          <div className="container">
            <div className="section-head">
              <span className="eyebrow">Analyze</span>
              <h2>
                Drop it in. <em>Know</em> in seconds.
              </h2>
              <p>Pick the section that matches your file. Each clip is analysed on its own and deleted right after.</p>
            </div>
            {health && health.models.state === "error" && (
              <div className="alert alert-error" style={{ marginBottom: 20 }}>
                Detection models failed to load on the server. Uploads are disabled until it's fixed.
              </div>
            )}
            <div className="panels">
              <UploadPanel kind="video" index="01 —" limits={limits.video} ready={videoReady} onComplete={onComplete} />
              <UploadPanel kind="audio" index="02 —" limits={limits.audio} ready={audioReady} onComplete={onComplete} />
            </div>
          </div>
        </section>
        <div className="container">
          <div className="divider" />
        </div>
        <div className="reveal">
          <HowItWorks />
        </div>
        <div className="reveal">
          <Models />
        </div>
        <History refreshKey={historyKey} notify={notify} />
      </main>
      <Footer health={health} />
      {toast && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </>
  );
}
