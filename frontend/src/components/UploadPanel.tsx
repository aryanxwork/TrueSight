import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "../lib/api";
import { bytes, duration, validateFile } from "../lib/format";
import type { Analysis, Kind, KindLimits } from "../lib/types";
import { AlertIcon, AudioIcon, CheckIcon, RefreshIcon, UploadIcon, VideoIcon, XIcon } from "./Icons";
import ResultView from "./ResultView";
import Waveform from "./Waveform";

type Phase =
  | { name: "idle" }
  | { name: "checking"; file: File }
  | { name: "ready"; file: File; duration: number | null }
  | { name: "uploading"; file: File; duration: number | null; pct: number }
  | { name: "analysing"; file: File; duration: number | null; job: Analysis | null; id: string }
  | { name: "done"; file: File; duration: number | null; job: Analysis };

const STEPS: Record<Kind, { label: string; at: number }[]> = {
  video: [
    { label: "Upload & validate", at: 0 },
    { label: "Extract frames", at: 8 },
    { label: "Locate & align faces", at: 20 },
    { label: "Face-forgery model", at: 32 },
    { label: "AI-generation model", at: 50 },
    { label: "Soundtrack voice model", at: 68 },
    { label: "Fuse signals", at: 94 },
  ],
  audio: [
    { label: "Upload & validate", at: 0 },
    { label: "Decode to 16 kHz mono", at: 10 },
    { label: "Voice-clone model", at: 20 },
    { label: "Score segments", at: 95 },
  ],
};

interface Props {
  kind: Kind;
  index: string;
  limits: KindLimits;
  ready: boolean;
  onComplete: () => void;
}

export default function UploadPanel({ kind, index, limits, ready, onComplete }: Props) {
  const [phase, setPhase] = useState<Phase>({ name: "idle" });
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [playback, setPlayback] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  const abort = useRef<AbortController | null>(null);
  const Icon = kind === "video" ? VideoIcon : AudioIcon;
  const file = phase.name === "idle" ? null : phase.file;

  // Object URL for preview, revoked on change.
  useEffect(() => {
    if (!file) return setPreviewUrl(null);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  // Poll the job while analysing.
  useEffect(() => {
    if (phase.name !== "analysing") return;
    let stop = false;
    let failures = 0;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const job = await api.get(phase.id);
        failures = 0;
        if (stop) return;
        if (job.status === "completed" && job.result) {
          setPhase({ name: "done", file: phase.file, duration: phase.duration, job });
          onComplete();
          return;
        }
        if (job.status === "failed") {
          setError(job.error || "Analysis failed.");
          setPhase({ name: "ready", file: phase.file, duration: phase.duration });
          onComplete();
          return;
        }
        setPhase((p) => (p.name === "analysing" ? { ...p, job } : p));
      } catch (e) {
        failures += 1;
        if (failures >= 8) {
          setError(e instanceof ApiError ? e.message : "Lost connection to the server.");
          setPhase({ name: "ready", file: phase.file, duration: phase.duration });
          return;
        }
      }
      timer = setTimeout(poll, failures ? 2500 : 900);
    };
    poll();
    return () => {
      stop = true;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase.name === "analysing" ? phase.id : null]);

  const pick = useCallback(
    async (f: File | undefined | null) => {
      if (!f) return;
      setError(null);
      setPhase({ name: "checking", file: f });
      const { error: err, duration: d } = await validateFile(f, kind, limits);
      if (err) {
        setError(err);
        setPhase({ name: "idle" });
        return;
      }
      setPhase({ name: "ready", file: f, duration: d });
    },
    [kind, limits],
  );

  const start = async () => {
    if (phase.name !== "ready") return;
    setError(null);
    const { file: f, duration: d } = phase;
    abort.current = new AbortController();
    setPhase({ name: "uploading", file: f, duration: d, pct: 0 });
    try {
      const res = await api.upload(kind, f, (p) => setPhase((s) => (s.name === "uploading" ? { ...s, pct: p } : s)), abort.current.signal);
      setPhase({ name: "analysing", file: f, duration: d, job: null, id: res.id });
    } catch (e) {
      if (e instanceof ApiError && e.status === -1) setPhase({ name: "ready", file: f, duration: d });
      else {
        setError(e instanceof Error ? e.message : "Upload failed.");
        setPhase({ name: "ready", file: f, duration: d });
      }
    }
  };

  const reset = () => {
    abort.current?.abort();
    setError(null);
    setPhase({ name: "idle" });
    if (input.current) input.current.value = "";
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    if (phase.name === "uploading" || phase.name === "analysing") return;
    const files = e.dataTransfer.files;
    if (files.length > 1) {
      setError("Please drop one file at a time.");
      return;
    }
    pick(files[0]);
  };

  const busy = phase.name === "uploading" || phase.name === "analysing";
  const progress =
    phase.name === "uploading" ? phase.pct * 0.15 : phase.name === "analysing" ? 15 + (phase.job?.progress ?? 0) * 0.85 : 0;
  const stage =
    phase.name === "uploading"
      ? `Uploading · ${phase.pct}%`
      : phase.name === "analysing"
        ? phase.job?.status === "queued" && phase.job.position
          ? `Queued · ${phase.job.position} ahead of you`
          : phase.job?.stage || "Starting analysis"
        : "";
  const jobPct = phase.name === "analysing" ? (phase.job?.progress ?? 0) : -1;
  const accept = limits.extensions.join(",") + (kind === "video" ? ",video/*" : ",audio/*");

  return (
    <section
      className={`panel ${file ? "is-active" : ""}`}
      id={`scan-${kind}`}
      aria-labelledby={`${kind}-title`}
      onDragOver={(e) => {
        e.preventDefault();
        if (!busy) setDragging(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node)) setDragging(false);
      }}
      onDrop={onDrop}
    >
      <div className="panel-grid">
        <div className="panel-info">
          <span className="panel-index">{index}</span>
          <h3 id={`${kind}-title`}>{kind === "video" ? "Video" : "Audio"}</h3>
          <p>
            {kind === "video"
              ? "Face-swaps, lip-syncs and fully AI-generated clips. We check every face, the frames themselves, and the soundtrack."
              : "Cloned voices and text-to-speech. Each segment of speech is scored so you can see exactly where it slips."}
          </p>
          <ul className="spec-list">
            <li>
              <span>Formats</span>
              <span>{limits.extensions.map((e) => e.slice(1).toUpperCase()).slice(0, 6).join(" · ")}</span>
            </li>
            <li>
              <span>Max size</span>
              <span>{bytes(limits.maxBytes)}</span>
            </li>
            <li>
              <span>Max length</span>
              <span>{duration(limits.maxSeconds)}</span>
            </li>
            <li>
              <span>Storage</span>
              <span>Deleted after scan</span>
            </li>
          </ul>
        </div>

        <div className="panel-body">
          <input
            ref={input}
            type="file"
            accept={accept}
            hidden
            onChange={(e) => pick(e.target.files?.[0])}
            aria-label={`Choose a ${kind} file`}
          />

          {(phase.name === "idle" || phase.name === "checking") && (
            <div
              className={`dropzone ${dragging ? "dragging" : ""} ${error ? "invalid" : ""}`}
              role="button"
              tabIndex={0}
              onClick={() => input.current?.click()}
              onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), input.current?.click())}
            >
              <div>
                <div className="dz-icon">{phase.name === "checking" ? <span className="dot pulse" /> : <UploadIcon size={24} />}</div>
                <div className="dz-title">
                  {phase.name === "checking" ? (
                    "Checking file…"
                  ) : (
                    <>
                      Drop a {kind} file or <u>browse</u>
                    </>
                  )}
                </div>
                <div className="dz-hint">
                  up to {bytes(limits.maxBytes)} · {duration(limits.maxSeconds)} max
                </div>
              </div>
            </div>
          )}

          {file && phase.name !== "idle" && phase.name !== "checking" && phase.name !== "done" && (
            <div className="file-card">
              {kind === "video" ? (
                <div className="media-frame">
                  {previewUrl && (
                    <video src={previewUrl} controls={!busy} muted playsInline preload="metadata" />
                  )}
                  {busy && <div className="scanline" />}
                </div>
              ) : (
                <div className="media-frame audio">
                  <Waveform file={file} progress={playback} />
                  {previewUrl && (
                    <audio
                      src={previewUrl}
                      controls
                      preload="metadata"
                      onTimeUpdate={(e) => {
                        const a = e.currentTarget;
                        setPlayback(a.duration ? a.currentTime / a.duration : 0);
                      }}
                    />
                  )}
                  {busy && <div className="scanline" />}
                </div>
              )}

              <div className="file-meta">
                <div>
                  <div className="eyebrow" style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <Icon size={13} /> selected {kind}
                  </div>
                  <div className="file-name" title={file.name}>
                    {file.name}
                  </div>
                </div>
                <div className="meta-grid">
                  <div className="meta-cell">
                    <div className="k">Size</div>
                    <div className="v">{bytes(file.size)}</div>
                  </div>
                  <div className="meta-cell">
                    <div className="k">Length</div>
                    <div className="v">{duration(phase.duration)}</div>
                  </div>
                </div>

                {busy ? (
                  <div className="progress" aria-live="polite">
                    <div className="progress-top">
                      <b>{stage}</b>
                      <span>{Math.round(progress)}%</span>
                    </div>
                    <div className={`progress-track ${phase.name === "analysing" && !phase.job ? "indeterminate" : ""}`}>
                      <div className="progress-fill" style={{ width: `${progress}%` }} />
                    </div>
                    <ul className="steps">
                      {STEPS[kind].map((s, i) => {
                        const next = STEPS[kind][i + 1]?.at ?? 101;
                        const state =
                          i === 0
                            ? phase.name === "uploading"
                              ? "current"
                              : "done"
                            : jobPct >= next
                              ? "done"
                              : jobPct >= s.at
                                ? "current"
                                : "";
                        return (
                          <li key={s.label} className={state}>
                            <span className="tick">{state === "done" && <CheckIcon size={9} />}</span>
                            {s.label}
                          </li>
                        );
                      })}
                    </ul>
                  </div>
                ) : null}

                <div className="actions">
                  {phase.name === "ready" && (
                    <button className="btn btn-primary" onClick={start} disabled={!ready}>
                      {ready ? `Analyse ${kind}` : "Models warming up…"}
                    </button>
                  )}
                  {phase.name === "uploading" ? (
                    <button className="btn btn-ghost" onClick={reset}>
                      <XIcon size={14} /> Cancel
                    </button>
                  ) : phase.name === "ready" ? (
                    <button className="btn btn-ghost" onClick={reset}>
                      Choose another
                    </button>
                  ) : null}
                </div>
              </div>
            </div>
          )}

          {phase.name === "done" && (
            <>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, marginBottom: 16, flexWrap: "wrap" }}>
                <div style={{ minWidth: 0 }}>
                  <div className="eyebrow">result</div>
                  <div className="file-name" title={phase.file.name}>
                    {phase.file.name}
                  </div>
                </div>
                <button className="btn btn-ghost btn-sm" onClick={reset}>
                  <RefreshIcon /> Scan another {kind}
                </button>
              </div>
              <ResultView analysis={phase.job} />
            </>
          )}

          {error && (
            <div className="alert alert-error" role="alert">
              <AlertIcon />
              <span>{error}</span>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
