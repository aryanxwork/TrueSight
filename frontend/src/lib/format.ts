import type { Kind, KindLimits, Verdict } from "./types";

export const pct = (x: number | null | undefined) => (x == null ? "—" : `${Math.round(x * 100)}%`);

export function bytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

export function duration(s: number | null | undefined): string {
  if (s == null || !isFinite(s)) return "—";
  const m = Math.floor(s / 60);
  const sec = Math.round(s % 60);
  return m ? `${m}:${String(sec).padStart(2, "0")}` : `${s < 10 ? s.toFixed(1) : Math.round(s)}s`;
}

export function timeAgo(iso: string): string {
  const diff = (Date.now() - new Date(iso).getTime()) / 1000;
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return `${Math.floor(diff / 86400)}d ago`;
}

export const VERDICT: Record<Verdict, { label: string; tone: "real" | "warn" | "fake"; blurb: string }> = {
  likely_real: {
    label: "Likely authentic",
    tone: "real",
    blurb: "None of the detectors found strong signs of manipulation.",
  },
  inconclusive: {
    label: "Inconclusive",
    tone: "warn",
    blurb: "Some signals are suspicious. Verify the source before trusting this clip.",
  },
  likely_fake: {
    label: "Likely deepfake",
    tone: "fake",
    blurb: "The forensic signals point to synthetic or manipulated media. Verify it before you trust or share it.",
  },
};

export function toneFor(score: number): "real" | "warn" | "fake" {
  return score >= 0.65 ? "fake" : score >= 0.35 ? "warn" : "real";
}

/** Fallback limits that mirror the backend defaults (used until /api/config loads). */
export const DEFAULT_LIMITS: Record<Kind, KindLimits> = {
  video: { maxBytes: 50 * 1024 * 1024, maxSeconds: 120, minSeconds: 1, extensions: [".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"] },
  audio: {
    maxBytes: 25 * 1024 * 1024,
    maxSeconds: 300,
    minSeconds: 1,
    extensions: [".aac", ".flac", ".m4a", ".mp3", ".oga", ".ogg", ".opus", ".wav", ".weba", ".webm"],
  },
};

/** Read duration in the browser. Resolves null when the browser can't decode the format (server still validates). */
export function readDuration(file: File, kind: Kind): Promise<number | null> {
  return new Promise((resolve) => {
    const el = document.createElement(kind === "video" ? "video" : "audio");
    const url = URL.createObjectURL(file);
    const done = (v: number | null) => {
      clearTimeout(timer);
      URL.revokeObjectURL(url);
      el.removeAttribute("src");
      resolve(v);
    };
    const timer = setTimeout(() => done(null), 6000);
    el.preload = "metadata";
    el.onloadedmetadata = () => {
      if (isFinite(el.duration) && el.duration > 0) return done(el.duration);
      // Some WebM files report Infinity until seeked.
      el.ontimeupdate = () => {
        el.ontimeupdate = null;
        done(isFinite(el.duration) ? el.duration : null);
      };
      try {
        el.currentTime = 1e7;
      } catch {
        done(null);
      }
    };
    el.onerror = () => done(null);
    el.src = url;
  });
}

const MIME_OK: Record<Kind, RegExp> = {
  video: /^(video\/|application\/octet-stream$|$)/,
  audio: /^(audio\/|video\/webm$|video\/ogg$|application\/ogg$|application\/octet-stream$|$)/,
};

/** Client-side validation. Returns an error message or null. */
export async function validateFile(file: File, kind: Kind, limits: KindLimits): Promise<{ error: string | null; duration: number | null }> {
  const ext = file.name.includes(".") ? `.${file.name.split(".").pop()!.toLowerCase()}` : "";
  const list = limits.extensions.map((e) => e.replace(".", "").toUpperCase()).join(", ");
  if (!limits.extensions.includes(ext)) return { error: `Unsupported format "${ext || "none"}". Use ${list}.`, duration: null };
  if (!MIME_OK[kind].test(file.type)) {
    const other = kind === "video" ? "Audio" : "Video";
    return { error: `This looks like a ${file.type.split("/")[0]} file. Try the ${other} section.`, duration: null };
  }
  if (file.size === 0) return { error: "This file is empty.", duration: null };
  if (file.size > limits.maxBytes) return { error: `File is ${bytes(file.size)}. The maximum is ${bytes(limits.maxBytes)}.`, duration: null };
  const d = await readDuration(file, kind);
  if (d != null) {
    if (d < limits.minSeconds) return { error: `Clip is too short (${duration(d)}). Minimum is ${limits.minSeconds}s.`, duration: d };
    if (d > limits.maxSeconds + 0.5)
      return { error: `Clip is ${duration(d)} long. The maximum is ${duration(limits.maxSeconds)}.`, duration: d };
  }
  return { error: null, duration: d };
}
