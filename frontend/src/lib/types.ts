export type Kind = "video" | "audio";
export type Status = "queued" | "processing" | "completed" | "failed";
export type Verdict = "likely_real" | "inconclusive" | "likely_fake";

export interface KindLimits {
  maxBytes: number;
  maxSeconds: number;
  minSeconds: number;
  extensions: string[];
}

export interface Limits {
  video: KindLimits;
  audio: KindLimits;
}

export interface ModelStatus {
  id: string;
  role: string;
  state: "loading" | "ready" | "error";
  error?: string;
}

export interface ModelsInfo {
  state: "idle" | "loading" | "ready" | "degraded" | "error";
  loadedInSeconds: number | null;
  videoReady: boolean;
  audioReady: boolean;
  models: ModelStatus[];
}

export interface Health {
  status: string;
  database: { mode: "mongodb" | "memory"; error: string | null };
  models: ModelsInfo;
  queue: number;
}

export interface Stats {
  total: number;
  videos: number;
  audios: number;
  flagged: number;
  avgProcessingMs: number;
}

export interface Signal {
  key: "face" | "frame" | "audio";
  label: string;
  score: number | null;
  weight: number;
  status: "ok" | "skipped";
  detail: string;
  models: { model: string; score: number }[];
}

export interface TimelinePoint {
  t: number;
  end?: number;
  score: number;
  face?: number;
  frame?: number;
  audio?: number;
}

export interface Evidence {
  t: number;
  score: number;
  kind: "face" | "frame";
  image: string;
}

export interface AnalysisResult {
  score: number;
  verdict: Verdict;
  confidence: "low" | "medium" | "high";
  signals: Signal[];
  timeline: TimelinePoint[];
  notes: string[];
  framesAnalysed?: number;
}

export interface FileMeta {
  name: string;
  sizeBytes: number;
  mime: string | null;
  duration: number;
  has_video: boolean;
  has_audio: boolean;
  width: number | null;
  height: number | null;
  fps: number | null;
}

export interface Analysis {
  id: string;
  kind: Kind;
  status: Status;
  stage: string;
  progress: number;
  position?: number | null;
  file: FileMeta;
  result: AnalysisResult | null;
  error: string | null;
  createdAt: string;
  completedAt: string | null;
  processingMs: number | null;
  evidence?: Evidence[];
}
