import type { Analysis, Health, Kind, Limits, ModelsInfo, Stats } from "./types";

const BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ?? "";

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

const CLIENT_KEY = "truesight.clientId";

/** Anonymous per-browser id so people can see their own recent scans without an account. */
export function getClientId(): string {
  try {
    let id = localStorage.getItem(CLIENT_KEY);
    if (!id || !/^[A-Za-z0-9_-]{8,64}$/.test(id)) {
      id = (crypto.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`).replace(/[^A-Za-z0-9_-]/g, "");
      localStorage.setItem(CLIENT_KEY, id);
    }
    return id;
  } catch {
    return "anonymous-session";
  }
}

async function parseError(res: Response): Promise<ApiError> {
  let message = `Request failed (${res.status})`;
  try {
    const body = await res.json();
    if (typeof body?.detail === "string") message = body.detail;
  } catch {
    if (res.status === 413) message = "File is too large.";
    else if (res.status >= 500) message = "The server is unavailable. Please try again shortly.";
  }
  return new ApiError(message, res.status);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, init);
  } catch {
    throw new ApiError("Can't reach the TrueSight server. Check your connection.", 0);
  }
  if (!res.ok) throw await parseError(res);
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<Health>("/api/health"),
  config: () => request<{ limits: Limits; models: ModelsInfo }>("/api/config"),
  stats: () => request<Stats>("/api/stats"),
  get: (id: string) => request<Analysis>(`/api/analyses/${id}`),
  history: () =>
    request<{ items: Analysis[] }>(`/api/analyses?clientId=${encodeURIComponent(getClientId())}&limit=20`),
  remove: (id: string) =>
    request<{ deleted: boolean }>(`/api/analyses/${id}`, {
      method: "DELETE",
      headers: { "X-Client-Id": getClientId() },
    }),

  /** Upload with progress (fetch can't report upload progress, so use XHR). */
  upload(kind: Kind, file: File, onProgress: (pct: number) => void, signal?: AbortSignal) {
    return new Promise<{ id: string; status: string; position: number | null }>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${BASE}/api/analyze/${kind}`);
      xhr.setRequestHeader("X-Client-Id", getClientId());
      xhr.responseType = "json";
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) onProgress(Math.round((e.loaded / e.total) * 100));
      };
      xhr.onload = () => {
        const body = xhr.response;
        if (xhr.status >= 200 && xhr.status < 300 && body?.id) resolve(body);
        else {
          const msg =
            typeof body?.detail === "string"
              ? body.detail
              : xhr.status === 413
                ? "File is too large."
                : `Upload failed (${xhr.status || "network error"}).`;
          reject(new ApiError(msg, xhr.status));
        }
      };
      xhr.onerror = () => reject(new ApiError("Upload failed. Check your connection and try again.", 0));
      xhr.ontimeout = () => reject(new ApiError("Upload timed out.", 0));
      xhr.onabort = () => reject(new ApiError("Upload cancelled.", -1));
      signal?.addEventListener("abort", () => xhr.abort());
      const form = new FormData();
      form.append("file", file, file.name);
      xhr.send(form);
    });
  },
};
