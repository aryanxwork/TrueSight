import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "../lib/api";
import { duration, pct, timeAgo, toneFor, VERDICT } from "../lib/format";
import type { Analysis } from "../lib/types";
import { AudioIcon, RefreshIcon, TrashIcon, VideoIcon, XIcon } from "./Icons";
import ResultView from "./ResultView";

export default function History({ refreshKey, notify }: { refreshKey: number; notify: (msg: string) => void }) {
  const [items, setItems] = useState<Analysis[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<Analysis | null>(null);

  const load = useCallback(async () => {
    try {
      setError(null);
      const res = await api.history();
      setItems(res.items);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Couldn't load history.");
      setItems((prev) => prev ?? []);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load, refreshKey]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(null);
    document.addEventListener("keydown", onKey);
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = "";
    };
  }, [open]);

  const view = async (a: Analysis) => {
    if (a.status !== "completed") return;
    try {
      setOpen(await api.get(a.id));
    } catch (e) {
      notify(e instanceof ApiError ? e.message : "Couldn't open this result.");
    }
  };

  const remove = async (a: Analysis, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await api.remove(a.id);
      setItems((list) => list?.filter((x) => x.id !== a.id) ?? null);
      notify("Deleted from history");
    } catch (err) {
      notify(err instanceof ApiError ? err.message : "Delete failed.");
    }
  };

  return (
    <section className="section" id="history">
      <div className="container">
        <div className="section-head" style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", maxWidth: "none", gap: 16, flexWrap: "wrap" }}>
          <div style={{ maxWidth: 560 }}>
            <span className="eyebrow">Your history</span>
            <h2>
              Recent <em>scans</em>
            </h2>
            <p>Only visible in this browser. Results expire automatically after 30 days.</p>
          </div>
          <button className="btn btn-ghost btn-sm" onClick={load}>
            <RefreshIcon /> Refresh
          </button>
        </div>

        {error && <div className="alert alert-info" style={{ marginBottom: 14 }}>{error}</div>}

        {items === null ? (
          <div className="history-list">
            {[0, 1, 2].map((i) => (
              <div key={i} className="skeleton" style={{ height: 70 }} />
            ))}
          </div>
        ) : items.length === 0 ? (
          <div className="empty">No scans yet. Results you run will appear here.</div>
        ) : (
          <div className="history-list">
            {items.map((a) => {
              const Icon = a.kind === "video" ? VideoIcon : AudioIcon;
              const score = a.result?.score;
              const tone = score != null ? toneFor(score) : "";
              return (
                <div
                  key={a.id}
                  className="history-item"
                  role="button"
                  tabIndex={0}
                  onClick={() => view(a)}
                  onKeyDown={(e) => e.key === "Enter" && view(a)}
                  aria-label={`${a.file.name}, ${a.status}`}
                >
                  <span className="history-icon">
                    <Icon size={18} />
                  </span>
                  <div style={{ minWidth: 0 }}>
                    <div className="history-name">{a.file.name}</div>
                    <div className="history-sub">
                      {a.kind} · {duration(a.file.duration)} · {timeAgo(a.createdAt)}
                    </div>
                  </div>
                  {a.status === "completed" && a.result ? (
                    <span className={`chip tone-${VERDICT[a.result.verdict].tone}`}>{VERDICT[a.result.verdict].label}</span>
                  ) : (
                    <span className={`chip ${a.status === "failed" ? "tone-fake" : "tone-warn"}`}>{a.status}</span>
                  )}
                  <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    <span className={`history-score tone-${tone}`}>{score != null ? pct(score) : "—"}</span>
                    {a.status !== "queued" && a.status !== "processing" && (
                      <button className="btn-icon" onClick={(e) => remove(a, e)} aria-label={`Delete ${a.file.name}`}>
                        <TrashIcon />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {open && open.result && (
        <div className="modal-backdrop" onClick={() => setOpen(null)}>
          <div className="modal" role="dialog" aria-modal="true" aria-label="Scan result" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <div style={{ minWidth: 0 }}>
                <div className="eyebrow">
                  {open.kind} · {new Date(open.createdAt).toLocaleString()}
                </div>
                <h3>{open.file.name}</h3>
              </div>
              <button className="btn-icon" onClick={() => setOpen(null)} aria-label="Close">
                <XIcon />
              </button>
            </div>
            <ResultView analysis={open} />
          </div>
        </div>
      )}
    </section>
  );
}
