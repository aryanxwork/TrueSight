"""End-to-end API test against a running server.

    python tests/e2e_api.py [base_url] [sample files...]

Generates edge-case files itself; real samples are optional extra args as kind:label:path
(e.g. video:fake:../benchmarks/data/ffpp/.../Deepfakes/000_003.mp4).
"""
from __future__ import annotations

import sys
import tempfile
import time
import wave
from pathlib import Path

import httpx
import numpy as np

BASE = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].startswith("http") else "http://127.0.0.1:8000"
SAMPLES = [a for a in sys.argv[1:] if not a.startswith("http")]
CLIENT = "e2e-test-client-0001"
TMP = Path(tempfile.mkdtemp(prefix="truesight-e2e-"))
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


def wav(path: Path, seconds: float, tone: bool = True, sr: int = 16000) -> Path:
    t = np.arange(int(seconds * sr)) / sr
    x = (0.3 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 3 * t) > 0)) if tone else np.zeros_like(t)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())
    return path


def upload(kind: str, path: Path, name: str | None = None, ctype: str | None = None) -> httpx.Response:
    with path.open("rb") as fh:
        files = {"file": (name or path.name, fh, ctype or ("audio/wav" if path.suffix == ".wav" else "video/mp4"))}
        return httpx.post(f"{BASE}/api/analyze/{kind}", files=files, headers={"X-Client-Id": CLIENT}, timeout=120)


def wait(job_id: str, timeout: float = 600) -> dict:
    start = time.time()
    stages = set()
    while time.time() - start < timeout:
        r = httpx.get(f"{BASE}/api/analyses/{job_id}", timeout=30).json()
        stages.add(r.get("stage"))
        if r["status"] in {"completed", "failed"}:
            r["_stages"] = stages
            r["_wall"] = time.time() - start
            return r
        time.sleep(1)
    raise TimeoutError(job_id)


def expect_error(name: str, kind: str, path: Path, status: int, contains: str = "", **kw) -> None:
    r = upload(kind, path, **kw)
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    ok = r.status_code == status and contains.lower() in str(body.get("detail", "")).lower()
    check(name, ok, f"-> {r.status_code} {body.get('detail', '')!r}")


def main() -> None:
    h = httpx.get(f"{BASE}/api/health", timeout=10).json()
    check("health ok + models ready", h["models"]["state"] in {"ready", "degraded"}, f"db={h['database']['mode']} models={h['models']['state']}")
    cfg = httpx.get(f"{BASE}/api/config", timeout=10).json()
    check("config exposes limits", cfg["limits"]["video"]["maxBytes"] == 50 * 1024 * 1024, "")

    # ---- validation edge cases ----
    empty = TMP / "empty.mp4"
    empty.write_bytes(b"")
    expect_error("empty file rejected", "video", empty, 422, "empty")
    txt = TMP / "notes.txt"
    txt.write_text("hello")
    expect_error("wrong extension rejected", "video", txt, 415, "unsupported", ctype="text/plain")
    fake_mp4 = TMP / "fake.mp4"
    fake_mp4.write_bytes(b"this is not a video at all" * 100)
    expect_error("garbage bytes named .mp4 rejected", "video", fake_mp4, 422, "couldn't read")
    tone = wav(TMP / "tone.wav", 3)
    expect_error("audio file in video section rejected", "video", tone, 415, "unsupported")
    tone_as_mp4 = TMP / "tone_audio_only.mp4"
    tone_as_mp4.write_bytes(tone.read_bytes())
    expect_error("audio-only stream in video section rejected", "video", tone_as_mp4, 422, "")
    expect_error("too-short audio rejected", "audio", wav(TMP / "short.wav", 0.4), 422, "too short")
    expect_error("too-long audio rejected", "audio", wav(TMP / "long.wav", 302, tone=False), 422, "too long")
    big = TMP / "big.mp3"
    big.write_bytes(np.random.bytes(26 * 1024 * 1024))
    expect_error("oversized audio rejected (413)", "audio", big, 413, "too large", ctype="audio/mpeg")
    r = httpx.post(f"{BASE}/api/analyze/video", timeout=30)
    check("missing file field rejected", r.status_code == 422, r.text[:80])
    r = httpx.post(f"{BASE}/api/analyze/image", files={"file": ("a.png", b"x")}, timeout=30)
    check("unknown kind rejected", r.status_code == 422, str(r.status_code))
    check("unknown id -> 404", httpx.get(f"{BASE}/api/analyses/{'0' * 32}").status_code == 404)
    check("malformed id -> 404", httpx.get(f"{BASE}/api/analyses/../etc").status_code == 404)
    check("unknown api route -> 404 json", httpx.get(f"{BASE}/api/nope").json().get("detail") == "Endpoint not found.")

    # ---- silent audio: accepted, then fails gracefully in the job ----
    r = upload("audio", wav(TMP / "silent.wav", 5, tone=False))
    if r.status_code == 202:
        j = wait(r.json()["id"])
        check("silent audio -> graceful failure", j["status"] == "failed" and "silent" in (j["error"] or ""), j.get("error") or "")
    else:
        check("silent audio accepted for analysis", False, r.text)

    # ---- real samples ----
    for spec in SAMPLES:
        kind, label, p = spec.split(":", 2)
        path = Path(p)
        r = upload(kind, path)
        if r.status_code != 202:
            check(f"{kind} {label} {path.name} accepted", False, r.text)
            continue
        j = wait(r.json()["id"])
        res = j.get("result") or {}
        score = res.get("score")
        ok = j["status"] == "completed" and score is not None
        sigs = {s["key"]: s["score"] for s in res.get("signals", [])}
        check(
            f"{kind} [{label}] {path.name[:40]}",
            ok,
            f"score={score} verdict={res.get('verdict')} conf={res.get('confidence')} signals={sigs} "
            f"timeline={len(res.get('timeline', []))} evidence={len(j.get('evidence') or [])} wall={j['_wall']:.1f}s err={j.get('error')}",
        )

    hist = httpx.get(f"{BASE}/api/analyses", params={"clientId": CLIENT}).json()["items"]
    check("history lists this client's scans", len(hist) >= 1, f"{len(hist)} items")
    check("history hides clientId", all("clientId" not in i for i in hist))
    done = [i for i in hist if i["status"] in {"completed", "failed"}]
    if done:
        d = httpx.delete(f"{BASE}/api/analyses/{done[-1]['id']}", headers={"X-Client-Id": "someone-else-123"})
        check("delete by other client -> 404", d.status_code == 404)
        d = httpx.delete(f"{BASE}/api/analyses/{done[-1]['id']}", headers={"X-Client-Id": CLIENT})
        check("delete by owner works", d.status_code == 200)
    s = httpx.get(f"{BASE}/api/stats").json()
    check("stats endpoint", "total" in s, str(s))

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
