"""Background job runner. Inference is CPU-bound, so jobs run one at a time on a
dedicated worker thread while the event loop keeps serving requests."""
from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .db import db, utcnow
from .media import MediaError, MediaInfo
from .pipeline import AnalysisError, run_analysis

log = logging.getLogger("truesight.jobs")


class JobManager:
    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis")
        self._tasks: set[asyncio.Task] = set()
        self.pending: list[str] = []  # queued + running, in order
        self.live: dict[str, dict[str, Any]] = {}
        self.evidence: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

    @property
    def queue_length(self) -> int:
        return len(self.pending)

    def position(self, job_id: str) -> int | None:
        try:
            return self.pending.index(job_id)
        except ValueError:
            return None

    def submit(self, job_id: str, kind: str, path: Path, info: MediaInfo) -> None:
        self.pending.append(job_id)
        self.live[job_id] = {"status": "queued", "stage": "Waiting in queue", "progress": 0}
        task = asyncio.create_task(self._run(job_id, kind, path, info))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _run(self, job_id: str, kind: str, path: Path, info: MediaInfo) -> None:
        loop = asyncio.get_running_loop()
        started = False

        def progress(stage: str, pct: int) -> None:
            self.live[job_id] = {"status": "processing", "stage": stage, "progress": max(0, min(100, pct))}

        def work():
            nonlocal started
            started = True
            # The worker thread picks jobs in submission order.
            progress("Starting analysis", 2)
            return run_analysis(kind, path, info, progress)

        try:
            fut = loop.run_in_executor(self._executor, work)
            # Mark as processing once the worker actually starts.
            while not fut.done():
                await asyncio.wait({fut}, timeout=0.5)
                if started and self.live.get(job_id, {}).get("status") == "processing":
                    await db.update(job_id, {"status": "processing", "updatedAt": utcnow()})
                    break
            result, evidence, elapsed_ms = await fut
            self.evidence[job_id] = evidence
            while len(self.evidence) > 200:
                self.evidence.popitem(last=False)
            await db.update(job_id, {
                "status": "completed", "stage": "Done", "progress": 100, "result": result,
                "processingMs": elapsed_ms, "completedAt": utcnow(), "updatedAt": utcnow(),
            })
            log.info("Job %s (%s) done in %dms - score %.3f", job_id, kind, elapsed_ms, result["score"])
        except (MediaError, AnalysisError) as exc:
            await self._fail(job_id, str(exc))
        except Exception:  # noqa: BLE001
            log.exception("Job %s crashed", job_id)
            await self._fail(job_id, "Something went wrong while analysing this file. Please try a different file.")
        finally:
            self.live.pop(job_id, None)
            if job_id in self.pending:
                self.pending.remove(job_id)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                log.warning("Could not delete temp file %s", path)

    async def _fail(self, job_id: str, message: str) -> None:
        await db.update(job_id, {
            "status": "failed", "error": message, "stage": "Failed", "updatedAt": utcnow(), "completedAt": utcnow(),
        })

    async def shutdown(self) -> None:
        for t in list(self._tasks):
            t.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)


jobs = JobManager()
