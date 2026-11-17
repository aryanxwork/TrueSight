"""Persistence layer.

MongoDB Atlas is the system of record. If MONGODB_URI is missing or the cluster
is unreachable, the API keeps working with an in-memory store so uploads never
fail because of the database; `/api/health` reports which mode is active.
"""
from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any

from .config import settings

log = logging.getLogger("truesight.db")

FLAG_THRESHOLD = 0.6
_PUBLIC_FIELDS = {
    "_id": 1, "kind": 1, "status": 1, "stage": 1, "progress": 1, "file": 1, "result": 1,
    "error": 1, "createdAt": 1, "completedAt": 1, "processingMs": 1,
}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class MemoryStore:
    """Bounded in-memory fallback with the same interface as the Mongo store."""

    def __init__(self, capacity: int = 1000) -> None:
        self._docs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._capacity = capacity

    async def insert(self, doc: dict[str, Any]) -> None:
        self._docs[doc["_id"]] = dict(doc)
        while len(self._docs) > self._capacity:
            self._docs.popitem(last=False)

    async def update(self, job_id: str, fields: dict[str, Any]) -> None:
        if job_id in self._docs:
            self._docs[job_id].update(fields)

    async def get(self, job_id: str) -> dict[str, Any] | None:
        doc = self._docs.get(job_id)
        return dict(doc) if doc else None

    async def list_for_client(self, client_id: str, limit: int) -> list[dict[str, Any]]:
        docs = [d for d in reversed(self._docs.values()) if d.get("clientId") == client_id]
        return [dict(d) for d in docs[:limit]]

    async def delete_for_client(self, job_id: str, client_id: str) -> bool:
        doc = self._docs.get(job_id)
        if doc and doc.get("clientId") == client_id:
            del self._docs[job_id]
            return True
        return False

    async def stats(self) -> dict[str, Any]:
        done = [d for d in self._docs.values() if d.get("status") == "completed"]
        return _summarise(done)


class MongoStore:
    def __init__(self, uri: str, db_name: str) -> None:
        from pymongo import AsyncMongoClient

        self._client = AsyncMongoClient(
            uri,
            serverSelectionTimeoutMS=8000,
            connectTimeoutMS=8000,
            appname="truesight",
            tz_aware=True,
        )
        self._col = self._client[db_name]["analyses"]

    async def connect(self) -> None:
        await self._client.admin.command("ping")
        await self._col.create_index([("clientId", 1), ("createdAt", -1)])
        await self._col.create_index([("status", 1)])
        if settings.result_ttl_days > 0:
            await self._col.create_index("expiresAt", expireAfterSeconds=0)

    async def close(self) -> None:
        await self._client.close()

    async def insert(self, doc: dict[str, Any]) -> None:
        await self._col.insert_one(doc)

    async def update(self, job_id: str, fields: dict[str, Any]) -> None:
        await self._col.update_one({"_id": job_id}, {"$set": fields})

    async def get(self, job_id: str) -> dict[str, Any] | None:
        return await self._col.find_one({"_id": job_id})

    async def list_for_client(self, client_id: str, limit: int) -> list[dict[str, Any]]:
        cursor = self._col.find({"clientId": client_id}, _PUBLIC_FIELDS).sort("createdAt", -1).limit(limit)
        return await cursor.to_list(length=limit)

    async def delete_for_client(self, job_id: str, client_id: str) -> bool:
        res = await self._col.delete_one({"_id": job_id, "clientId": client_id})
        return res.deleted_count == 1

    async def stats(self) -> dict[str, Any]:
        pipeline = [
            {"$match": {"status": "completed"}},
            {
                "$group": {
                    "_id": None,
                    "total": {"$sum": 1},
                    "videos": {"$sum": {"$cond": [{"$eq": ["$kind", "video"]}, 1, 0]}},
                    "audios": {"$sum": {"$cond": [{"$eq": ["$kind", "audio"]}, 1, 0]}},
                    "flagged": {"$sum": {"$cond": [{"$gte": ["$result.score", FLAG_THRESHOLD]}, 1, 0]}},
                    "avgMs": {"$avg": "$processingMs"},
                }
            },
        ]
        cursor = await self._col.aggregate(pipeline)  # AsyncCollection.aggregate is a coroutine
        rows = await cursor.to_list(length=1)
        if not rows:
            return _summarise([])
        r = rows[0]
        return {
            "total": r["total"], "videos": r["videos"], "audios": r["audios"],
            "flagged": r["flagged"], "avgProcessingMs": int(r["avgMs"] or 0),
        }


def _summarise(done: list[dict[str, Any]]) -> dict[str, Any]:
    times = [d.get("processingMs") or 0 for d in done]
    return {
        "total": len(done),
        "videos": sum(1 for d in done if d.get("kind") == "video"),
        "audios": sum(1 for d in done if d.get("kind") == "audio"),
        "flagged": sum(1 for d in done if (d.get("result") or {}).get("score", 0) >= FLAG_THRESHOLD),
        "avgProcessingMs": int(sum(times) / len(times)) if times else 0,
    }


class Database:
    """Facade that routes to Mongo when healthy and falls back to memory otherwise."""

    def __init__(self) -> None:
        self.memory = MemoryStore()
        self.mongo: MongoStore | None = None
        self.mode = "memory"
        self.error: str | None = None

    async def connect(self) -> None:
        if not settings.mongodb_uri:
            self.error = "MONGODB_URI not set"
            log.warning("MONGODB_URI is not set - using in-memory storage (results are not persisted).")
            return
        try:
            store = MongoStore(settings.mongodb_uri, settings.mongodb_db)
            await asyncio.wait_for(store.connect(), timeout=15)
            self.mongo, self.mode, self.error = store, "mongodb", None
            log.info("Connected to MongoDB (db=%s).", settings.mongodb_db)
        except Exception as exc:  # noqa: BLE001 - any failure falls back to memory
            self.error = f"{type(exc).__name__}: {exc}"[:300]
            log.error("MongoDB connection failed, falling back to memory: %s", self.error)

    async def close(self) -> None:
        if self.mongo:
            await self.mongo.close()

    @staticmethod
    def new_expiry() -> datetime | None:
        if settings.result_ttl_days <= 0:
            return None
        return utcnow() + timedelta(days=settings.result_ttl_days)

    async def _try(self, op: str, coro, default=None):
        try:
            return await coro
        except Exception as exc:  # noqa: BLE001
            log.error("MongoDB %s failed: %s", op, exc)
            return default

    async def insert(self, doc: dict[str, Any]) -> None:
        await self.memory.insert(doc)
        if self.mongo:
            await self._try("insert", self.mongo.insert(dict(doc)))

    async def update(self, job_id: str, fields: dict[str, Any]) -> None:
        await self.memory.update(job_id, fields)
        if self.mongo:
            await self._try("update", self.mongo.update(job_id, fields))

    async def get(self, job_id: str) -> dict[str, Any] | None:
        doc = await self.memory.get(job_id)
        if doc is None and self.mongo:
            doc = await self._try("get", self.mongo.get(job_id))
        return doc

    async def list_for_client(self, client_id: str, limit: int = 20) -> list[dict[str, Any]]:
        if self.mongo:
            docs = await self._try("list", self.mongo.list_for_client(client_id, limit))
            if docs is not None:
                return docs
        return await self.memory.list_for_client(client_id, limit)

    async def delete_for_client(self, job_id: str, client_id: str) -> bool:
        deleted = await self.memory.delete_for_client(job_id, client_id)
        if self.mongo:
            deleted = bool(await self._try("delete", self.mongo.delete_for_client(job_id, client_id), False)) or deleted
        return deleted

    async def stats(self) -> dict[str, Any]:
        if self.mongo:
            s = await self._try("stats", self.mongo.stats())
            if s is not None:
                return s
        return await self.memory.stats()


db = Database()
