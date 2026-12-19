from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Query, status

from app.config import ShardSettings, load_shard_settings
from app.models import InternalItemRecord, InternalItemWrite, InternalQueryItem
from app.storage import ItemAlreadyExistsError, ItemNotFoundError, SQLiteStorage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("shard")


async def _register_with_coordinator(settings: ShardSettings) -> None:
    endpoint = f"{settings.coordinator_url}/shards/register"
    payload = {"shard_id": settings.shard_id, "url": settings.advertise_url}
    async with httpx.AsyncClient(timeout=5.0) as client:
        for attempt in range(1, settings.register_max_attempts + 1):
            try:
                resp = await client.post(endpoint, json=payload)
                if resp.status_code < 300:
                    logger.info(
                        "Shard %s registered at %s (attempt %d)",
                        settings.shard_id,
                        endpoint,
                        attempt,
                    )
                    return
                logger.warning(
                    "Registration attempt %d for shard %s returned HTTP %d",
                    attempt,
                    settings.shard_id,
                    resp.status_code,
                )
            except httpx.HTTPError as exc:
                logger.warning(
                    "Registration attempt %d for shard %s failed: %s",
                    attempt,
                    settings.shard_id,
                    exc,
                )
            await asyncio.sleep(settings.register_retry_seconds)
    logger.error(
        "Shard %s failed to register after %d attempts",
        settings.shard_id,
        settings.register_max_attempts,
    )


def create_shard_app(settings: ShardSettings | None = None) -> FastAPI:
    cfg = settings or load_shard_settings()
    storage = SQLiteStorage(cfg.db_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(_register_with_coordinator(cfg))
        try:
            yield
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            storage.close()

    app = FastAPI(
        title=f"KV Shard Node ({cfg.shard_id})",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.storage = storage

    @app.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok", "shard_id": cfg.shard_id}

    @app.post(
        "/internal/items",
        response_model=InternalItemRecord,
        status_code=status.HTTP_201_CREATED,
        tags=["internal"],
    )
    def create_item(item: InternalItemWrite) -> InternalItemRecord:
        try:
            storage.create_item(item.table_name, item.partition_key, item.sort_key, item.value)
        except ItemAlreadyExistsError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        return InternalItemRecord(**item.model_dump())

    @app.get("/internal/items", response_model=InternalItemRecord, tags=["internal"])
    def read_item(
        table_name: str = Query(..., min_length=1),
        partition_key: str = Query(..., min_length=1),
        sort_key: str = Query(default=""),
    ) -> InternalItemRecord:
        try:
            value = storage.get_item(table_name, partition_key, sort_key)
        except ItemNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return InternalItemRecord(
            table_name=table_name,
            partition_key=partition_key,
            sort_key=sort_key,
            value=value,
        )

    @app.put("/internal/items", response_model=InternalItemRecord, tags=["internal"])
    def update_item(item: InternalItemWrite) -> InternalItemRecord:
        try:
            storage.update_item(item.table_name, item.partition_key, item.sort_key, item.value)
        except ItemNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return InternalItemRecord(**item.model_dump())

    @app.get("/internal/items/exists", tags=["internal"])
    def exists_item(
        table_name: str = Query(..., min_length=1),
        partition_key: str = Query(..., min_length=1),
        sort_key: str = Query(default=""),
    ) -> dict[str, bool]:
        return {"exists": storage.exists_item(table_name, partition_key, sort_key)}

    @app.get("/internal/items/query", response_model=list[InternalQueryItem], tags=["internal"])
    def query_partition(
        table_name: str = Query(..., min_length=1),
        partition_key: str = Query(..., min_length=1),
    ) -> list[InternalQueryItem]:
        rows = storage.query_partition(table_name, partition_key)
        return [InternalQueryItem(sort_key=sk, value=val) for sk, val in rows]

    @app.delete("/internal/items", tags=["internal"])
    def delete_item(
        table_name: str = Query(..., min_length=1),
        partition_key: str = Query(..., min_length=1),
        sort_key: str = Query(default=""),
    ) -> dict[str, bool]:
        try:
            storage.delete_item(table_name, partition_key, sort_key)
        except ItemNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return {"deleted": True}

    return app