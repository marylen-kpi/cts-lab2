from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Query, Response, status

from app.config import CoordinatorSettings, load_coordinator_settings
from app.hashring import (
    ConsistentHashRouter,
    ModuloRouter,
    NoShardsAvailableError,
    ShardRouter,
)
from app.models import (
    DeleteResponse,
    ExistsResponse,
    InternalItemWrite,
    ItemCreate,
    ItemResponse,
    ItemUpdate,
    QueryItem,
    QueryResponse,
    ShardInfo,
    ShardRegistration,
    TableCreate,
    TableInfo,
)
from app.storage import (
    ItemAlreadyExistsError,
    ItemNotFoundError,
    SQLiteStorage,
    TableAlreadyExistsError,
    TableNotFoundError,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("coordinator")


def _build_router(settings: CoordinatorSettings) -> ShardRouter | None:
    if settings.sharding_mode == "single":
        return None
    if settings.sharding_mode == "modulo":
        return ModuloRouter()
    return ConsistentHashRouter(virtual_nodes=settings.virtual_nodes)


def _normalize_sort_key(table: TableInfo, sort_key: str | None) -> str:
    if table.sort_key_name is not None:
        if sort_key is None or sort_key == "":
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Table '{table.name}' requires sort_key '{table.sort_key_name}'",
            )
        return sort_key
    if sort_key is not None and sort_key != "":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Table '{table.name}' does not define a sort_key",
        )
    return ""


def _public_sort_key(table: TableInfo, raw_sort_key: str) -> str | None:
    return raw_sort_key if table.sort_key_name is not None else None


def _routing_key(table_name: str, partition_key: str) -> str:
    # Shard strictly by partition key so rows sharing a partition stay co-located.
    return f"{table_name}:{partition_key}"


def create_coordinator_app(settings: CoordinatorSettings | None = None) -> FastAPI:
    cfg = settings or load_coordinator_settings()
    storage = SQLiteStorage(cfg.db_path)
    router = _build_router(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.http_client = httpx.AsyncClient(timeout=cfg.http_timeout_seconds)
        logger.info(
            "Coordinator started in mode=%s virtual_nodes=%d",
            cfg.sharding_mode,
            cfg.virtual_nodes if cfg.sharding_mode == "consistent" else 0,
        )
        try:
            yield
        finally:
            await app.state.http_client.aclose()
            storage.close()

    app = FastAPI(
        title="Sharded KV Coordinator API",
        version="1.0.0",
        description="Coordinator supporting table registration, CRUD, composite primary keys, and modulo/consistent sharding.",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.storage = storage
    app.state.router = router
    app.state.http_client = None

    def _get_table_or_404(table_name: str) -> TableInfo:
        try:
            return storage.get_table(table_name)
        except TableNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    def _resolve_shard(table_name: str, partition_key: str) -> tuple[str, str]:
        if router is None:
            return "local", ""
        try:
            return router.get_shard(_routing_key(table_name, partition_key))
        except NoShardsAvailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No shards registered in coordinator",
            ) from exc

    def _http_client() -> httpx.AsyncClient:
        client = app.state.http_client
        if client is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="HTTP client is not initialized",
            )
        return client

    @app.get("/health", tags=["system"])
    def health() -> dict[str, object]:
        shard_count = 1 if router is None else len(router.list_shards())
        return {
            "status": "ok",
            "mode": cfg.sharding_mode,
            "shards_count": shard_count,
        }

    @app.post("/shards/register", response_model=ShardInfo, tags=["shards"])
    def register_shard(payload: ShardRegistration) -> ShardInfo:
        if router is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Shard registration is disabled in single mode",
            )
        info = router.register_shard(payload.shard_id, payload.url)
        logger.info("Registered shard %s -> %s (vnodes=%d)", info.shard_id, info.url, info.virtual_nodes)
        return info

    @app.get("/shards", response_model=list[ShardInfo], tags=["shards"])
    def list_shards() -> list[ShardInfo]:
        if router is None:
            return [ShardInfo(shard_id="local", url="in-process", virtual_nodes=1)]
        return router.list_shards()

    @app.post("/tables", response_model=TableInfo, status_code=status.HTTP_201_CREATED, tags=["tables"])
    def create_table(spec: TableCreate) -> TableInfo:
        try:
            return storage.create_table(spec)
        except TableAlreadyExistsError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    @app.get("/tables", response_model=list[TableInfo], tags=["tables"])
    def list_tables() -> list[TableInfo]:
        return storage.list_tables()

    @app.get("/tables/{table}", response_model=TableInfo, tags=["tables"])
    def get_table(table: str) -> TableInfo:
        return _get_table_or_404(table)

    @app.get("/tables/{table}/items/exists", response_model=ExistsResponse, tags=["items"])
    async def exists_item(
        table: str,
        partition_key: str = Query(..., min_length=1, max_length=256),
        sort_key: str | None = Query(default=None, max_length=256),
    ) -> ExistsResponse:
        table_info = _get_table_or_404(table)
        sk = _normalize_sort_key(table_info, sort_key)
        shard_id, shard_url = _resolve_shard(table, partition_key)

        if router is None:
            found = storage.exists_item(table, partition_key, sk)
            return ExistsResponse(exists=found, shard_id=shard_id)

        try:
            resp = await _http_client().get(
                f"{shard_url}/internal/items/exists",
                params={"table_name": table, "partition_key": partition_key, "sort_key": sk},
            )
            resp.raise_for_status()
            return ExistsResponse(exists=bool(resp.json()["exists"]), shard_id=shard_id)
        except httpx.HTTPError as exc:
            logger.error("Shard %s EXISTS failed: %s", shard_id, exc)
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Shard {shard_id} error") from exc

    @app.head("/tables/{table}/items", tags=["items"])
    async def head_item(
        table: str,
        partition_key: str = Query(..., min_length=1, max_length=256),
        sort_key: str | None = Query(default=None, max_length=256),
    ) -> Response:
        result = await exists_item(table=table, partition_key=partition_key, sort_key=sort_key)
        code = status.HTTP_200_OK if result.exists else status.HTTP_404_NOT_FOUND
        return Response(status_code=code, headers={"X-Shard-Id": result.shard_id})

    @app.get("/tables/{table}/items/query", response_model=QueryResponse, tags=["items"])
    async def query_partition(
        table: str,
        partition_key: str = Query(..., min_length=1, max_length=256),
    ) -> QueryResponse:
        table_info = _get_table_or_404(table)
        shard_id, shard_url = _resolve_shard(table, partition_key)

        if router is None:
            rows = storage.query_partition(table, partition_key)
            return QueryResponse(
                table=table,
                partition_key=partition_key,
                shard_id=shard_id,
                items=[QueryItem(sort_key=_public_sort_key(table_info, r_sk), value=val) for r_sk, val in rows],
            )

        try:
            resp = await _http_client().get(
                f"{shard_url}/internal/items/query",
                params={"table_name": table, "partition_key": partition_key},
            )
            resp.raise_for_status()
            payload = resp.json()
            return QueryResponse(
                table=table,
                partition_key=partition_key,
                shard_id=shard_id,
                items=[
                    QueryItem(
                        sort_key=_public_sort_key(table_info, entry["sort_key"]),
                        value=entry["value"],
                    )
                    for entry in payload
                ],
            )
        except httpx.HTTPError as exc:
            logger.error("Shard %s QUERY failed: %s", shard_id, exc)
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Shard {shard_id} error") from exc

    @app.post(
        "/tables/{table}/items",
        response_model=ItemResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["items"],
    )
    async def create_item(table: str, item: ItemCreate) -> ItemResponse:
        table_info = _get_table_or_404(table)
        sk = _normalize_sort_key(table_info, item.sort_key)
        shard_id, shard_url = _resolve_shard(table, item.partition_key)

        if router is None:
            try:
                storage.create_item(table, item.partition_key, sk, item.value)
            except ItemAlreadyExistsError as exc:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
            return ItemResponse(
                table=table,
                partition_key=item.partition_key,
                sort_key=_public_sort_key(table_info, sk),
                value=item.value,
                shard_id=shard_id,
            )

        body = InternalItemWrite(
            table_name=table,
            partition_key=item.partition_key,
            sort_key=sk,
            value=item.value,
        )
        try:
            resp = await _http_client().post(f"{shard_url}/internal/items", json=body.model_dump())
        except httpx.HTTPError as exc:
            logger.error("Shard %s CREATE failed: %s", shard_id, exc)
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Shard {shard_id} error") from exc

        if resp.status_code == status.HTTP_409_CONFLICT:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Item already exists")
        if resp.status_code >= 400:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Shard {shard_id} returned {resp.status_code}")

        return ItemResponse(
            table=table,
            partition_key=item.partition_key,
            sort_key=_public_sort_key(table_info, sk),
            value=item.value,
            shard_id=shard_id,
        )

    @app.get("/tables/{table}/items", response_model=ItemResponse, tags=["items"])
    async def read_item(
        table: str,
        partition_key: str = Query(..., min_length=1, max_length=256),
        sort_key: str | None = Query(default=None, max_length=256),
    ) -> ItemResponse:
        table_info = _get_table_or_404(table)
        sk = _normalize_sort_key(table_info, sort_key)
        shard_id, shard_url = _resolve_shard(table, partition_key)

        if router is None:
            try:
                value = storage.get_item(table, partition_key, sk)
            except ItemNotFoundError as exc:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
            return ItemResponse(
                table=table,
                partition_key=partition_key,
                sort_key=_public_sort_key(table_info, sk),
                value=value,
                shard_id=shard_id,
            )

        try:
            resp = await _http_client().get(
                f"{shard_url}/internal/items",
                params={"table_name": table, "partition_key": partition_key, "sort_key": sk},
            )
        except httpx.HTTPError as exc:
            logger.error("Shard %s READ failed: %s", shard_id, exc)
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Shard {shard_id} error") from exc

        if resp.status_code == status.HTTP_404_NOT_FOUND:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Item not found")
        if resp.status_code >= 400:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Shard {shard_id} returned {resp.status_code}")

        return ItemResponse(
            table=table,
            partition_key=partition_key,
            sort_key=_public_sort_key(table_info, sk),
            value=resp.json()["value"],
            shard_id=shard_id,
        )

    @app.put("/tables/{table}/items", response_model=ItemResponse, tags=["items"])
    async def update_item(table: str, item: ItemUpdate) -> ItemResponse:
        table_info = _get_table_or_404(table)
        sk = _normalize_sort_key(table_info, item.sort_key)
        shard_id, shard_url = _resolve_shard(table, item.partition_key)

        if router is None:
            try:
                storage.update_item(table, item.partition_key, sk, item.value)
            except ItemNotFoundError as exc:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
            return ItemResponse(
                table=table,
                partition_key=item.partition_key,
                sort_key=_public_sort_key(table_info, sk),
                value=item.value,
                shard_id=shard_id,
            )

        body = InternalItemWrite(
            table_name=table,
            partition_key=item.partition_key,
            sort_key=sk,
            value=item.value,
        )
        try:
            resp = await _http_client().put(f"{shard_url}/internal/items", json=body.model_dump())
        except httpx.HTTPError as exc:
            logger.error("Shard %s UPDATE failed: %s", shard_id, exc)
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Shard {shard_id} error") from exc

        if resp.status_code == status.HTTP_404_NOT_FOUND:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Item not found")
        if resp.status_code >= 400:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Shard {shard_id} returned {resp.status_code}")

        return ItemResponse(
            table=table,
            partition_key=item.partition_key,
            sort_key=_public_sort_key(table_info, sk),
            value=item.value,
            shard_id=shard_id,
        )

    @app.delete("/tables/{table}/items", response_model=DeleteResponse, tags=["items"])
    async def delete_item(
        table: str,
        partition_key: str = Query(..., min_length=1, max_length=256),
        sort_key: str | None = Query(default=None, max_length=256),
    ) -> DeleteResponse:
        table_info = _get_table_or_404(table)
        sk = _normalize_sort_key(table_info, sort_key)
        shard_id, shard_url = _resolve_shard(table, partition_key)

        if router is None:
            try:
                storage.delete_item(table, partition_key, sk)
            except ItemNotFoundError as exc:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
            return DeleteResponse(deleted=True, shard_id=shard_id)

        try:
            resp = await _http_client().delete(
                f"{shard_url}/internal/items",
                params={"table_name": table, "partition_key": partition_key, "sort_key": sk},
            )
        except httpx.HTTPError as exc:
            logger.error("Shard %s DELETE failed: %s", shard_id, exc)
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Shard {shard_id} error") from exc

        if resp.status_code == status.HTTP_404_NOT_FOUND:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Item not found")
        if resp.status_code >= 400:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Shard {shard_id} returned {resp.status_code}")

        return DeleteResponse(deleted=True, shard_id=shard_id)

    return app