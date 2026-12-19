from __future__ import annotations

from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.config import CoordinatorSettings, ShardSettings
from app.coordinator import create_coordinator_app
from app.hashring import ConsistentHashRouter, ModuloRouter
from app.shard import create_shard_app


class MultiShardTransport(httpx.AsyncBaseTransport):
    def __init__(self, transports: dict[str, httpx.AsyncBaseTransport]) -> None:
        self._transports = transports

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        origin = f"{request.url.scheme}://{request.url.host}:{request.url.port}"
        return await self._transports[origin].handle_async_request(request)


def test_consistent_hashing_moves_fewer_keys_than_modulo() -> None:
    keys = [f"orders:user-{i}" for i in range(5000)]

    modulo = ModuloRouter()
    consistent = ConsistentHashRouter(virtual_nodes=150)
    for sid in ("shard-1", "shard-2"):
        modulo.register_shard(sid, f"http://{sid}:8001")
        consistent.register_shard(sid, f"http://{sid}:8001")

    mod_before = {k: modulo.get_shard(k)[0] for k in keys}
    con_before = {k: consistent.get_shard(k)[0] for k in keys}

    modulo.register_shard("shard-3", "http://shard-3:8001")
    consistent.register_shard("shard-3", "http://shard-3:8001")

    mod_moved = sum(1 for k in keys if mod_before[k] != modulo.get_shard(k)[0])
    con_moved = sum(1 for k in keys if con_before[k] != consistent.get_shard(k)[0])

    assert con_moved < mod_moved
    assert 0.25 <= con_moved / len(keys) <= 0.42


def test_single_node_crud_and_exists(tmp_path: Path) -> None:
    app = create_coordinator_app(
        CoordinatorSettings(sharding_mode="single", db_path=str(tmp_path / "single.db"))
    )
    with TestClient(app) as client:
        # Shard registration is blocked in single mode
        assert client.post("/shards/register", json={"shard_id": "s1", "url": "http://s1:8001"}).status_code == 409

        # Register table
        tbl = client.post("/tables", json={"name": "users", "partition_key_name": "user_id"})
        assert tbl.status_code == 201
        assert client.get("/tables/users").status_code == 200

        # EXISTS before CREATE
        assert client.get("/tables/users/items/exists", params={"partition_key": "u1"}).json() == {
            "exists": False,
            "shard_id": "local",
        }
        assert client.head("/tables/users/items", params={"partition_key": "u1"}).status_code == 404

        # CREATE + duplicate check
        created = client.post("/tables/users/items", json={"partition_key": "u1", "value": {"name": "Mariia"}})
        assert created.status_code == 201
        assert client.post("/tables/users/items", json={"partition_key": "u1", "value": {"name": "Dup"}}).status_code == 409

        # READ + EXISTS + HEAD
        read = client.get("/tables/users/items", params={"partition_key": "u1"})
        assert read.status_code == 200
        assert read.json()["value"] == {"name": "Mariia"}
        assert client.get("/tables/users/items/exists", params={"partition_key": "u1"}).json()["exists"] is True
        assert client.head("/tables/users/items", params={"partition_key": "u1"}).status_code == 200

        # UPDATE
        upd = client.put("/tables/users/items", json={"partition_key": "u1", "value": {"name": "Updated"}})
        assert upd.status_code == 200
        assert client.get("/tables/users/items", params={"partition_key": "u1"}).json()["value"] == {"name": "Updated"}

        # DELETE + verify gone
        assert client.delete("/tables/users/items", params={"partition_key": "u1"}).status_code == 200
        assert client.get("/tables/users/items", params={"partition_key": "u1"}).status_code == 404


def test_sharded_write_read_and_composite_key(tmp_path: Path) -> None:
    coord_app = create_coordinator_app(
        CoordinatorSettings(
            sharding_mode="consistent",
            virtual_nodes=150,
            db_path=str(tmp_path / "coord.db"),
        )
    )
    shard1_app = create_shard_app(
        ShardSettings(
            shard_id="shard-1",
            coordinator_url="http://coordinator:8000",
            advertise_url="http://shard-1:8001",
            db_path=str(tmp_path / "s1.db"),
        )
    )
    shard2_app = create_shard_app(
        ShardSettings(
            shard_id="shard-2",
            coordinator_url="http://coordinator:8000",
            advertise_url="http://shard-2:8001",
            db_path=str(tmp_path / "s2.db"),
        )
    )

    transport = MultiShardTransport(
        {
            "http://shard-1:8001": httpx.ASGITransport(app=shard1_app),
            "http://shard-2:8001": httpx.ASGITransport(app=shard2_app),
        }
    )

    with TestClient(coord_app) as client:
        coord_app.state.http_client = httpx.AsyncClient(transport=transport)

        assert client.post("/shards/register", json={"shard_id": "shard-1", "url": "http://shard-1:8001"}).status_code == 200
        assert client.post("/shards/register", json={"shard_id": "shard-2", "url": "http://shard-2:8001"}).status_code == 200

        assert (
            client.post(
                "/tables",
                json={
                    "name": "orders",
                    "partition_key_name": "user_id",
                    "sort_key_name": "order_ts",
                },
            ).status_code
            == 201
        )

        # Missing sort_key fails validation
        bad = client.post("/tables/orders/items", json={"partition_key": "u1", "value": {"sum": 10}})
        assert bad.status_code == 422

        # Same partition_key, different sort_keys -> same shard, sorted output
        r1 = client.post(
            "/tables/orders/items",
            json={"partition_key": "u1", "sort_key": "2026-12-02", "value": {"sum": 200}},
        )
        r2 = client.post(
            "/tables/orders/items",
            json={"partition_key": "u1", "sort_key": "2026-12-01", "value": {"sum": 100}},
        )
        assert r1.status_code == 201 and r2.status_code == 201
        assert r1.json()["shard_id"] == r2.json()["shard_id"]

        queried = client.get("/tables/orders/items/query", params={"partition_key": "u1"})
        assert queried.status_code == 200
        assert [i["sort_key"] for i in queried.json()["items"]] == ["2026-12-01", "2026-12-02"]

        # Writes across many partition keys use both shards
        used_shards = set()
        for i in range(40):
            resp = client.post(
                "/tables/orders/items",
                json={"partition_key": f"user-{i}", "sort_key": "2026-12-19", "value": {"i": i}},
            )
            assert resp.status_code == 201
            used_shards.add(resp.json()["shard_id"])
        assert used_shards == {"shard-1", "shard-2"}