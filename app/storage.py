from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from app.models import TableCreate, TableInfo


class TableAlreadyExistsError(RuntimeError):
    pass


class TableNotFoundError(RuntimeError):
    pass


class ItemAlreadyExistsError(RuntimeError):
    pass


class ItemNotFoundError(RuntimeError):
    pass


class SQLiteStorage:
    def __init__(self, db_path: str) -> None:
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tables_meta (
                    name TEXT PRIMARY KEY,
                    partition_key_name TEXT NOT NULL,
                    sort_key_name TEXT,
                    description TEXT NOT NULL DEFAULT ''
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS items (
                    table_name TEXT NOT NULL,
                    partition_key TEXT NOT NULL,
                    sort_key TEXT NOT NULL DEFAULT '',
                    value_json TEXT NOT NULL,
                    PRIMARY KEY (table_name, partition_key, sort_key)
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def create_table(self, spec: TableCreate) -> TableInfo:
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO tables_meta (name, partition_key_name, sort_key_name, description)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        spec.name,
                        spec.partition_key_name,
                        spec.sort_key_name,
                        spec.description,
                    ),
                )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                raise TableAlreadyExistsError(f"Table '{spec.name}' already exists") from exc
        return TableInfo(**spec.model_dump())

    def get_table(self, name: str) -> TableInfo:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT name, partition_key_name, sort_key_name, description
                FROM tables_meta
                WHERE name = ?
                """,
                (name,),
            ).fetchone()
        if row is None:
            raise TableNotFoundError(f"Table '{name}' not found")
        return TableInfo(
            name=row["name"],
            partition_key_name=row["partition_key_name"],
            sort_key_name=row["sort_key_name"],
            description=row["description"],
        )

    def list_tables(self) -> list[TableInfo]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT name, partition_key_name, sort_key_name, description
                FROM tables_meta
                ORDER BY name ASC
                """
            ).fetchall()
        return [
            TableInfo(
                name=row["name"],
                partition_key_name=row["partition_key_name"],
                sort_key_name=row["sort_key_name"],
                description=row["description"],
            )
            for row in rows
        ]

    def create_item(
        self,
        table_name: str,
        partition_key: str,
        sort_key: str,
        value: Any,
    ) -> None:
        encoded = json.dumps(value, ensure_ascii=False)
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO items (table_name, partition_key, sort_key, value_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (table_name, partition_key, sort_key, encoded),
                )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                raise ItemAlreadyExistsError("Item already exists") from exc

    def update_item(
        self,
        table_name: str,
        partition_key: str,
        sort_key: str,
        value: Any,
    ) -> None:
        encoded = json.dumps(value, ensure_ascii=False)
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE items
                SET value_json = ?
                WHERE table_name = ? AND partition_key = ? AND sort_key = ?
                """,
                (encoded, table_name, partition_key, sort_key),
            )
            self._conn.commit()
            if cursor.rowcount == 0:
                raise ItemNotFoundError("Item not found")

    def get_item(self, table_name: str, partition_key: str, sort_key: str) -> Any:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT value_json
                FROM items
                WHERE table_name = ? AND partition_key = ? AND sort_key = ?
                """,
                (table_name, partition_key, sort_key),
            ).fetchone()
        if row is None:
            raise ItemNotFoundError("Item not found")
        return json.loads(row["value_json"])

    def exists_item(self, table_name: str, partition_key: str, sort_key: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT 1
                FROM items
                WHERE table_name = ? AND partition_key = ? AND sort_key = ?
                """,
                (table_name, partition_key, sort_key),
            ).fetchone()
        return row is not None

    def delete_item(self, table_name: str, partition_key: str, sort_key: str) -> None:
        with self._lock:
            cursor = self._conn.execute(
                """
                DELETE FROM items
                WHERE table_name = ? AND partition_key = ? AND sort_key = ?
                """,
                (table_name, partition_key, sort_key),
            )
            self._conn.commit()
            if cursor.rowcount == 0:
                raise ItemNotFoundError("Item not found")

    def query_partition(self, table_name: str, partition_key: str) -> list[tuple[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT sort_key, value_json
                FROM items
                WHERE table_name = ? AND partition_key = ?
                ORDER BY sort_key ASC
                """,
                (table_name, partition_key),
            ).fetchall()
        return [(row["sort_key"], json.loads(row["value_json"])) for row in rows]