from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class TableCreate(BaseModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    partition_key_name: str = Field(min_length=1, max_length=64)
    sort_key_name: str | None = Field(default=None, min_length=1, max_length=64)
    description: str = Field(default="", max_length=256)


class TableInfo(TableCreate):
    pass


class ItemCreate(BaseModel):
    partition_key: str = Field(min_length=1, max_length=256)
    sort_key: str | None = Field(default=None, max_length=256)
    value: Any


class ItemUpdate(BaseModel):
    partition_key: str = Field(min_length=1, max_length=256)
    sort_key: str | None = Field(default=None, max_length=256)
    value: Any


class ItemResponse(BaseModel):
    table: str
    partition_key: str
    sort_key: str | None = None
    value: Any
    shard_id: str


class ExistsResponse(BaseModel):
    exists: bool
    shard_id: str


class DeleteResponse(BaseModel):
    deleted: bool
    shard_id: str


class QueryItem(BaseModel):
    sort_key: str | None = None
    value: Any


class QueryResponse(BaseModel):
    table: str
    partition_key: str
    shard_id: str
    items: list[QueryItem]


class ShardRegistration(BaseModel):
    shard_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    url: str

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("Shard URL must start with http:// or https://")
        return cleaned


class ShardInfo(BaseModel):
    shard_id: str
    url: str
    virtual_nodes: int


class InternalItemWrite(BaseModel):
    table_name: str = Field(min_length=1, max_length=64)
    partition_key: str = Field(min_length=1, max_length=256)
    sort_key: str = Field(default="", max_length=256)
    value: Any


class InternalItemRecord(BaseModel):
    table_name: str
    partition_key: str
    sort_key: str
    value: Any


class InternalQueryItem(BaseModel):
    sort_key: str
    value: Any