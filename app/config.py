from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ShardingMode = Literal["single", "modulo", "consistent"]


class CoordinatorSettings(BaseModel):
    sharding_mode: ShardingMode = "consistent"
    virtual_nodes: int = Field(default=150, ge=1, le=2000)
    db_path: str = "./data/coordinator.db"
    http_timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)


class ShardSettings(BaseModel):
    shard_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    coordinator_url: str
    advertise_url: str
    db_path: str = "./data/shard.db"
    register_max_attempts: int = Field(default=30, ge=1, le=120)
    register_retry_seconds: float = Field(default=1.0, gt=0.0, le=15.0)

    @field_validator("coordinator_url", "advertise_url")
    @classmethod
    def validate_http_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("URL must start with http:// or https://")
        return cleaned


def load_coordinator_settings() -> CoordinatorSettings:
    return CoordinatorSettings(
        sharding_mode=os.getenv("SHARDING_MODE", "consistent").lower(),  # type: ignore[arg-type]
        virtual_nodes=int(os.getenv("VIRTUAL_NODES", "150")),
        db_path=os.getenv("COORDINATOR_DB_PATH", "./data/coordinator.db"),
        http_timeout_seconds=float(os.getenv("HTTP_TIMEOUT_SECONDS", "5.0")),
    )


def load_shard_settings() -> ShardSettings:
    shard_id = os.getenv("SHARD_ID", "")
    coordinator_url = os.getenv("COORDINATOR_URL", "")
    advertise_url = os.getenv("SHARD_ADVERTISE_URL", "")
    return ShardSettings(
        shard_id=shard_id,
        coordinator_url=coordinator_url,
        advertise_url=advertise_url,
        db_path=os.getenv("SHARD_DB_PATH", "./data/shard.db"),
        register_max_attempts=int(os.getenv("REGISTER_MAX_ATTEMPTS", "30")),
        register_retry_seconds=float(os.getenv("REGISTER_RETRY_SECONDS", "1.0")),
    )