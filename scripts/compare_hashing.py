from __future__ import annotations

from collections import Counter

from app.hashring import ConsistentHashRouter, ModuloRouter, ShardRouter

NUM_KEYS = 10_000
VIRTUAL_NODES = 150


def _measure(router: ShardRouter, keys: list[str], label: str) -> None:
    for sid in ("shard-1", "shard-2"):
        router.register_shard(sid, f"http://{sid}:8001")

    before = {k: router.get_shard(k)[0] for k in keys}
    dist_before = Counter(before.values())

    router.register_shard("shard-3", "http://shard-3:8001")
    after = {k: router.get_shard(k)[0] for k in keys}
    dist_after = Counter(after.values())

    moved = sum(1 for k in keys if before[k] != after[k])
    pct = (moved / len(keys)) * 100.0

    print(f"=== {label} ===")
    print(f"Before (2 shards): {dict(sorted(dist_before.items()))}")
    print(f"After  (3 shards): {dict(sorted(dist_after.items()))}")
    print(f"Moved keys: {moved}/{len(keys)} ({pct:.2f}%)")
    print()


def main() -> None:
    keys = [f"orders:user-{i}" for i in range(NUM_KEYS)]
    _measure(ModuloRouter(), keys, "Modulo (sha256 % N)")
    _measure(
        ConsistentHashRouter(virtual_nodes=VIRTUAL_NODES),
        keys,
        f"Consistent Hashing (vnodes={VIRTUAL_NODES})",
    )


if __name__ == "__main__":
    main()