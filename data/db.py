import asyncio
import hashlib
from contextlib import asynccontextmanager

import psycopg2
import psycopg2.extras

import config


def get_connection():
    return psycopg2.connect(config.DATABASE_URL)


def _advisory_lock_key(namespace: str, key: str) -> int:
    """Returns a deterministic signed 64-bit key derived from SHA-256 of "namespace:key"."""
    digest = hashlib.sha256(f"{namespace}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=True)


@asynccontextmanager
async def advisory_lock(namespace: str, key: str):
    """Async context manager holding a session-level Postgres advisory lock for (namespace, key) on
    a dedicated connection."""
    lock_key = _advisory_lock_key(namespace, key)
    conn = await asyncio.to_thread(get_connection)
    conn.autocommit = True
    try:
        def _acquire():
            with conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_lock(%s)", (lock_key,))

        await asyncio.to_thread(_acquire)
        yield
    finally:
        def _release():
            with conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_unlock(%s)", (lock_key,))

        try:
            await asyncio.to_thread(_release)
        except Exception as exc:
            # Logged, not re-raised -- any exception from the try block above continues propagating.
            print(f"  [advisory_lock] WARNING: release failed (connection likely already broken): {exc}")
        finally:
            await asyncio.to_thread(conn.close)
