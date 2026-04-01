"""
utils/redis_client.py — Redis Cache Client (with graceful fallback)
─────────────────────────────────────────────────────────────────────
Uses redis.asyncio to connect to Redis for caching DCI scores and managing
payout locks across workers.

If REDIS_URL is not set or Redis is unreachable, all cache operations
silently no-op (log a warning but do NOT crash) so the rest of the API
continues to function without caching.
"""

import logging
import json
import time
from typing import Optional
from config.settings import settings

logger = logging.getLogger("gigkavach.cache")

# Redis Client singleton — None means not yet initialised
_redis_client = None
_redis_unavailable = False   # Set True after a connection failure to avoid re-trying every call


async def _get_redis():
    """
    Returns the Redis connection, initialising it lazily.
    Returns None (silently) when Redis is unavailable or not configured.
    """
    global _redis_client, _redis_unavailable

    if _redis_unavailable:
        return None

    if _redis_client is not None:
        return _redis_client

    if not settings.REDIS_URL:
        logger.warning("REDIS_URL not set — cache disabled, DCI scores will not be cached")
        _redis_unavailable = True
        return None

    try:
        from redis.asyncio import from_url
        _redis_client = from_url(
            settings.REDIS_URL,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
        # Test the connection with a ping
        await _redis_client.ping()
        logger.info(f"✅ Connected to Redis at {settings.REDIS_URL}")
        return _redis_client
    except Exception as e:
        logger.warning(
            f"⚠️  Redis unavailable ({e}). "
            "Cache operations will be skipped. API will continue without caching."
        )
        _redis_client = None
        _redis_unavailable = True
        return None


async def close_redis():
    """Closes the Redis connection gracefully."""
    global _redis_client, _redis_unavailable
    if _redis_client:
        try:
            await _redis_client.aclose()
        except Exception:
            pass
        _redis_client = None
    _redis_unavailable = False   # Allow re-connect on next startup


# DCI cache TTL (seconds)
DCI_CACHE_TTL_SECONDS = settings.DCI_CACHE_TTL_SECONDS


# ─── DCI Score Cache ──────────────────────────────────────────────────────────

def _dci_key(pin_code: str) -> str:
    return f"dci:score:{pin_code}"


async def set_dci_cache(pin_code: str, dci_data: dict, ttl_seconds: int = DCI_CACHE_TTL_SECONDS) -> None:
    """Stores a DCI result for a zone. No-op if Redis is unavailable."""
    rc = await _get_redis()
    if rc is None:
        return
    try:
        await rc.set(_dci_key(pin_code), json.dumps(dci_data), ex=ttl_seconds)
        logger.debug(f"DCI cached for pin {pin_code} | TTL {ttl_seconds}s")
    except Exception as e:
        logger.warning(f"Redis write failed for DCI cache [{pin_code}]: {e}")


async def get_dci_cache(pin_code: str) -> Optional[dict]:
    """Returns cached DCI data for a zone, or None if expired / not set / Redis down."""
    rc = await _get_redis()
    if rc is None:
        return None
    try:
        raw = await rc.get(_dci_key(pin_code))
        if raw is None:
            logger.debug(f"DCI cache miss for pin {pin_code}")
            return None
        return json.loads(raw)
    except Exception as e:
        logger.warning(f"Redis read failed for DCI cache [{pin_code}]: {e}")
        return None


# ─── Payout Deduplication Lock ───────────────────────────────────────────────

def _lock_key(worker_id: str, dci_event_id: str) -> str:
    return f"payout:lock:{worker_id}:{dci_event_id}"


async def acquire_payout_lock(worker_id: str, dci_event_id: str, ttl_seconds: int = 86400) -> bool:
    """
    Tries to acquire a payout lock for this worker + DCI event.
    Returns True if acquired (first call), False if already locked.
    Returns True (allow payout) when Redis is unavailable — this is the safe default
    as blocking payouts due to a cache outage is worse than a rare duplicate.
    TTL = 24 hours.
    """
    rc = await _get_redis()
    if rc is None:
        logger.warning(f"[PAYOUT LOCK] Redis unavailable — allowing payout without deduplication lock (worker={worker_id})")
        return True
    try:
        acquired = await rc.set(_lock_key(worker_id, dci_event_id), "locked", ex=ttl_seconds, nx=True)
        if acquired:
            logger.info(f"Payout lock acquired: worker={worker_id} event={dci_event_id}")
            return True
        else:
            logger.warning(f"Payout lock exists — preventing duplicate: worker={worker_id} event={dci_event_id}")
            return False
    except Exception as e:
        logger.warning(f"[PAYOUT LOCK] Redis error ({e}) — allowing payout without lock")
        return True


async def release_payout_lock(worker_id: str, dci_event_id: str) -> None:
    """Release a payout lock. No-op if Redis is unavailable."""
    rc = await _get_redis()
    if rc is None:
        return
    try:
        await rc.delete(_lock_key(worker_id, dci_event_id))
        logger.info(f"Payout lock released: worker={worker_id} event={dci_event_id}")
    except Exception as e:
        logger.warning(f"[PAYOUT LOCK] Failed to release lock: {e}")


# ─── API Health Tracking ──────────────────────────────────────────────────────

async def record_api_failure(api_name: str) -> None:
    """Mark when an API first went down. No-op if Redis is unavailable."""
    rc = await _get_redis()
    if rc is None:
        return
    try:
        key = f"api:failure_start:{api_name}"
        await rc.set(key, str(time.time()), ex=DCI_CACHE_TTL_SECONDS * 2, nx=True)
    except Exception:
        pass


async def record_api_success(api_name: str) -> None:
    """Clear failure record when an API recovers. No-op if Redis is unavailable."""
    rc = await _get_redis()
    if rc is None:
        return
    try:
        await rc.delete(f"api:failure_start:{api_name}")
    except Exception:
        pass
