"""
Langfuse v5 Observability & Local Audit Ring-Buffer for Jev-Radar Agents.

- When LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are configured and `langfuse` is installed,
  every LangGraph node is traced with `@observe` and quantitative Jev-CT invariants/diagnostics
  are logged as Langfuse trace scores (`score_current_trace`).
- When Langfuse credentials are absent or in lightweight serverless environments without `langfuse`,
  tracing degrades gracefully to zero-overhead local structured telemetry exposed via `/api/agent-health`.
"""

from collections import deque
from datetime import datetime, timezone
from functools import wraps
from typing import Any, Callable, Deque, Dict, List, Optional
import logging
import os
import threading
import time

logger = logging.getLogger("jev_radar.observability")

try:
    from langfuse import get_client as _lf_get_client, observe as _lf_observe
    HAS_LANGFUSE = True
except Exception:
    _lf_get_client = None
    _lf_observe = None
    HAS_LANGFUSE = False

_TRACE_LOCK = threading.Lock()
_LOCAL_TRACE_BUFFER: Deque[Dict[str, Any]] = deque(maxlen=100)


def is_langfuse_configured() -> bool:
    """Returns True only when both Langfuse SDK and API credentials are present."""
    if not HAS_LANGFUSE:
        return False
    pub = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sec = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    return bool(pub and sec)


def get_langfuse_status() -> Dict[str, Any]:
    """Returns operational status of Langfuse observability (never exposes secret values)."""
    return {
        "sdk_installed": HAS_LANGFUSE,
        "credentials_configured": is_langfuse_configured(),
        "host": os.getenv("LANGFUSE_HOST", os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")),
        "mode": "langfuse_cloud_active" if is_langfuse_configured() else "local_ring_buffer_fallback",
        "buffered_traces": len(_LOCAL_TRACE_BUFFER),
    }


def traced_node(name: str, as_type: str = "span") -> Callable:
    """
    Decorator wrapping a LangGraph node or oracle helper with Langfuse v5 `@observe`
    when configured, and safe pass-through timing otherwise.
    """
    def decorator(fn: Callable) -> Callable:
        observed_fn = fn
        if HAS_LANGFUSE and _lf_observe is not None:
            try:
                observed_fn = _lf_observe(name=name, as_type=as_type)(fn)
            except Exception:
                observed_fn = fn

        @wraps(fn)
        def wrapper(*args, **kwargs):
            if is_langfuse_configured():
                try:
                    return observed_fn(*args, **kwargs)
                except Exception as exc:
                    logger.debug(f"Langfuse observe fallback on {name}: {exc}")
            return fn(*args, **kwargs)

        return wrapper
    return decorator


def record_trace_score(name: str, value: float, comment: Optional[str] = None) -> None:
    """Records a numeric evaluation score onto the active Langfuse trace if configured."""
    if not is_langfuse_configured() or _lf_get_client is None:
        return
    try:
        client = _lf_get_client()
        client.score_current_trace(name=name, value=float(value), comment=comment)
    except Exception as exc:
        logger.debug(f"Langfuse score skipped ({name}): {exc}")


def flush_observability() -> None:
    """Flushes queued Langfuse spans (important in short-lived serverless handlers)."""
    if not is_langfuse_configured() or _lf_get_client is None:
        return
    try:
        _lf_get_client().flush()
    except Exception as exc:
        logger.debug(f"Langfuse flush skipped: {exc}")


def record_local_trace(trace_record: Dict[str, Any]) -> Dict[str, Any]:
    """Appends a structured agent execution summary to the local thread-safe audit ring buffer."""
    enriched = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **trace_record,
    }
    with _TRACE_LOCK:
        _LOCAL_TRACE_BUFFER.appendleft(enriched)
    return enriched


def get_recent_agent_traces(limit: int = 20) -> List[Dict[str, Any]]:
    """Returns the most recent N local agent execution traces for live health diagnostics."""
    with _TRACE_LOCK:
        return list(_LOCAL_TRACE_BUFFER)[: max(1, int(limit))]
