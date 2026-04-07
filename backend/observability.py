import time
import os
from contextlib import contextmanager
from typing import Dict, Optional

try:
    from langfuse import Langfuse
except Exception:  # pragma: no cover
    Langfuse = None


@contextmanager
def span(name: str, attrs: Optional[Dict] = None):
    t0 = time.perf_counter()
    trace = None
    langfuse_enabled = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))
    if Langfuse and langfuse_enabled:
        try:
            lf = Langfuse()
            trace = lf.trace(name=name, metadata=attrs or {})
        except Exception:
            trace = None
    try:
        yield
    finally:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        if trace:
            try:
                trace.update(output={"elapsed_ms": elapsed_ms})
            except Exception:
                pass

