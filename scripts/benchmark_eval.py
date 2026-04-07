import json
import time
from statistics import median

from backend.app_factory import create_app


SAMPLE_QUERIES = [
    "What files are available?",
    "Summarize the main trends from the uploaded data.",
    "List key anomalies by row.",
]


def run():
    app = create_app()
    client = app.test_client()
    latencies = []
    for q in SAMPLE_QUERIES:
        t0 = time.perf_counter()
        res = client.post("/api/chat", json={"query": q})
        dt = (time.perf_counter() - t0) * 1000
        latencies.append(dt)
        print(q, res.status_code, f"{dt:.1f}ms")
    out = {
        "count": len(latencies),
        "p50_ms": median(latencies),
        "p95_ms": sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)],
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()

