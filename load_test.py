import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from time import perf_counter
from math import ceil

URL = "http://127.0.0.1:8000/generate?prompt=Hello%20world&max_new_tokens=50"

def request(_):
    try:
        with urlopen(Request(URL, method="POST"), timeout=45) as r:
            return 200, json.load(r)["metrics"]
    except HTTPError as e:
        return e.code, {}
    except Exception:
        return 0, {}

# Warm-up
request(0)

import sys
for concurrency in ([int(x) for x in sys.argv[1:]] or [1, 2, 4, 8, 16, 32, 64]):
    start = perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        results = list(executor.map(request, range(64)))

    elapsed = perf_counter() - start
    successful = [m for code, m in results if code == 200]
    tokens = sum(m["generated_tokens"] for m in successful)

    latencies = sorted(m["latency_ms"] for m in successful)
    p95 = latencies[ceil(len(latencies) * 0.95) - 1] if latencies else 0

    print(
        f"Concurrency: {concurrency:2} | "
        f"Throughput: {tokens / elapsed:7.2f} tok/s | "
        f"P95: {p95:8.2f} ms | "
        f"HTTP: {dict(Counter(c for c, _ in results))}",
        flush=True
    )
