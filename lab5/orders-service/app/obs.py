import json
from datetime import datetime, timezone
from prometheus_client import Counter, Histogram

ORDERS_TOTAL = Counter(
    "orders_total", "Orders that reached a terminal status", ["status"]
)
PRICING_SECONDS = Histogram(
    "pricing_seconds", "Wall time of one pricing operation",
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
ORDERS_TOTAL.labels("priced")
ORDERS_TOTAL.labels("failed")

def log_event(event: str, level: str = "info", **fields) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "event": event,
        **fields,
    }
    print(json.dumps(record), flush=True)