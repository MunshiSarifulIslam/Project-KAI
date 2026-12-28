"""Bounded, local operational events without question or Wiki content."""

from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path


DEFAULT_DIRECTORY = Path(__file__).resolve().parent.parent / "knowledge_base"
EVENT_FILE = ".kai-operations.jsonl"
MAX_LOG_BYTES = 1_000_000
EVENT_FIELDS = {
    "operation_id", "duration_ms", "error_type", "status", "added", "updated",
    "deleted", "reused_chunks", "embedding_required", "source_count",
}


def record_event(event, directory=DEFAULT_DIRECTORY, **fields):
    """Append a best-effort event. Logging must not interrupt the application."""
    try:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **{
                key: value for key, value in fields.items()
                if key in EVENT_FIELDS and isinstance(value, (str, int, float, bool))
            },
        }
        encoded = (json.dumps(entry, allow_nan=False) + "\n").encode("utf-8")
        with (directory / ".kai-operations.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            path = directory / EVENT_FILE
            if path.exists() and path.stat().st_size + len(encoded) > MAX_LOG_BYTES:
                path.replace(directory / (EVENT_FILE + ".1"))
            with path.open("ab") as stream:
                stream.write(encoded)
        return True
    except (OSError, ValueError, TypeError):
        return False


def read_events(directory=DEFAULT_DIRECTORY, limit=200):
    """Read recent events, ignoring incomplete lines from interrupted writes."""
    events = []
    for name in (EVENT_FILE + ".1", EVENT_FILE):
        path = Path(directory) / name
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                    if isinstance(item, dict) and "event" in item:
                        events.append(item)
                except (ValueError, TypeError):
                    continue
    return events[-limit:] if limit > 0 else []
