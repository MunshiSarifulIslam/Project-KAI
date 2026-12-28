"""Inspect the local Wiki index and recover interrupted sync publications."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from core.operations import read_events, record_event
from core.wiki_corpus import document_fingerprint, validate_corpus
from retrieval.chunking import chunk_corpus
from retrieval.sync_wiki import (
    ARTIFACTS, DEFAULT_DIRECTORY, JOURNAL, read_json, recover_transaction,
    sync_lock, validate_index,
)


def parse_timestamp(value):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    except ValueError:
        return None


def inspect_health(directory=DEFAULT_DIRECTORY, max_sync_hours=168, max_document_days=90, now=None):
    """Inspect local artifacts without changing them or contacting external services."""
    if any(not math.isfinite(value) or value <= 0 for value in (max_sync_hours, max_document_days)):
        raise ValueError("Freshness thresholds must be positive.")
    directory = Path(directory)
    now = now or datetime.now(timezone.utc)
    checks = []

    def check(name, severity, message, **metrics):
        checks.append({"name": name, "severity": severity, "message": message, **metrics})

    if (directory / JOURNAL).exists():
        check("publication", "error", "Interrupted publication requires recovery.")
    else:
        check("publication", "ok", "No pending publication journal.")

    try:
        corpus = read_json(directory / ARTIFACTS[0], None)
        chunks = read_json(directory / ARTIFACTS[1], None)
        index = read_json(directory / ARTIFACTS[2], None)
        validate_corpus(corpus, allow_empty=True)
        if not isinstance(chunks, list) or not isinstance(index, dict):
            raise ValueError("Missing or invalid index artifacts.")
        if chunks != chunk_corpus(corpus):
            raise ValueError("Chunk data differs from the current corpus.")
        validate_index(chunks, index)
        fingerprints = {
            doc["pageId"]: document_fingerprint(doc) for doc in corpus["documents"]
        }
        sync = index.get("wiki_sync", {})
        if sync.get("document_fingerprints") != fingerprints:
            raise ValueError("Index sync fingerprints differ from the corpus.")
        check("index", "ok", "Corpus, chunks and vectors agree.",
              documents=len(fingerprints), chunks=len(chunks))

        last_sync = parse_timestamp(sync.get("last_success_at"))
        if last_sync is None:
            check("sync_freshness", "warning", "Last successful sync time is unavailable.")
        else:
            age_hours = (now - last_sync).total_seconds() / 3600
            severity = "warning" if age_hours > max_sync_hours or age_hours < -0.1 else "ok"
            check("sync_freshness", severity, "Age of the last published local snapshot.",
                  age_hours=round(age_hours, 2), threshold_hours=max_sync_hours)

        stale, unknown, future = [], [], []
        for doc in corpus["documents"]:
            updated = parse_timestamp(doc.get("lastUpdated"))
            if updated is None:
                unknown.append(doc["pageId"])
            elif updated > now:
                future.append(doc["pageId"])
            elif (now - updated).total_seconds() > max_document_days * 86400:
                stale.append(doc["pageId"])
        check(
            "document_freshness", "warning" if stale or unknown or future else "ok",
            "Document age is based on source timestamps and may not indicate stale content.",
            older_than_days=max_document_days, older_count=len(stale),
            unknown_count=len(unknown), future_count=len(future),
            older_document_ids=stale,
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        check("index", "error", "Index validation failed.", error_type=type(error).__name__)

    try:
        events = read_events(directory)
        counts = Counter(event["event"] for event in events)
        sync_events = [
            event for event in events
            if event["event"] in {"sync_started", "sync_succeeded", "sync_failed"}
        ]
        answer_events = [
            event for event in events
            if event["event"] in {"answer_completed", "answer_failed"}
        ]
        sync_problem = bool(sync_events and sync_events[-1]["event"] != "sync_succeeded")
        answer_problem = bool(answer_events and (
            answer_events[-1]["event"] == "answer_failed"
            or answer_events[-1].get("status") == "verification_unavailable"
        ))
        check(
            "operations", "warning" if not events or sync_problem or answer_problem else "ok",
            "Recent local events; an unfinished sync may still be running.",
            events_sampled=len(events), counts=dict(counts),
            latest_sync_event=sync_events[-1]["event"] if sync_events else None,
            latest_answer_event=answer_events[-1]["event"] if answer_events else None,
        )
    except (OSError, ValueError) as error:
        check("operations", "warning", "Operational events could not be read.",
              error_type=type(error).__name__)

    severities = {item["severity"] for item in checks}
    status = "unhealthy" if "error" in severities else "degraded" if "warning" in severities else "healthy"
    return {"status": status, "checked_at": now.isoformat(), "checks": checks}


def recover_wiki(directory=DEFAULT_DIRECTORY):
    """Restore only a journaled publication, under the same sync lock."""
    directory = Path(directory)
    try:
        with sync_lock(directory):
            recovered = recover_transaction(directory)
    except (Exception, KeyboardInterrupt) as error:
        record_event("recovery_failed", directory, error_type=type(error).__name__)
        raise
    if recovered:
        record_event("sync_recovered", directory, status="restored")
    return recovered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--max-sync-hours", type=float, default=168)
    parser.add_argument("--max-document-days", type=float, default=90)
    parser.add_argument("--recover", action="store_true", help="Restore a journaled interrupted publication")
    args = parser.parse_args()
    if any(not math.isfinite(value) or value <= 0 for value in (args.max_sync_hours, args.max_document_days)):
        parser.error("Freshness thresholds must be positive.")
    try:
        recovered = recover_wiki(args.directory) if args.recover else False
        report = inspect_health(args.directory, args.max_sync_hours, args.max_document_days)
        if args.recover:
            report["recovered"] = recovered
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Wiki health check failed: {type(error).__name__}\n")
    print(json.dumps(report, indent=2))
    raise SystemExit({"healthy": 0, "degraded": 1, "unhealthy": 2}[report["status"]])


if __name__ == "__main__":
    main()
