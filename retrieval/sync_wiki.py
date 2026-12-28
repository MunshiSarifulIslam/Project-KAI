"""Synchronize a complete Wiki snapshot into the local retrieval index."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
import uuid
from urllib.request import Request, urlopen

from core.operations import record_event
from core.wiki_corpus import document_fingerprint, plan_sync, validate_corpus
from retrieval.chunking import chunk_corpus
from retrieval.embed_chunks import (
    DIMENSIONS, MODEL, build_embedding_data, partition_chunks_for_embedding,
)

DEFAULT_DIRECTORY = Path(__file__).resolve().parent.parent / "knowledge_base"
DEFAULT_URL = "http://localhost:3000/api/knowledge-corpus"
ARTIFACTS = ("knowledge_corpus.json", "chunks.json", "embeddings.json")
JOURNAL = ".kai-sync-transaction.json"


def fetch_corpus(url):
    request = Request(url, headers={"Accept": "application/json"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def read_json(path, default):
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def sync_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".kai-sync.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another Wiki sync is running.") from error
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def recover_transaction(directory):
    """Restore the previous snapshot if publication was interrupted."""
    journal_path = directory / JOURNAL
    if not journal_path.exists():
        return False
    journal = read_json(journal_path, {})
    stage_name = journal.get("stage", "")
    if not isinstance(stage_name, str) or not stage_name.startswith(".kai-sync-") or Path(stage_name).name != stage_name:
        raise RuntimeError("Invalid sync recovery journal.")
    stage = directory / stage_name
    existed = journal.get("existed")
    if not isinstance(existed, dict) or set(existed) != set(ARTIFACTS):
        raise RuntimeError("Invalid sync recovery journal.")
    if not stage.is_dir() or stage.is_symlink() or any(
        type(existed[name]) is not bool
        or (existed[name] and (
            not (stage / ("backup-" + name)).is_file()
            or (stage / ("backup-" + name)).is_symlink()
        ))
        for name in ARTIFACTS
    ):
        raise RuntimeError("Sync recovery backups are invalid.")
    hashes = journal.get("backup_sha256")
    if hashes is not None and (
        not isinstance(hashes, dict)
        or set(hashes) != {name for name in ARTIFACTS if existed[name]}
    ):
        raise RuntimeError("Invalid sync recovery checksums.")
    for name in ARTIFACTS:
        if not existed[name]:
            continue
        backup = stage / ("backup-" + name)
        if hashes is not None and file_sha256(backup) != hashes[name]:
            raise RuntimeError("Sync recovery backup checksum mismatch.")
        try:
            data = read_json(backup, None)
        except (OSError, ValueError) as error:
            raise RuntimeError("Sync recovery backup is unreadable.") from error
        expected_type = list if name == "chunks.json" else dict
        if not isinstance(data, expected_type):
            raise RuntimeError("Sync recovery backup has an invalid format.")
    for name in ARTIFACTS:
        target = directory / name
        if existed[name] is True:
            backup = stage / ("backup-" + name)
            if not backup.is_file():
                raise RuntimeError("Sync recovery backup is missing.")
            restore = stage / ("restore-" + name)
            shutil.copy2(backup, restore)
            os.replace(restore, target)
        elif existed[name] is False:
            target.unlink(missing_ok=True)
        else:
            raise RuntimeError("Invalid sync recovery journal.")
    journal_path.unlink()
    shutil.rmtree(stage)
    return True


def publish_snapshot(directory, stage):
    """Publish validated artifacts, keeping backups until the index is live."""
    existed = {}
    hashes = {}
    for name in ARTIFACTS:
        target = directory / name
        existed[name] = target.exists()
        if existed[name]:
            backup = stage / ("backup-" + name)
            shutil.copy2(target, backup)
            hashes[name] = file_sha256(backup)
    journal_tmp = stage / "journal.tmp"
    write_json(journal_tmp, {
        "stage": stage.name, "existed": existed, "backup_sha256": hashes,
    })
    os.replace(journal_tmp, directory / JOURNAL)
    try:
        # The retrieval index is replaced last, using an atomic rename.
        for name in ARTIFACTS:
            os.replace(stage / name, directory / name)
    except BaseException:
        recover_transaction(directory)
        raise
    (directory / JOURNAL).unlink()


def validate_index(chunks, index, allow_empty=False):
    if not chunks and not allow_empty:
        raise ValueError("Refusing to publish an empty index.")
    if index.get("embedding_model") != MODEL or index.get("dimensions") != DIMENSIONS:
        raise ValueError("Unexpected embedding configuration.")
    indexed = index.get("chunks", [])
    ids = [chunk["chunk_id"] for chunk in chunks]
    if len(set(ids)) != len(ids) or [chunk.get("chunk_id") for chunk in indexed] != ids:
        raise ValueError("Index chunk IDs do not match the staged chunks.")
    if index.get("total_chunks") != len(chunks):
        raise ValueError("Index chunk count is invalid.")
    for chunk, entry in zip(chunks, indexed):
        if any(entry.get(key) != value for key, value in chunk.items()):
            raise ValueError(f"Index metadata mismatch for {chunk['chunk_id']}.")
        vector = entry.get("embedding")
        if (
            not isinstance(vector, list) or len(vector) != DIMENSIONS
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in vector)
        ):
            raise ValueError(f"Invalid vector for {chunk['chunk_id']}.")


def _sync_corpus(incoming, directory=DEFAULT_DIRECTORY, dry_run=False, allow_empty=False, embed_batch_fn=None):
    """Plan or publish a complete snapshot. The caller supplies the fetched data."""
    directory = Path(directory)
    validate_corpus(incoming, allow_empty=allow_empty)

    def prepare():
        previous = read_json(directory / ARTIFACTS[0], {"documents": []})
        validate_corpus(previous, allow_empty=True)
        existing = read_json(directory / ARTIFACTS[2], {})
        chunks = chunk_corpus(incoming)
        ids = [chunk["chunk_id"] for chunk in chunks]
        if len(ids) != len(set(ids)):
            raise ValueError("Wiki snapshot produces duplicate chunk IDs.")
        reused, pending = partition_chunks_for_embedding(chunks, existing)
        return plan_sync(previous, incoming), chunks, existing, len(reused), len(pending)

    if dry_run:
        if (directory / JOURNAL).exists():
            raise RuntimeError("An interrupted sync must be recovered before a dry run.")
        plan, _, _, reused, pending = prepare()
        return {**plan, "reused_chunks": reused, "embedding_required": pending, "dry_run": True}

    with sync_lock(directory):
        if recover_transaction(directory):
            record_event("sync_recovered", directory, status="restored")
        plan, chunks, existing, reused, pending = prepare()
        if chunks:
            index = build_embedding_data(chunks, existing, embed_batch_fn=embed_batch_fn)
        else:
            index = {"embedding_model": MODEL, "dimensions": DIMENSIONS, "total_chunks": 0, "chunks": []}
        index["wiki_sync"] = {
            "last_success_at": datetime.now(timezone.utc).isoformat(),
            "document_fingerprints": {
                doc["pageId"]: document_fingerprint(doc) for doc in incoming["documents"]
            },
        }
        validate_index(chunks, index, allow_empty=allow_empty)
        stage = Path(tempfile.mkdtemp(prefix=".kai-sync-", dir=directory))
        try:
            for name, data in zip(ARTIFACTS, (incoming, chunks, index)):
                write_json(stage / name, data)
            publish_snapshot(directory, stage)
        finally:
            # Preserve recovery data if rollback itself failed.
            if not (directory / JOURNAL).exists() and stage.exists():
                shutil.rmtree(stage)
        return {**plan, "reused_chunks": reused, "embedding_required": pending, "dry_run": False}


def run_monitored_sync(loader, directory=DEFAULT_DIRECTORY, dry_run=False, allow_empty=False, embed_batch_fn=None):
    """Monitor fetch and publication as one operation. Dry runs stay read-only."""
    if dry_run:
        return _sync_corpus(loader(), directory, True, allow_empty, embed_batch_fn)
    operation_id = uuid.uuid4().hex
    started = time.monotonic()
    record_event("sync_started", directory, operation_id=operation_id)
    try:
        result = _sync_corpus(loader(), directory, False, allow_empty, embed_batch_fn)
    except (Exception, KeyboardInterrupt) as error:
        record_event(
            "sync_failed", directory, operation_id=operation_id,
            duration_ms=round((time.monotonic() - started) * 1000),
            error_type=type(error).__name__,
        )
        raise
    record_event(
        "sync_succeeded", directory, operation_id=operation_id,
        duration_ms=round((time.monotonic() - started) * 1000),
        added=len(result["added"]), updated=len(result["updated"]),
        deleted=len(result["deleted"]), reused_chunks=result["reused_chunks"],
        embedding_required=result["embedding_required"],
    )
    return result


def sync_corpus(incoming, directory=DEFAULT_DIRECTORY, dry_run=False, allow_empty=False, embed_batch_fn=None):
    return run_monitored_sync(
        lambda: incoming, directory, dry_run, allow_empty, embed_batch_fn,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--url", default=DEFAULT_URL, help="Complete Wiki corpus endpoint")
    source.add_argument("--input", type=Path, help="Read a local JSON snapshot")
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--dry-run", action="store_true", help="Show changes without writing or embedding")
    parser.add_argument("--allow-empty", action="store_true", help="Allow a snapshot with no documents")
    args = parser.parse_args()
    try:
        def load():
            return read_json(args.input, {}) if args.input else fetch_corpus(args.url)
        result = run_monitored_sync(load, args.directory, args.dry_run, args.allow_empty)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Wiki sync failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
