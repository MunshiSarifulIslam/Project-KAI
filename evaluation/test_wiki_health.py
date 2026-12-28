from datetime import datetime, timezone
from pathlib import Path
import tempfile
from unittest.mock import patch

from core import operations
from retrieval import sync_wiki, wiki_health
from evaluation.test_wiki_sync import corpus, document, fake_embed, snapshot


def test_health_detects_failed_sync_and_recovers_after_success():
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)
        source = corpus(document("a", "Text"))
        source["documents"][0]["lastUpdated"] = "2020-01-01"
        sync_wiki.sync_corpus(source, directory, embed_batch_fn=fake_embed)
        report = wiki_health.inspect_health(directory, max_document_days=100000)
        assert report["status"] == "healthy"
        try:
            sync_wiki.run_monitored_sync(
                lambda: (_ for _ in ()).throw(OSError("private URL")),
                directory=directory,
            )
        except OSError:
            pass
        else:
            raise AssertionError("Expected fetch failure")
        report = wiki_health.inspect_health(directory, max_document_days=100000)
        assert report["status"] == "degraded"
        events = operations.read_events(directory)
        assert events[-1]["event"] == "sync_failed"
        assert events[-1]["error_type"] == "OSError"
        assert "private URL" not in str(events)
        sync_wiki.sync_corpus(source, directory, embed_batch_fn=fake_embed)
        assert wiki_health.inspect_health(directory, max_document_days=100000)["status"] == "healthy"


def test_health_detects_corrupt_index_and_stale_documents():
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)
        source = corpus(document("a", "Text"))
        source["documents"][0]["lastUpdated"] = "2000-01-01"
        sync_wiki.sync_corpus(source, directory, embed_batch_fn=fake_embed)
        report = wiki_health.inspect_health(directory)
        assert report["status"] == "degraded"
        freshness = next(c for c in report["checks"] if c["name"] == "document_freshness")
        assert freshness["older_document_ids"] == ["a"]
        (directory / "embeddings.json").write_text("{}")
        assert wiki_health.inspect_health(directory)["status"] == "unhealthy"


def test_recovery_requires_complete_backups_before_modifying_files():
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)
        sync_wiki.sync_corpus(corpus(document("a", "Text")), directory, embed_batch_fn=fake_embed)
        before = snapshot(directory)
        stage = directory / ".kai-sync-test"
        stage.mkdir()
        (stage / "backup-knowledge_corpus.json").write_bytes(b"wrong")
        sync_wiki.write_json(directory / sync_wiki.JOURNAL, {
            "stage": stage.name, "existed": {name: True for name in sync_wiki.ARTIFACTS},
        })
        assert wiki_health.inspect_health(directory)["status"] == "unhealthy"
        try:
            wiki_health.recover_wiki(directory)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Incomplete backups accepted")
        assert snapshot(directory) == before
        assert (directory / sync_wiki.JOURNAL).exists()
        for name, content in before.items():
            (stage / ("backup-" + name)).write_bytes(content)
        (directory / "chunks.json").write_text("[]")
        assert wiki_health.recover_wiki(directory)
        assert snapshot(directory) == before
        assert not (directory / sync_wiki.JOURNAL).exists()
        assert not wiki_health.recover_wiki(directory)


def test_events_are_bounded_and_exclude_unapproved_fields():
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)
        with patch.object(operations, "MAX_LOG_BYTES", 150):
            for _ in range(5):
                assert operations.record_event(
                    "answer_completed", directory, status="verified",
                    question="private question", content="private content",
                )
        events = operations.read_events(directory)
        assert events and len(events) < 5
        assert "private" not in str(events)


def test_recovery_rejects_modified_backup_before_restoring_anything():
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)
        sync_wiki.sync_corpus(corpus(document("a", "Text")), directory, embed_batch_fn=fake_embed)
        before = snapshot(directory)
        stage = directory / ".kai-sync-checksum-test"
        stage.mkdir()
        hashes = {}
        for name, content in before.items():
            backup = stage / ("backup-" + name)
            backup.write_bytes(content)
            hashes[name] = sync_wiki.file_sha256(backup)
        (stage / "backup-chunks.json").write_text("[]")
        sync_wiki.write_json(directory / sync_wiki.JOURNAL, {
            "stage": stage.name,
            "existed": {name: True for name in sync_wiki.ARTIFACTS},
            "backup_sha256": hashes,
        })
        try:
            wiki_health.recover_wiki(directory)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Modified backup accepted")
        assert snapshot(directory) == before
        assert (directory / sync_wiki.JOURNAL).exists()


def test_dry_run_does_not_create_operational_logs():
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root) / "new"
        sync_wiki.sync_corpus(corpus(document("a", "Text")), directory, dry_run=True)
        assert not directory.exists()


def test_cli_request_monitoring_does_not_log_question_text():
    import main

    with (
        patch.object(main, "_run_kai", return_value={
            "grounding": {"status": "verified"}, "sources": [{}, {}],
        }),
        patch.object(main, "record_event") as record,
    ):
        main.run_kai("private question")
    args, fields = record.call_args
    assert args == ("answer_completed",)
    assert fields["source_count"] == 2 and fields["status"] == "verified"
    assert "private question" not in str(fields)
    with (
        patch.object(main, "_run_kai", side_effect=RuntimeError("private failure")),
        patch.object(main, "record_event") as record,
    ):
        try:
            main.run_kai("private question")
        except RuntimeError:
            pass
        else:
            raise AssertionError("Expected request failure")
    assert record.call_args.args == ("answer_failed",)
    assert "private" not in str(record.call_args.kwargs)


if __name__ == "__main__":
    test_health_detects_failed_sync_and_recovers_after_success()
    test_health_detects_corrupt_index_and_stale_documents()
    test_recovery_requires_complete_backups_before_modifying_files()
    test_events_are_bounded_and_exclude_unapproved_fields()
    test_recovery_rejects_modified_backup_before_restoring_anything()
    test_dry_run_does_not_create_operational_logs()
    test_cli_request_monitoring_does_not_log_question_text()
    print("Wiki health and recovery tests passed.")
