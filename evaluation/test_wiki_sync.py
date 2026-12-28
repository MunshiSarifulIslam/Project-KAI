import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from core.wiki_corpus import plan_sync, validate_corpus
from retrieval import sync_wiki
from retrieval.embed_chunks import DIMENSIONS


def document(page_id, content, title=None):
    return {
        "pageId": page_id, "title": title or page_id,
        "lastUpdated": "2026-12-01", "sourceUrl": f"https://example.test/{page_id}",
        "sections": [{"sectionId": "intro", "heading": "Intro", "content": content}],
    }


def corpus(*documents):
    return {"totalArticles": len(documents), "documents": list(documents)}


def fake_embed(texts):
    return [[float(len(text))] * DIMENSIONS for text in texts]


def snapshot(directory):
    return {
        name: (directory / name).read_bytes()
        for name in sync_wiki.ARTIFACTS if (directory / name).exists()
    }


def test_plan_detects_content_metadata_additions_and_deletions():
    old = corpus(document("a", "Old"), document("b", "Same"), document("c", "Removed"))
    new = corpus(document("a", "New"), document("b", "Same", "Renamed"), document("d", "Added"))
    assert plan_sync(old, new) == {
        "added": ["d"], "updated": ["a", "b"], "deleted": ["c"], "unchanged": [],
    }


def test_dry_run_does_not_write_or_embed():
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root) / "missing"
        with patch.object(sync_wiki, "build_embedding_data", side_effect=AssertionError):
            plan = sync_wiki.sync_corpus(corpus(document("a", "Text")), directory, dry_run=True)
        assert plan["added"] == ["a"] and plan["embedding_required"] == 1
        assert not directory.exists()


def test_incremental_sync_reuses_vectors_and_removes_deleted_pages():
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)
        initial = corpus(document("a", "One"), document("b", "Two"), document("c", "Three"))
        sync_wiki.sync_corpus(initial, directory, embed_batch_fn=fake_embed)
        updated = corpus(document("a", "Changed"), document("b", "Two", "New title"), document("d", "Four"))
        embedded = []

        def capture(texts):
            embedded.extend(texts)
            return fake_embed(texts)

        result = sync_wiki.sync_corpus(updated, directory, embed_batch_fn=capture)
        assert result["updated"] == ["a", "b"] and result["deleted"] == ["c"]
        assert result["reused_chunks"] == 1 and result["embedding_required"] == 2
        assert embedded == ["Changed", "Four"]
        index = json.loads((directory / "embeddings.json").read_text())
        assert {c["document_id"] for c in index["chunks"]} == {"a", "b", "d"}
        renamed = next(c for c in index["chunks"] if c["document_id"] == "b")
        assert renamed["document_title"] == "New title"
        assert renamed["document_updated_at"] == "2026-12-01"
        assert renamed["document_version"] == renamed["document_content_sha256"]
        assert index["wiki_sync"]["last_success_at"]


def test_embedding_failure_preserves_active_snapshot():
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)
        sync_wiki.sync_corpus(corpus(document("a", "Old")), directory, embed_batch_fn=fake_embed)
        before = snapshot(directory)
        try:
            sync_wiki.sync_corpus(
                corpus(document("a", "New")), directory,
                embed_batch_fn=lambda _: (_ for _ in ()).throw(RuntimeError("offline")),
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("Expected embedding failure")
        assert snapshot(directory) == before
        assert not (directory / sync_wiki.JOURNAL).exists()


def test_failed_publication_rolls_back_and_interrupted_update_recovers():
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)
        sync_wiki.sync_corpus(corpus(document("a", "Old")), directory, embed_batch_fn=fake_embed)
        before = snapshot(directory)
        replace = sync_wiki.os.replace

        def fail_index(source, target):
            if Path(source).name == "embeddings.json":
                raise OSError("simulated publication failure")
            return replace(source, target)

        with patch.object(sync_wiki.os, "replace", side_effect=fail_index):
            try:
                sync_wiki.sync_corpus(corpus(document("a", "New")), directory, embed_batch_fn=fake_embed)
            except OSError:
                pass
            else:
                raise AssertionError("Expected publication failure")
        assert snapshot(directory) == before
        stage = directory / ".kai-sync-recovery-test"
        stage.mkdir()
        for name, content in before.items():
            (stage / ("backup-" + name)).write_bytes(content)
        (directory / "knowledge_corpus.json").write_text("{}")
        sync_wiki.write_json(directory / sync_wiki.JOURNAL, {
            "stage": stage.name, "existed": {name: True for name in sync_wiki.ARTIFACTS},
        })
        assert sync_wiki.recover_transaction(directory)
        assert snapshot(directory) == before
        assert not stage.exists()


def test_invalid_or_empty_snapshots_are_rejected():
    for invalid in (
        corpus(), corpus(document("a", "One"), document("a", "Two")),
        {"documents": [document("a", "One")], "totalArticles": 2},
    ):
        try:
            validate_corpus(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid snapshot accepted")


if __name__ == "__main__":
    test_plan_detects_content_metadata_additions_and_deletions()
    test_dry_run_does_not_write_or_embed()
    test_incremental_sync_reuses_vectors_and_removes_deleted_pages()
    test_embedding_failure_preserves_active_snapshot()
    test_failed_publication_rolls_back_and_interrupted_update_recovers()
    test_invalid_or_empty_snapshots_are_rejected()
    print("Wiki sync tests passed.")
