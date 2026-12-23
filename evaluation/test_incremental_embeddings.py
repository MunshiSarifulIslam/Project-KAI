from retrieval.embed_chunks import (
    content_sha256,
    partition_chunks_for_embedding,
)


def test_unchanged_compatible_embeddings_are_reused():
    chunk = {"chunk_id": "chunk-1", "content": "unchanged text"}
    digest = content_sha256(chunk["content"])
    existing = {
        "embedding_model": "test-model",
        "dimensions": 3,
        "chunks": [{
            **chunk,
            "content_sha256": digest,
            "embedding": [0.1, 0.2, 0.3],
        }],
    }

    reused, pending = partition_chunks_for_embedding(
        [chunk], existing, model="test-model", dimensions=3
    )

    assert reused["chunk-1"]["embedding"] == [0.1, 0.2, 0.3]
    assert pending == []


def test_changed_chunk_text_is_reembedded():
    previous = {"chunk_id": "chunk-1", "content": "old text"}
    existing = {
        "embedding_model": "test-model",
        "dimensions": 2,
        "chunks": [{
            **previous,
            "content_sha256": content_sha256(previous["content"]),
            "embedding": [0.1, 0.2],
        }],
    }
    changed = {"chunk_id": "chunk-1", "content": "new text"}

    reused, pending = partition_chunks_for_embedding(
        [changed], existing, model="test-model", dimensions=2
    )

    assert reused == {}
    assert pending[0]["chunk_id"] == "chunk-1"
    assert pending[0]["content_sha256"] == content_sha256("new text")


def test_legacy_embedding_without_hash_reuses_matching_stored_text():
    chunk = {"chunk_id": "chunk-legacy", "content": "same legacy text"}
    existing = {
        "embedding_model": "test-model",
        "dimensions": 2,
        "chunks": [{
            **chunk,
            "embedding": [0.4, 0.5],
        }],
    }

    reused, pending = partition_chunks_for_embedding(
        [chunk], existing, model="test-model", dimensions=2
    )

    assert reused["chunk-legacy"]["embedding"] == [0.4, 0.5]
    assert reused["chunk-legacy"]["content_sha256"] == content_sha256(
        "same legacy text"
    )
    assert pending == []


def test_model_or_dimension_changes_invalidate_old_vectors():
    chunk = {"chunk_id": "chunk-1", "content": "same text"}
    existing = {
        "embedding_model": "old-model",
        "dimensions": 2,
        "chunks": [{
            **chunk,
            "content_sha256": content_sha256(chunk["content"]),
            "embedding": [0.1, 0.2],
        }],
    }

    reused, pending = partition_chunks_for_embedding(
        [chunk], existing, model="new-model", dimensions=2
    )

    assert reused == {}
    assert len(pending) == 1


test_unchanged_compatible_embeddings_are_reused()
test_changed_chunk_text_is_reembedded()
test_legacy_embedding_without_hash_reuses_matching_stored_text()
test_model_or_dimension_changes_invalidate_old_vectors()
print("Incremental embedding tests passed.")
