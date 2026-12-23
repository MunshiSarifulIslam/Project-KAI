"""Document-level access filtering for retrieval candidates."""


def filter_chunks_by_document_access(chunks, allowed_document_ids=None):
    """Keep only chunks from explicitly allowed documents when supplied.

    ``None`` preserves sample-Wiki behavior. An empty allow-list returns no
    chunks, and chunks without a document ID are excluded when filtering.
    """

    if allowed_document_ids is None:
        return list(chunks)

    allowed = {
        document_id
        for document_id in allowed_document_ids
        if isinstance(document_id, str) and document_id.strip()
    }
    return [
        chunk
        for chunk in chunks
        if chunk.get("document_id") in allowed
    ]
