"""Validation and stable fingerprints for complete Wiki snapshots."""

import hashlib
import json


def stable_hash(value):
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def document_content_hash(document):
    sections = sorted(
        (
            {"sectionId": section["sectionId"], "heading": section["heading"],
             "content": section["content"]}
            for section in document["sections"]
        ),
        key=lambda section: section["sectionId"],
    )
    return stable_hash(sections)


def validate_corpus(corpus, allow_empty=False):
    """Validate a complete snapshot before interpreting missing pages as deletions."""
    if not isinstance(corpus, dict) or not isinstance(corpus.get("documents"), list):
        raise ValueError("Wiki snapshot must contain a documents list.")
    documents = corpus["documents"]
    if not documents and not allow_empty:
        raise ValueError("Empty Wiki snapshot refused. Use --allow-empty to delete all pages.")
    if "totalArticles" in corpus and corpus["totalArticles"] != len(documents):
        raise ValueError("Wiki totalArticles does not match the document count.")
    page_ids = set()
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError("Each Wiki document must be an object.")
        for key in ("pageId", "title"):
            if not isinstance(document.get(key), str) or not document[key].strip():
                raise ValueError(f"Document requires a nonempty {key}.")
        page_id = document["pageId"]
        if page_id in page_ids:
            raise ValueError(f"Duplicate pageId: {page_id}")
        page_ids.add(page_id)
        sections = document.get("sections")
        if not isinstance(sections, list) or not sections:
            raise ValueError(f"Document {page_id} requires sections.")
        section_ids = set()
        for section in sections:
            if not isinstance(section, dict):
                raise ValueError(f"Invalid section in {page_id}.")
            for key in ("sectionId", "heading", "content"):
                if not isinstance(section.get(key), str) or not section[key].strip():
                    raise ValueError(f"Section in {page_id} requires a nonempty {key}.")
            if section["sectionId"] in section_ids:
                raise ValueError(f"Duplicate sectionId in {page_id}: {section['sectionId']}")
            section_ids.add(section["sectionId"])
    return corpus


def document_fingerprint(document):
    """Include source metadata so title and URL changes update the index too."""
    return stable_hash({
        "content_hash": document_content_hash(document),
        "metadata": {key: value for key, value in document.items() if key != "sections"},
    })


def plan_sync(previous, incoming):
    old = {doc["pageId"]: doc for doc in previous.get("documents", [])}
    new = {doc["pageId"]: doc for doc in incoming["documents"]}
    shared = old.keys() & new.keys()
    updated = sorted(
        page_id for page_id in shared
        if document_fingerprint(old[page_id]) != document_fingerprint(new[page_id])
    )
    return {
        "added": sorted(new.keys() - old.keys()),
        "updated": updated,
        "deleted": sorted(old.keys() - new.keys()),
        "unchanged": sorted(shared - set(updated)),
    }
