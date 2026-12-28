"""Exercise live demo sync and isolated snapshot changes through KAI retrieval."""

import argparse
from copy import deepcopy
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

from retrieval import bm25_search
from retrieval.sync_wiki import (
    ARTIFACTS, DEFAULT_DIRECTORY, DEFAULT_URL, fetch_corpus, run_monitored_sync,
    sync_corpus,
)
from retrieval.wiki_health import inspect_health

PROBE = "kaidocsyncprobe"
PAGE = "KAI-SYNC-PROBE"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify(directory, check_answer=False):
    for name in ARTIFACTS:
        shutil.copy2(DEFAULT_DIRECTORY / name, directory / name)

    live = fetch_corpus(DEFAULT_URL)
    preview = sync_corpus(live, directory, dry_run=True)
    require(preview["embedding_required"] == 0 and not any(
        preview[key] for key in ("added", "updated", "deleted")
    ), "Sync the local index with the Wiki before running this check.")
    baseline = run_monitored_sync(lambda: live, directory)
    require(baseline["embedding_required"] == 0, "Unexpected baseline embedding work.")
    print(f"Live snapshot contains {len(live['documents'])} pages and {baseline['reused_chunks']} chunks.")

    # Simulate an editor's changes on a copy of the actual response.
    edited = deepcopy(live)
    page = edited["documents"][0]
    require(all(doc["pageId"] != PAGE for doc in live["documents"]), "Probe ID already exists.")
    section = page["sections"][0]
    section["content"] = f"The {PROBE} release window is Thursday at noon."
    edited["documents"].append({
        "pageId": PAGE, "title": "Sync verification", "lastUpdated": page["lastUpdated"],
        "sourceUrl": "https://example.test/kai-sync", "categorySlug": page["categorySlug"],
        "sections": [{"sectionId": "intro", "heading": "Introduction",
                      "content": "The kaipageprobe review occurs on Monday."}],
    })
    edited["totalArticles"] = len(edited["documents"])
    planned = sync_corpus(edited, directory, dry_run=True)
    require(planned["added"] == [PAGE] and planned["updated"] == [page["pageId"]]
            and planned["embedding_required"] == 2, "Unexpected change plan.")
    result = sync_corpus(edited, directory)
    require(result["embedding_required"] == 2, "Unexpected embedding work.")
    print(f"Published two test changes in isolation. Reused {result['reused_chunks']} vectors.")

    with patch.object(bm25_search, "EMBEDDINGS_FILE", directory / "embeddings.json"):
        for term, expected in ((PROBE, page["pageId"]), ("kaipageprobe", PAGE)):
            best = bm25_search.search_knowledge_bm25(term, top_k=1)[0]
            require(best["document_id"] == expected and term in best["content"],
                    "Changed content was not ranked first.")
        if check_answer:
            from generation.answer_generator import generate_answer
            from wiki_bridge import public_answer
            answer = public_answer(generate_answer(
                f"When is the {PROBE} release window?", retrieval_strategy="bm25_expanded",
            ))
            require(answer["status"] == "verified" and "thursday" in answer["answer"].lower()
                    and any(source["document_id"] == page["pageId"]
                            and source["section_id"] == section["sectionId"]
                            for source in answer["sources"]), "Edited answer or citation failed verification.")
            print("KAI verified the edited answer and cited the correct Wiki section.")

        restored = sync_corpus(live, directory)
        require(restored["deleted"] == [PAGE] and restored["embedding_required"] == 1,
                "Snapshot restoration failed.")
        chunks = bm25_search.load_chunks()
        require(all(c["document_id"] != PAGE and PROBE not in c["content"] for c in chunks),
                "Removed content remains in retrieval.")
        require(inspect_health(directory)["status"] != "unhealthy", "Restored index is invalid.")
        print("Deleted test page and reverted the edit. Both probes are absent from retrieval.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-answer", action="store_true", help="Generate and verify a live answer")
    args = parser.parse_args()
    with TemporaryDirectory() as root:
        verify(Path(root), args.check_answer)
