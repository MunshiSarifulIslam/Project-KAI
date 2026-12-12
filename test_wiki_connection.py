
import json
import urllib.request
from pathlib import Path

URL = "http://localhost:3000/api/knowledge-corpus"

try:
    req = urllib.request.Request(
        URL,
        headers={"Accept": "application/json"}
    )

    with urllib.request.urlopen(req, timeout=30) as response:
        corpus = json.loads(response.read().decode("utf-8"))

    documents = corpus.get("documents", [])
    total_sections = sum(
        len(doc.get("sections", []))
        for doc in documents
    )

    print("\n========== KAI KNOWLEDGE INGESTION ==========")
    print("Portal:", corpus.get("portalName"))
    print("Documents:", len(documents))
    print("Total Sections:", total_sections)

    # Validate the retrieved corpus
    assert len(documents) == 18, "Unexpected document count"
    assert total_sections == 45, "Unexpected section count"

    for doc in documents:
        assert doc.get("pageId"), "Missing page ID"
        assert doc.get("title"), "Missing document title"
        assert doc.get("sections"), "Missing document sections"

        for section in doc["sections"]:
            assert section.get("heading"), "Missing section heading"
            assert section.get("content"), "Missing section content"

    # Create knowledge_base directory
    output_dir = Path("knowledge_base")
    output_dir.mkdir(exist_ok=True)

    # Save the retrieved corpus
    output_file = output_dir / "knowledge_corpus.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(
            corpus,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nSUCCESS: Corpus validation passed.")
    print("Saved:", output_file)
    print("Total sections validated:", total_sections)

    if any(
        ".example" in doc.get("sourceUrl", "")
        for doc in documents
    ):
        print("\nWARNING: Source URLs still contain placeholder domains.")

except Exception as e:
    print("\nINGESTION FAILED:", str(e))
