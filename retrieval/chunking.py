
import json
import re
from pathlib import Path
from core.wiki_corpus import document_content_hash


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "knowledge_base" / "knowledge_corpus.json"
OUTPUT_FILE = BASE_DIR / "knowledge_base" / "chunks.json"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150


# ==========================================
# 2. TEXT CLEANING
# ==========================================

def clean_text(text: str) -> str:
    """
    Normalize unnecessary whitespace
    while preserving Markdown content.
    """

    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==========================================
# 3. SPLIT OVERSIZED PARAGRAPHS
# ==========================================

def split_large_paragraph(paragraph: str) -> list[str]:

    parts = []

    start = 0

    while start < len(paragraph):

        end = start + CHUNK_SIZE

        if end < len(paragraph):
            # Try to split at a nearby word boundary
            split_position = paragraph.rfind(" ", start, end)

            if split_position > start:
                end = split_position

        part = paragraph[start:end].strip()

        if part:
            parts.append(part)

        if end >= len(paragraph):
            break

        start = max(end - CHUNK_OVERLAP, start + 1)

    return parts


# ==========================================
# 4. TEXT CHUNKING
# ==========================================

def create_chunks(text: str) -> list[str]:

    text = clean_text(text)

    if not text:
        return []

    paragraphs = [
        p.strip()
        for p in text.split("\n\n")
        if p.strip()
    ]

    chunks = []

    current_chunk = ""

    for paragraph in paragraphs:

        # Handle paragraphs larger than chunk size
        if len(paragraph) > CHUNK_SIZE:

            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

            chunks.extend(split_large_paragraph(paragraph))

            continue

        candidate = (
            current_chunk + "\n\n" + paragraph
            if current_chunk
            else paragraph
        )

        if len(candidate) <= CHUNK_SIZE:

            current_chunk = candidate

        else:

            chunks.append(current_chunk)

            # Preserve some previous context
            overlap_text = current_chunk[-CHUNK_OVERLAP:]

            current_chunk = (
                overlap_text + "\n\n" + paragraph
            )

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


# ==========================================
# 5. PROCESS KNOWLEDGE CORPUS
# ==========================================

def chunk_corpus(corpus):
    """Build chunks in memory so synchronization can stage its artifacts."""
    documents = corpus.get("documents", [])

    all_chunks = []

    for document in documents:
        content_hash = document_content_hash(document)

        for section in document.get("sections", []):

            section_chunks = create_chunks(
                section.get("content", "")
            )

            for index, chunk_text in enumerate(
                section_chunks, start=1
            ):

                chunk = {
                    "chunk_id": (
                        f"{document['pageId']}_"
                        f"{section['sectionId']}_"
                        f"{index:03d}"
                    ),

                    "document_id": document["pageId"],

                    "document_title": document["title"],

                    "category": document.get("categorySlug"),

                    "section_id": section["sectionId"],

                    "section_heading": section["heading"],

                    "source_url": document.get("sourceUrl"),
                    "document_updated_at": document.get("lastUpdated"),
                    "document_version": document.get("version") or content_hash,
                    "document_content_sha256": content_hash,

                    "chunk_index": index,

                    "content": chunk_text
                }

                all_chunks.append(chunk)

    return all_chunks


def process_corpus():
    print("KAI is processing Wiki documents...", flush=True)
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Knowledge corpus not found: {INPUT_FILE}")
    with INPUT_FILE.open("r", encoding="utf-8") as file:
        corpus = json.load(file)
    documents = corpus.get("documents", [])
    all_chunks = chunk_corpus(corpus)

    # ======================================
    # 6. SAVE CHUNKS
    # ======================================

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:

        json.dump(
            all_chunks,
            file,
            indent=2,
            ensure_ascii=False
        )

    # ======================================
    # 7. DISPLAY RESULTS
    # ======================================

    print("\n========== KAI DOCUMENT CHUNKING ==========\n")

    print("Documents processed:", len(documents))

    print("Total sections:", sum(
        len(doc.get("sections", []))
        for doc in documents
    ))

    print("Total chunks generated:", len(all_chunks))

    print("Chunk size:", CHUNK_SIZE)

    print("Chunk overlap:", CHUNK_OVERLAP)

    print("\nSaved:", OUTPUT_FILE)

    if all_chunks:
        print("\n========== SAMPLE CHUNK ==========\n")

        sample = all_chunks[0]

        print("Chunk ID:", sample["chunk_id"])
        print("Document:", sample["document_title"])
        print("Section:", sample["section_heading"])
        print("Content:\n", sample["content"][:500])


# ==========================================
# 8. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":
    process_corpus()
