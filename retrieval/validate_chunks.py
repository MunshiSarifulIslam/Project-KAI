
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CHUNKS_FILE = BASE_DIR / "knowledge_base" / "chunks.json"

with CHUNKS_FILE.open("r", encoding="utf-8") as file:
    chunks = json.load(file)

print("\n========== CHUNK VALIDATION ==========\n")

print("Total chunks:", len(chunks))

chunk_ids = [chunk["chunk_id"] for chunk in chunks]

print("Unique chunk IDs:", len(set(chunk_ids)))
print("Duplicate IDs:", len(chunk_ids) - len(set(chunk_ids)))

empty_chunks = [
    chunk for chunk in chunks
    if not chunk.get("content", "").strip()
]

print("Empty chunks:", len(empty_chunks))

lengths = [len(chunk["content"]) for chunk in chunks]

print("Smallest chunk:", min(lengths))
print("Largest chunk:", max(lengths))
print("Average chunk size:", round(sum(lengths) / len(lengths)))

oversized = [
    chunk for chunk in chunks
    if len(chunk["content"]) > 1200
]

print("Chunks exceeding 1200 characters:", len(oversized))

required_fields = [
    "chunk_id",
    "document_id",
    "document_title",
    "section_id",
    "section_heading",
    "source_url",
    "content"
]

missing_fields = [
    chunk["chunk_id"]
    for chunk in chunks
    if any(field not in chunk for field in required_fields)
]

print("Chunks missing required fields:", len(missing_fields))

if (
    len(set(chunk_ids)) == len(chunks)
    and not empty_chunks
    and not missing_fields
):
    print("\nSUCCESS: Structural validation passed.")
else:
    print("\nFAILED: Please investigate the validation results.")
