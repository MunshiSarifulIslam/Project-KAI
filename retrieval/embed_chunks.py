
import json
import os
import time
import hashlib
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "knowledge_base" / "chunks.json"
OUTPUT_FILE = BASE_DIR / "knowledge_base" / "embeddings.json"

MODEL = "gemini-embedding-001"
DIMENSIONS = 768
BATCH_SIZE = 10


# ==========================================
# 2. INITIALIZE GEMINI
# ==========================================

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=API_KEY)


# ==========================================
# 3. GENERATE EMBEDDINGS
# ==========================================

def content_sha256(content):
    """Return a stable digest used to detect changed chunk text."""

    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def partition_chunks_for_embedding(
    chunks,
    existing_data,
    model=MODEL,
    dimensions=DIMENSIONS,
):
    """Reuse unchanged, compatible vectors and return chunks needing work."""

    existing_vectors = {}

    if (
        existing_data.get("embedding_model") == model
        and existing_data.get("dimensions") == dimensions
    ):
        existing_vectors = {
            chunk.get("chunk_id"): chunk
            for chunk in existing_data.get("chunks", [])
            if chunk.get("chunk_id")
        }

    reused = {}
    pending = []

    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        digest = content_sha256(chunk["content"])
        previous = existing_vectors.get(chunk_id, {})
        vector = previous.get("embedding")
        previous_content = previous.get("content")
        previous_digest = previous.get("content_sha256")

        if previous_digest is None and isinstance(previous_content, str):
            previous_digest = content_sha256(previous_content)

        if (
            previous_digest == digest
            and isinstance(vector, list)
            and len(vector) == dimensions
        ):
            reused[chunk_id] = {
                **chunk,
                "content_sha256": digest,
                "embedding": vector,
            }
        else:
            pending.append({
                **chunk,
                "content_sha256": digest,
            })

    return reused, pending

def generate_embeddings():

    print("KAI is generating embeddings...", flush=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks available for embedding.")

    existing_data = {}

    if OUTPUT_FILE.exists():
        with OUTPUT_FILE.open("r", encoding="utf-8") as file:
            existing_data = json.load(file)

    reused, pending_chunks = partition_chunks_for_embedding(
        chunks,
        existing_data,
    )

    embedded_by_id = dict(reused)

    total_batches = (
        len(pending_chunks) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    print(
        f"Reusing {len(reused)} unchanged embeddings; "
        f"generating {len(pending_chunks)} new or changed embeddings.",
        flush=True,
    )

    for batch_number, start in enumerate(
        range(0, len(pending_chunks), BATCH_SIZE),
        start=1
    ):

        batch = pending_chunks[start:start + BATCH_SIZE]

        texts = [
            chunk["content"]
            for chunk in batch
        ]

        print(
            f"Processing batch {batch_number}/{total_batches} "
            f"({len(batch)} chunks)...",
            flush=True
        )

        response = client.models.embed_content(
            model=MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=DIMENSIONS
            )
        )

        vectors = response.embeddings

        if len(vectors) != len(batch):
            raise ValueError(
                "Embedding count does not match chunk count."
            )

        for chunk, vector in zip(batch, vectors):

            values = vector.values

            if values is None or len(values) != DIMENSIONS:
                raise ValueError(
                    f"Invalid embedding for {chunk['chunk_id']}"
                )

            embedded_by_id[chunk["chunk_id"]] = {
                **chunk,
                "embedding": values,
            }

        print(
            f"Completed batch {batch_number}.",
            flush=True
        )

        # Small delay between API requests
        if start + BATCH_SIZE < len(pending_chunks):
            time.sleep(1)

    embedded_chunks = [
        embedded_by_id[chunk["chunk_id"]]
        for chunk in chunks
    ]

    # ======================================
    # 4. SAVE EMBEDDINGS
    # ======================================

    output_data = {
        "embedding_model": MODEL,
        "dimensions": DIMENSIONS,
        "total_chunks": len(embedded_chunks),
        "chunks": embedded_chunks
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            output_data,
            file,
            indent=2,
            ensure_ascii=False
        )

    # ======================================
    # 5. DISPLAY RESULTS
    # ======================================

    print("\n========== KAI EMBEDDING RESULTS ==========\n")

    print("Embedding model:", MODEL)
    print("Total chunks:", len(embedded_chunks))
    print("Vector dimensions:", DIMENSIONS)
    print("Total batches:", total_batches)

    print("\nSaved:", OUTPUT_FILE)

    sample = embedded_chunks[0]

    print("\n========== SAMPLE EMBEDDING ==========\n")

    print("Chunk ID:", sample["chunk_id"])
    print("Document:", sample["document_title"])
    print("Vector length:", len(sample["embedding"]))
    print("First 5 values:", sample["embedding"][:5])


# ==========================================
# 6. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":
    generate_embeddings()
