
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

client = None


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

def embed_batch(texts):
    """Request document vectors only when new text actually needs embedding."""
    global client
    if client is None:
        if not API_KEY:
            raise ValueError("GEMINI_API_KEY not found in .env")
        client = genai.Client(api_key=API_KEY)
    response = client.models.embed_content(
        model=MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=DIMENSIONS,
        ),
    )
    return [vector.values for vector in response.embeddings]


def build_embedding_data(chunks, existing_data, embed_batch_fn=None):
    """Build a complete index in memory, reusing unchanged compatible vectors."""
    if not chunks:
        raise ValueError("No chunks available for embedding.")
    embed_batch_fn = embed_batch_fn or embed_batch
    reused, pending = partition_chunks_for_embedding(chunks, existing_data)
    embedded = dict(reused)
    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start:start + BATCH_SIZE]
        vectors = embed_batch_fn([chunk["content"] for chunk in batch])
        if len(vectors) != len(batch):
            raise ValueError("Embedding count does not match chunk count.")
        for chunk, vector in zip(batch, vectors):
            if not isinstance(vector, list) or len(vector) != DIMENSIONS:
                raise ValueError(f"Invalid embedding for {chunk['chunk_id']}")
            embedded[chunk["chunk_id"]] = {**chunk, "embedding": vector}
        if embed_batch_fn is embed_batch and start + BATCH_SIZE < len(pending):
            time.sleep(1)
    return {
        "embedding_model": MODEL,
        "dimensions": DIMENSIONS,
        "total_chunks": len(chunks),
        "chunks": [embedded[chunk["chunk_id"]] for chunk in chunks],
    }


def generate_embeddings():
    print("KAI is generating embeddings...", flush=True)
    with INPUT_FILE.open("r", encoding="utf-8") as file:
        chunks = json.load(file)
    existing = {}
    if OUTPUT_FILE.exists():
        with OUTPUT_FILE.open("r", encoding="utf-8") as file:
            existing = json.load(file)
    output = build_embedding_data(chunks, existing)
    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)
    print(f"Saved {output['total_chunks']} embeddings to {OUTPUT_FILE}")


# ==========================================
# 6. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":
    generate_embeddings()
