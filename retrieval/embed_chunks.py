
import json
import os
import time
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

    embedded_chunks = []

    total_batches = (
        len(chunks) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for batch_number, start in enumerate(
        range(0, len(chunks), BATCH_SIZE),
        start=1
    ):

        batch = chunks[start:start + BATCH_SIZE]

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

            embedded_chunk = {
                **chunk,
                "embedding": values
            }

            embedded_chunks.append(embedded_chunk)

        print(
            f"Completed batch {batch_number}.",
            flush=True
        )

        # Small delay between API requests
        if start + BATCH_SIZE < len(chunks):
            time.sleep(1)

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
