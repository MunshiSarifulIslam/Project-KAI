# Knowledge AI Intelligence (KAI)

KAI is a Python Wiki assistant that retrieves project documentation and
generates answers with source citations. The repository currently uses a
sample enterprise Wiki in `knowledge_base/`.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and set `GEMINI_API_KEY`.

The sample retrieval settings are:

| Variable | Default | Accepted values |
| --- | --- | --- |
| `KAI_RETRIEVAL_STRATEGY` | `bm25_expanded` | `bm25_expanded`, `bm25`, `semantic` |
| `KAI_TOP_K` | `7` | Any positive integer |

## Refresh the sample knowledge base

After updating `knowledge_base/knowledge_corpus.json`, rebuild chunks and
embeddings:

```bash
python -m retrieval.chunking
python -m retrieval.embed_chunks
```

The embedding step reuses vectors when the chunk ID, content hash, embedding
model, and vector dimensions match. Changed chunks and vectors created with a
different model or dimensionality are regenerated. For older embedding files
without hashes, the pipeline computes the digest from the stored chunk text
and reuses matching vectors; it writes the hash into the refreshed output.

## Permission-aware retrieval hook

Retrieval and answer generation accept an optional `allowed_document_ids`
allow-list. Filtering happens before ranking and before Wiki text enters the
answer prompt. Passing an empty allow-list returns no chunks. The sample CLI
does not authenticate users and leaves the allow-list unset; an authenticated
Wiki/API integration must derive the list from the caller's permissions and
pass it to `generate_answer`.

## Run KAI

```bash
python main.py
```

## Run RAG evaluation

List cases without calling Gemini:

```bash
python -m evaluation.evaluate_rag --list-cases
```

Run selected cases and write a JSON summary:

```bash
python -m evaluation.evaluate_rag --case RAG-001,RAG-004 \
  --report evaluation/rag-report.json
```

With no `--case` option, the evaluator runs the full suite. RAG evaluation
uses Gemini for answer generation and semantic judging, so it consumes API
quota. The retrieval comparison is local and does not call Gemini:

```bash
python -m evaluation.compare_bm25
```

## Evaluation notes

- `evaluation/retrieval_baseline.md` records the current retrieval-only
  expanded-BM25 comparison.
- The end-to-end RAG baseline is separate and should only be frozen after a
  complete run with successful semantic judging.
- Focused offline checks are available as `python -m evaluation.test_<name>`
  modules; `evaluation.test_semantic_judge_live` makes a live Gemini call.
