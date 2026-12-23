# Retrieval Baseline

**Date:** 2026-12-20  
**Dataset:** `evaluation/test_cases.json` (15 answerable cases)  
**Top K:** 7  
**Command:** `python -m evaluation.compare_bm25`

This baseline compares original BM25 with expanded BM25 on the same local
knowledge-base chunks and answerable test cases. It measures retrieval only;
it does not call Gemini or score generated answers.

| Metric | Original BM25 | Expanded BM25 | Change |
| --- | ---: | ---: | ---: |
| Precision@7 | 0.1619 | 0.1714 | +0.0095 |
| Recall@7 | 0.9778 | 1.0000 | +0.0222 |
| MRR | 0.9111 | 1.0000 | +0.0889 |
| Hit rate | 1.0000 | 1.0000 | 0.0000 |
| Document recall | 1.0000 | 1.0000 | 0.0000 |
| NDCG@7 | 0.9123 | 0.9946 | +0.0823 |

Expanded BM25 improved chunk recall, first-relevant ranking, and NDCG without
reducing hit rate or document recall. The production configuration now names
this strategy explicitly as `bm25_expanded`; `bm25` remains a compatible alias.

This is a retrieval baseline only. The end-to-end RAG baseline remains open
until semantic judging can complete without Gemini quota exhaustion.
