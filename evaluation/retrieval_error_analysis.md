# KAI Retrieval Error Analysis

This report analyzes existing retrieval evaluation results.
No embeddings or LLM responses were regenerated.

## RAG-001: Where does our application store authentication tokens?

Expected relevant chunks: 3

### SEMANTIC
- First relevant chunk rank: 1
- Relevant chunks retrieved: 3/3
- Missing relevant chunks: None
- Error categories: None

### HYBRID
- First relevant chunk rank: 1
- Relevant chunks retrieved: 2/3
- Missing relevant chunks: MSI-AUTH-003_cookie-attributes_001
- Error categories: MISSING_RELEVANT_CHUNKS, INCOMPLETE_MULTI_CHUNK_COVERAGE

### BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 2/3
- Missing relevant chunks: MSI-AUTH-003_cookie-attributes_001
- Error categories: MISSING_RELEVANT_CHUNKS, INCOMPLETE_MULTI_CHUNK_COVERAGE

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 3/3
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 2/3
- Missing relevant chunks: MSI-AUTH-003_cookie-attributes_001
- Error categories: MISSING_RELEVANT_CHUNKS, INCOMPLETE_MULTI_CHUNK_COVERAGE

### ASPECT_AWARE
- First relevant chunk rank: 1
- Relevant chunks retrieved: 3/3
- Missing relevant chunks: None
- Error categories: None

### Semantic vs Expanded BM25
- Semantic first relevant rank: 1
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 3/3
- Expanded BM25 coverage: 3/3

## RAG-002: How does automatic access token refresh work in our application?

Expected relevant chunks: 2

### SEMANTIC
- First relevant chunk rank: 1
- Relevant chunks retrieved: 2/2
- Missing relevant chunks: None
- Error categories: None

### HYBRID
- First relevant chunk rank: 1
- Relevant chunks retrieved: 2/2
- Missing relevant chunks: None
- Error categories: None

### BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 2/2
- Missing relevant chunks: None
- Error categories: None

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 2/2
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 2/2
- Missing relevant chunks: None
- Error categories: None

### ASPECT_AWARE
- First relevant chunk rank: 1
- Relevant chunks retrieved: 2/2
- Missing relevant chunks: None
- Error categories: None

### Semantic vs Expanded BM25
- Semantic first relevant rank: 1
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 2/2
- Expanded BM25 coverage: 2/2

## RAG-003: What is the maximum lifetime of an access token?

Expected relevant chunks: 1

### SEMANTIC
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### HYBRID
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### ASPECT_AWARE
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### Semantic vs Expanded BM25
- Semantic first relevant rank: 1
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 1/1
- Expanded BM25 coverage: 1/1

## RAG-005: What API versioning conventions does our API gateway follow?

Expected relevant chunks: 1

### SEMANTIC
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### HYBRID
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### ASPECT_AWARE
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### Semantic vs Expanded BM25
- Semantic first relevant rank: 1
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 1/1
- Expanded BM25 coverage: 1/1

## RAG-006: How does pagination work in our REST APIs?

Expected relevant chunks: 1

### SEMANTIC
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### HYBRID
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### ASPECT_AWARE
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### Semantic vs Expanded BM25
- Semantic first relevant rank: 1
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 1/1
- Expanded BM25 coverage: 1/1

## RAG-007: When should we use synchronous communication versus asynchronous communication between services?

Expected relevant chunks: 1

### SEMANTIC
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### HYBRID
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### ASPECT_AWARE
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### Semantic vs Expanded BM25
- Semantic first relevant rank: 1
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 1/1
- Expanded BM25 coverage: 1/1

## RAG-008: What resilience mechanisms are defined for inter-service communication?

Expected relevant chunks: 1

### SEMANTIC
- First relevant chunk rank: 2
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: INCORRECT_TOP_RANKING

### HYBRID
- First relevant chunk rank: 2
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: INCORRECT_TOP_RANKING

### BM25
- First relevant chunk rank: 3
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: INCORRECT_TOP_RANKING

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 3
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: INCORRECT_TOP_RANKING

### ASPECT_AWARE
- First relevant chunk rank: 2
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: INCORRECT_TOP_RANKING

### Semantic vs Expanded BM25
- Semantic first relevant rank: 2
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 1/1
- Expanded BM25 coverage: 1/1

## RAG-009: What are the data classification tiers and how should sensitive information be handled?

Expected relevant chunks: 1

### SEMANTIC
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### HYBRID
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### ASPECT_AWARE
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### Semantic vs Expanded BM25
- Semantic first relevant rank: 1
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 1/1
- Expanded BM25 coverage: 1/1

## RAG-010: How are Vault leases managed in our secrets management process?

Expected relevant chunks: 1

### SEMANTIC
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### HYBRID
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### ASPECT_AWARE
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### Semantic vs Expanded BM25
- Semantic first relevant rank: 1
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 1/1
- Expanded BM25 coverage: 1/1

## RAG-011: Which files are mandatory in an engineering repository?

Expected relevant chunks: 1

### SEMANTIC
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### HYBRID
- First relevant chunk rank: 4
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: INCORRECT_TOP_RANKING

### BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### ASPECT_AWARE
- First relevant chunk rank: 4
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: INCORRECT_TOP_RANKING

### Semantic vs Expanded BM25
- Semantic first relevant rank: 1
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 1/1
- Expanded BM25 coverage: 1/1

## RAG-012: What are the expectations for a pull request before it can be reviewed or merged?

Expected relevant chunks: 1

### SEMANTIC
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### HYBRID
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### ASPECT_AWARE
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### Semantic vs Expanded BM25
- Semantic first relevant rank: 1
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 1/1
- Expanded BM25 coverage: 1/1

## RAG-013: How does the engineering team perform a canary rollout?

Expected relevant chunks: 1

### SEMANTIC
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### HYBRID
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25
- First relevant chunk rank: 3
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: INCORRECT_TOP_RANKING

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### ASPECT_AWARE
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### Semantic vs Expanded BM25
- Semantic first relevant rank: 1
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 1/1
- Expanded BM25 coverage: 1/1

## RAG-014: When is an RFC required for an engineering or architecture change?

Expected relevant chunks: 1

### SEMANTIC
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### HYBRID
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### ASPECT_AWARE
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### Semantic vs Expanded BM25
- Semantic first relevant rank: 1
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 1/1
- Expanded BM25 coverage: 1/1

## RAG-015: What are the different production change tiers and how are changes classified?

Expected relevant chunks: 1

### SEMANTIC
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### HYBRID
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### ASPECT_AWARE
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### Semantic vs Expanded BM25
- Semantic first relevant rank: 1
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 1/1
- Expanded BM25 coverage: 1/1

## RAG-016: What are the incident severity levels and their response SLAs?

Expected relevant chunks: 1

### SEMANTIC
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### HYBRID
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### BM25_EXPANDED
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### SEMANTIC_BM25
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### ASPECT_AWARE
- First relevant chunk rank: 1
- Relevant chunks retrieved: 1/1
- Missing relevant chunks: None
- Error categories: None

### Semantic vs Expanded BM25
- Semantic first relevant rank: 1
- Expanded BM25 first relevant rank: 1
- Semantic coverage: 1/1
- Expanded BM25 coverage: 1/1

# Aggregate Strategy Error Summary

| Strategy | Cases | Top-1 misses | Missing relevant chunks | Complete coverage |
|---|---:|---:|---:|---:|
| SEMANTIC | 15 | 1 | 0 | 15 |
| HYBRID | 15 | 2 | 1 | 14 |
| BM25 | 15 | 2 | 1 | 14 |
| BM25_EXPANDED | 15 | 0 | 0 | 15 |
| SEMANTIC_BM25 | 15 | 1 | 1 | 14 |
| ASPECT_AWARE | 15 | 2 | 0 | 15 |

# Interpretation

- A top-1 miss means the first retrieved chunk was not relevant.
- Missing relevant chunks means at least one expected chunk was absent from the top 7.
- Complete coverage means every expected chunk appeared in the top 7.
- These categories describe observed ranking behavior; they do not independently prove the underlying cause.
