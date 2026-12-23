# Knowledge AI Intelligence (KAI)

**An AI-powered, Wiki-grounded knowledge assistant for developers.**

KAI (Knowledge AI Intelligence) is a Python-based Retrieval-Augmented Generation (RAG) application that helps developers find answers from project and enterprise documentation.

Instead of relying only on a language model's general knowledge, KAI analyzes a developer's question, retrieves relevant Wiki content, and generates an answer grounded in the retrieved documentation with source citations.

The current implementation uses a sample enterprise Wiki for development and evaluation.

---

## Table of Contents

1. [Overview](#overview)
2. [Key Features](#key-features)
3. [How KAI Works](#how-kai-works)
4. [System Architecture](#system-architecture)
5. [Technology Stack](#technology-stack)
6. [Project Structure](#project-structure)
7. [Getting Started](#getting-started)
8. [Configuration](#configuration)
9. [Knowledge Base Management](#knowledge-base-management)
10. [Retrieval Strategies](#retrieval-strategies)
11. [Answer Generation and Citations](#answer-generation-and-citations)
12. [Permission-Aware Retrieval](#permission-aware-retrieval)
13. [Evaluation Framework](#evaluation-framework)
14. [Running KAI](#running-kai)
15. [Current Implementation Status](#current-implementation-status)
16. [Known Limitations](#known-limitations)
17. [Future Roadmap](#future-roadmap)
18. [Contributing](#contributing)

---

## Overview

Enterprise development teams maintain technical information across Wiki pages, API documentation, architecture documents, authentication guides, and engineering standards.

Developers often spend considerable time searching through these resources to find answers to project-specific questions.

KAI aims to simplify this process.

A developer can ask a natural-language question such as:

> How does authentication work and where are access and refresh tokens stored?

KAI analyzes the question, identifies the relevant documentation topics, retrieves relevant Wiki content, and generates a response supported by source references.

### Primary objectives

- Reduce the time developers spend searching technical documentation.
- Provide natural-language access to project knowledge.
- Generate answers grounded in available documentation.
- Provide traceable source citations.
- Reduce unsupported or hallucinated answers.
- Support permission-aware document retrieval.
- Establish an evaluation framework for measuring retrieval and answer quality.

---

## Key Features

### 1. Intelligent Query Analysis

KAI analyzes developer questions before retrieving documentation.

The query analyzer identifies:

- User intent.
- Whether Wiki retrieval is required.
- Relevant search queries.
- Whether the question can be handled without project-specific documentation.
- The reason behind the retrieval decision.

The query-analysis response is validated using a Pydantic model.

### 2. Multiple Retrieval Strategies

KAI supports configurable retrieval strategies:

- BM25 keyword retrieval.
- Expanded BM25 retrieval.
- Semantic retrieval.

The default strategy is `bm25_expanded`.

### 3. Multi-Query Retrieval

The retrieval pipeline supports multiple search queries generated during query analysis.

The multi-query retrieval implementation uses Reciprocal Rank Fusion (RRF) to combine rankings from multiple searches.

This helps retrieve relevant content when a developer's original wording differs from the terminology used in the Wiki.

### 4. Wiki-Grounded Answer Generation

KAI generates answers using retrieved Wiki content as supporting context.

The application is designed to avoid inventing project-specific information that is not supported by the available documentation.

### 5. Source Citations

Generated answers include source references such as:

`[S1]`, `[S2]`

Source information includes document titles, section headings, chunk identifiers, and source URLs.

### 6. Citation Grounding and Semantic Validation

KAI includes citation extraction and semantic grounding components to evaluate whether generated claims are supported by their cited documentation.

The semantic grounding labels include:

- `supported`
- `partially_supported`
- `contradicted`
- `unsupported`
- `unverifiable`

### 7. Incremental Embedding Generation

The embedding pipeline supports reuse of existing embeddings when the chunk ID, content hash, embedding model, and vector dimensions match.

This avoids regenerating embeddings unnecessarily when the knowledge base has not changed.

### 8. Permission-Aware Retrieval Hook

Retrieval and answer generation support an optional document allow-list.

Documents outside the allowed set can be excluded before ranking and before Wiki content is passed to the answer-generation stage.

Actual user authentication and enterprise permission resolution are not yet implemented.

### 9. Evaluation and Reporting

KAI includes an evaluation framework for:

- Retrieval quality.
- End-to-end RAG evaluation.
- Citation grounding.
- Semantic answer support.
- Selected test-case execution.
- Machine-readable JSON reports.

---

## How KAI Works

The application follows a retrieval-augmented generation workflow.

```mermaid
flowchart TD
    A["Developer Question"] --> B["Query Analysis"]
    B --> C{"Wiki Retrieval Required?"}
    C -->|No| D["Return Query Analysis Response"]
    C -->|Yes| E["Generate Search Queries"]
    E --> F["Retrieve Relevant Wiki Chunks"]
    F --> G["Rank and Select Context"]
    G --> H["Generate Grounded Answer"]
    H --> I["Extract and Validate Citations"]
    I --> J["Display Answer and Sources"]
```

### Step-by-step execution

**Step 1 — Developer Question**

The developer submits a natural-language question through the KAI command-line interface.

**Step 2 — Query Analysis**

The query analyzer uses Gemini to understand the question and determine whether project documentation is needed.

**Step 3 — Search Query Generation**

When Wiki retrieval is required, the analyzer prepares relevant search queries.

**Step 4 — Document Retrieval**

KAI searches the indexed knowledge base using the configured retrieval strategy.

**Step 5 — Ranking and Context Selection**

Relevant chunks are ranked and the top results are selected for answer generation.

**Step 6 — Answer Generation**

The answer generator uses the retrieved documentation as context to generate a Wiki-grounded response.

**Step 7 — Citation Grounding**

Citations are extracted and evaluated against the available source information. Semantic grounding evaluates whether claims are supported by the cited content.

**Step 8 — Response Delivery**

KAI displays the generated answer and its source information.

---

## System Architecture

KAI is organized into logical components.

| Component | Responsibility |
|---|---|
| Query Analysis | Understands developer questions and prepares search queries. |
| Knowledge Base | Stores the sample Wiki corpus and indexed knowledge. |
| Chunking | Splits Wiki content into retrieval-friendly chunks. |
| Embedding | Generates vector embeddings for knowledge chunks. |
| Retrieval | Finds relevant Wiki content using supported retrieval strategies. |
| Answer Generation | Generates responses using retrieved documentation. |
| Citation Grounding | Extracts claims and checks citation support. |
| Evaluation | Measures retrieval and answer quality. |
| Runtime Configuration | Loads and validates retrieval settings. |
| Gemini Client | Provides shared Gemini request and reliability handling. |

### RAG pipeline

KAI separates knowledge preparation from question answering.

**Knowledge preparation:**

```text
Wiki JSON
    |
    v
Document Processing
    |
    v
Chunking
    |
    v
Embedding Generation
    |
    v
Indexed Knowledge Base
```

**Question answering:**

```text
Developer Question
    |
    v
Query Analysis
    |
    v
Retrieval
    |
    v
Relevant Context
    |
    v
Answer Generation
    |
    v
Citation Grounding
    |
    v
Final Response
```

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Google Gemini | Query analysis and language-model capabilities |
| Google GenAI SDK | Gemini API integration |
| Gemini Embedding | Text embedding generation |
| Pydantic | Structured response validation |
| BM25 | Keyword-based information retrieval |
| Reciprocal Rank Fusion | Combining multi-query retrieval rankings |
| python-dotenv | Environment variable management |
| JSON | Sample Wiki corpus and evaluation data |

---

## Project Structure

The project is organized into application, retrieval, generation, evaluation, and knowledge-base components.

```text
Project-KAI/
│
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
│
├── core/
│   ├── gemini_client.py
│   └── runtime_config.py
│
├── knowledge_base/
│   ├── knowledge_corpus.json
│   └── embeddings.json
│
├── retrieval/
│   ├── chunking.py
│   ├── embed_chunks.py
│   ├── semantic_search.py
│   └── ...
│
├── generation/
│   ├── answer_generator.py
│   └── ...
│
└── evaluation/
    ├── evaluate_rag.py
    ├── compare_bm25.py
    ├── semantic_judge.py
    ├── semantic_judge_contract.py
    ├── citation_grounding.py
    ├── retrieval_baseline.md
    └── ...
```

The tree above highlights the main components. Individual modules and test files may evolve as development continues.

---

## Getting Started

### Prerequisites

- Python 3.11 recommended for the current development environment.
- A Google Gemini API key.
- Git.
- Internet access for Gemini API requests.

### 1. Clone the repository

```bash
git clone https://github.com/MunshiSarifulIslam/Project-KAI.git

cd Project-KAI
```

### 2. Create a virtual environment

```bash
python3.11 -m venv .venv
```

### 3. Activate the virtual environment

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

### 4. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure environment variables

Create a local `.env` file from the example:

```bash
cp .env.example .env
```

Add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Do not commit the `.env` file or expose your API key in source code.

### 7. Run KAI

```bash
python main.py
```

---

## Configuration

KAI supports runtime configuration through environment variables.

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | Required | Google Gemini API key. |
| `KAI_RETRIEVAL_STRATEGY` | `bm25_expanded` | Retrieval strategy used by the application. |
| `KAI_TOP_K` | `7` | Number of top retrieval results selected. |

### Supported retrieval strategies

| Strategy | Description |
|---|---|
| `bm25` | Standard BM25 keyword retrieval. |
| `bm25_expanded` | Expanded BM25 retrieval. |
| `semantic` | Semantic similarity-based retrieval. |

Example configuration:

```env
GEMINI_API_KEY=your_gemini_api_key

KAI_RETRIEVAL_STRATEGY=bm25_expanded
KAI_TOP_K=7
```

The runtime configuration validates the selected strategy and requires `KAI_TOP_K` to be a positive integer.

---

## Knowledge Base Management

KAI currently uses a sample enterprise Wiki stored in:

```text
knowledge_base/knowledge_corpus.json
```

The sample corpus represents fictional MSI Technologies engineering documentation.

It contains technical information across areas such as:

- Authentication and login.
- Access and refresh token lifecycle.
- Token storage and client security.
- REST API conventions.
- Platform API endpoints.
- Webhooks and event delivery.
- System architecture.
- Inter-service communication and resilience.

### Refresh the knowledge base

When the Wiki corpus changes, rebuild chunks and embeddings.

**Step 1 — Generate chunks**

```bash
python -m retrieval.chunking
```

**Step 2 — Generate or refresh embeddings**

```bash
python -m retrieval.embed_chunks
```

The embedding pipeline can reuse existing vectors when the relevant chunk content and embedding configuration remain unchanged.

Changed chunks and embeddings generated with a different model or vector dimensionality are regenerated.

---

## Retrieval Strategies

Retrieval is responsible for finding the most relevant Wiki chunks for a developer's question.

### BM25 Retrieval

BM25 is a keyword-based ranking algorithm.

It considers factors such as term frequency, inverse document frequency, and document length.

It is useful when the question contains terminology that also appears in the Wiki.

### Expanded BM25 Retrieval

Expanded BM25 improves keyword retrieval by expanding the search terms used to find relevant documentation.

It is currently the default configured retrieval strategy.

### Semantic Retrieval

Semantic retrieval uses vector embeddings to identify content based on meaning rather than relying only on exact keyword matches.

### Multi-Query Retrieval and RRF

KAI also includes multi-query retrieval using Reciprocal Rank Fusion.

The pipeline:

1. Receives the original developer question and generated search queries.
2. Retrieves candidate chunks for each query.
3. Merges duplicate chunks using their chunk identifiers.
4. Combines rankings using RRF.
5. Selects the final candidate chunks.

RRF helps combine multiple ranked lists without requiring their original scores to be directly comparable.

The multi-query implementation should be evaluated independently against the configured expanded-BM25 baseline before selecting a final production strategy.

---

## Answer Generation and Citations

The answer-generation component uses retrieved Wiki content to prepare a grounded response.

KAI provides source references so that developers can identify the documentation behind an answer.

Example citation format:

```text
[S1]
[S2]
```

The source information includes:

- Source ID.
- Document title.
- Section heading.
- Chunk ID.
- Source URL.

### Citation grounding

Citation grounding checks whether generated claims are associated with valid sources and whether the supporting evidence is sufficient.

The semantic grounding component evaluates claim support using the following labels:

| Label | Meaning |
|---|---|
| `supported` | The cited evidence supports the claim. |
| `partially_supported` | The evidence supports only part of the claim. |
| `contradicted` | The evidence conflicts with the claim. |
| `unsupported` | The available evidence does not support the claim. |
| `unverifiable` | The claim cannot be verified from the available source information. |

This process helps identify answers that contain unsupported statements or invalid source references.

---

## Permission-Aware Retrieval

KAI supports an optional `allowed_document_ids` allow-list in the retrieval and answer-generation pipeline.

The allow-list is designed to restrict which documents can be used for answering a question.

The filtering is applied:

1. Before retrieval ranking.
2. Before Wiki content is included in the answer-generation context.

An empty allow-list returns no chunks.

### Current implementation boundary

The current CLI does not authenticate users or resolve enterprise permissions.

A future authenticated Wiki or API integration must:

1. Authenticate the requesting user.
2. Resolve the user's document permissions.
3. Build the allowed document ID list.
4. Pass the list into the retrieval and answer-generation pipeline.

The allow-list is a permission-filtering hook, not a complete enterprise authorization system.

---

## Evaluation Framework

KAI includes an evaluation framework to assess retrieval quality and end-to-end answer quality.

### 1. Retrieval Evaluation

Retrieval evaluation measures how effectively the retrieval pipeline finds relevant documentation.

The retrieval comparison can be executed locally:

```bash
python -m evaluation.compare_bm25
```

This comparison does not require Gemini API calls.

The retrieval baseline is documented in:

```text
evaluation/retrieval_baseline.md
```

Metrics used in retrieval evaluation include:

- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
- Hit Rate
- Document Recall
- Normalized Discounted Cumulative Gain (NDCG@K)

The retrieval-only baseline must not be treated as an end-to-end RAG evaluation result.

### 2. End-to-End RAG Evaluation

The RAG evaluator tests the complete question-answering pipeline.

It evaluates answer generation and semantic grounding in addition to retrieval.

List available evaluation cases:

```bash
python -m evaluation.evaluate_rag --list-cases
```

Run selected cases:

```bash
python -m evaluation.evaluate_rag --case RAG-001,RAG-004
```

Run selected cases and save a JSON report:

```bash
python -m evaluation.evaluate_rag \
  --case RAG-001,RAG-004 \
  --report evaluation/rag-report.json
```

Run the complete evaluation suite:

```bash
python -m evaluation.evaluate_rag
```

### 3. Evaluation Status

Evaluation results distinguish between:

| Status | Meaning |
|---|---|
| `passed` | The test case satisfies the configured evaluation requirements. |
| `failed` | The test case does not satisfy the requirements. |
| `blocked` | Evaluation could not complete because of a blocking condition, such as API quota exhaustion. |

For answerable questions, semantic grounding is part of the final evaluation gate.

A semantic judge failure or unavailable semantic result must not be silently treated as a successful grounding result.

### 4. API Quota Considerations

End-to-end evaluation uses Gemini for answer generation and semantic judging.

Consequently, a full evaluation run can consume significant API quota.

Recommended workflow:

1. List available cases first.
2. Run offline tests where possible.
3. Run selected live cases.
4. Review the generated report.
5. Run the complete suite when API quota is available.

Daily quota exhaustion is different from an ordinary evaluation failure. A blocked run should be reported as blocked rather than interpreted as a failed model-quality test.

### 5. Live Semantic Judge Test

The live semantic judge test makes a Gemini API request:

```bash
python -m evaluation.test_semantic_judge_live
```

Use it only when API access and quota are available.

---

## Running KAI

Start the application:

```bash
python main.py
```

Example interaction:

```text
========================================
       KAI - KNOWLEDGE AI INTELLIGENCE
========================================

Ask KAI your developer question:
> How does authentication work and where are access and refresh tokens stored?

KAI is analyzing the query...
```

KAI then analyzes the question, retrieves relevant Wiki documentation, and generates an answer with source information when Wiki retrieval is required.

---

## Current Implementation Status

The following table distinguishes implemented capabilities from areas that still require additional engineering.

| Area | Status |
|---|---|
| Sample Wiki ingestion | Implemented |
| Document chunking | Implemented |
| Embedding generation | Implemented |
| Incremental embedding reuse | Implemented |
| Query analysis | Implemented |
| BM25 retrieval | Implemented |
| Expanded BM25 retrieval | Implemented |
| Semantic retrieval | Implemented |
| Multi-query RRF retrieval | Implemented |
| Grounded answer generation | Implemented |
| Citation extraction and grounding | Implemented |
| Semantic claim evaluation | Implemented |
| Selective RAG evaluation | Implemented |
| JSON evaluation reporting | Implemented |
| Runtime retrieval configuration | Implemented |
| Document allow-list filtering | Implemented as a hook |
| Enterprise user authentication | Pending |
| Real enterprise Wiki integration | Pending |
| Enterprise permission resolution | Pending |
| Production deployment | Pending |
| Developer-facing UI | Pending |

Implementation status describes the available code and components. It does not mean every live Gemini evaluation or production integration has been completed and verified.

---

## Known Limitations

The current version is a development-stage RAG application.

Known boundaries include:

- The knowledge base currently uses sample enterprise Wiki documentation.
- Gemini API access is required for query analysis and model-based answer generation.
- API rate limits and daily quotas can interrupt live evaluation.
- The CLI does not implement enterprise user authentication.
- The document allow-list must be supplied by a future permission-resolution layer.
- Retrieval strategies require further comparative evaluation before a final production choice.
- End-to-end evaluation results should be established through a completed run with successful semantic judging.
- Production monitoring, deployment, and enterprise Wiki synchronization remain future work.

---

## Future Roadmap

### Phase 1 — Core RAG Pipeline

- Wiki ingestion.
- Chunking and embedding generation.
- Query analysis.
- Retrieval strategies.
- Answer generation.
- Source citations.

**Status:** Implemented.

### Phase 2 — Evaluation and Reliability

- Citation grounding.
- Semantic answer validation.
- Evaluation reporting.
- API rate-limit handling.
- Incremental embedding generation.
- Permission-aware retrieval hooks.
- Offline regression coverage.
- Verified end-to-end evaluation baseline.

**Status:** In progress.

### Phase 3 — Retrieval and Answer Quality

- Compare expanded BM25 and multi-query RRF.
- Improve retrieval ranking.
- Improve answer completeness.
- Improve citation precision.
- Strengthen unsupported-answer handling.
- Select the final retrieval strategy based on evaluation evidence.

**Status:** Planned.

### Phase 4 — Enterprise Readiness

- Integrate a real enterprise Wiki.
- Implement user authentication.
- Connect document permissions to enterprise identity.
- Implement incremental Wiki synchronization.
- Track document versions and freshness.
- Add monitoring and failure recovery.

**Status:** Planned.

### Phase 5 — Product Experience

- Developer-facing interface.
- Conversation context.
- Source navigation.
- User feedback.
- Deployment and operational workflows.

**Status:** Planned.

---

## Contributing

Contributions and improvements are welcome.

When contributing:

1. Follow the existing project structure.
2. Avoid duplicating existing modules or functionality.
3. Keep retrieval, generation, and evaluation responsibilities separated.
4. Add regression tests for behavior changes.
5. Avoid unnecessary live Gemini calls during offline testing.
6. Do not commit API keys or other secrets.
7. Document changes to runtime configuration and evaluation behavior.

---

## Repository

**GitHub:**  
https://github.com/MunshiSarifulIslam/Project-KAI

**Default branch:** `main`

---

## Project Vision

KAI aims to become an intelligent knowledge assistant that connects developers with trusted engineering documentation.

The long-term objective is to make enterprise technical knowledge easier to discover, understand, and use — while maintaining source traceability, permission boundaries, and reliable answer quality.

**Knowledge AI Intelligence — Turning enterprise knowledge into accessible intelligence.**