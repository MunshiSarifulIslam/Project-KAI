# Knowledge AI Intelligence (KAI)

KAI answers engineering questions from the MSI demo Wiki. A developer can
ask about token lifetime, ask when the BFF refreshes it, then follow a
citation to the exact section that defines the policy.

**[Run the local demo](docs/demo.md)** · [Architecture and data flows](docs/architecture.md) · [Evaluation results](evaluation/phase3_phase4_readiness.md)

![Ask KAI system architecture](docs/architecture.svg)

The demo uses fictional engineering documents. It runs locally with a
React Wiki, an Express route and a Python retrieval pipeline backed by
Gemini. The CLI is also available.

---

With Gemini quota exhausted, you can still [check the local index](docs/demo.md#check-the-index)
and [compare retrieval strategies offline](docs/demo.md#check-retrieval-without-gemini-requests).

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

The developer submits a natural-language question through the Wiki’s **Ask KAI** panel or the Python CLI.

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

### Request and index flows

Express starts a Python worker for each question. The worker resolves
follow-ups, searches the current local index and verifies the response.
The Wiki uses the cited document and section IDs to open the source.
A separate sync command refreshes the index when the Wiki changes.

See the [architecture guide](docs/architecture.md) for the question
sequence, the index publication diagram and the JSON contract.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| React, TypeScript and Tailwind CSS | Wiki navigation, chat and cited answers |
| Express | Local API and Python worker lifecycle |
| Python | Retrieval, generation, synchronization and evaluation |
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
├── docs/
│   ├── architecture.md
│   ├── architecture.svg
│   └── demo.md
├── wiki_bridge.py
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
│   ├── sync_wiki.py
│   ├── wiki_health.py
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
    ├── phase3_phase4_readiness.md
    ├── evaluate_rag.py
    ├── compare_bm25_rrf.py
    ├── semantic_judge.py
    ├── semantic_judge_contract.py
    ├── citation_grounding.py
    ├── retrieval_baseline.md
    └── ...
```

The tree above highlights the main components. Individual modules and test files may evolve as development continues.

---

## Getting Started

For the browser experience, follow the [two-project setup and demo walkthrough](docs/demo.md).
The steps below run the standalone Python CLI.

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
| `KAI_APP_MODEL` | `gemini-3.1-flash-lite` | Gemini model for query analysis, answer generation and evidence verification. Set to `gemini-3.5-flash-lite` for the current demo. Use `--model` to select both generation and judging during evaluation. |
| `KAI_TOP_K` | `7` | Number of top retrieval results selected. |

### Supported retrieval strategies

| Strategy | Description |
|---|---|
| `bm25` | Legacy alias with multi-query behavior when suggestions are supplied. |
| `bm25_expanded` | Expanded BM25 retrieval using the original question. |
| `bm25_rrf` | Multi-query BM25 with reciprocal rank fusion. |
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

Use the incremental sync command for a complete demo Wiki snapshot.
Preview additions, updates, deletions and embedding work first.

```bash
python -m retrieval.sync_wiki --dry-run
python -m retrieval.sync_wiki
```

The default endpoint is `http://localhost:3000/api/knowledge-corpus`.
Use `--url` for another complete corpus endpoint or `--input` for a
local JSON snapshot.

```bash
python -m retrieval.sync_wiki --input knowledge_base/knowledge_corpus.json --dry-run
```

Run the following check with the demo Wiki running and the local index
in sync. It fetches the live snapshot, copies the index into a temporary
directory, and simulates an edit, addition and deletion there. It checks
BM25 retrieval before and after restoring the snapshot. The test uses
Gemini embeddings for changed chunks. The optional answer check also
uses Gemini to verify the edited answer and its section citation.

```bash
python -m evaluation.verify_live_wiki_sync --check-answer
```

Sync compares stable page IDs and content and metadata fingerprints.
Unchanged chunk vectors are reused, including when only document metadata
changes. Pages absent from the incoming snapshot are removed. An empty
snapshot is refused unless `--allow-empty` is supplied. The endpoint must
return a complete snapshot for deletion detection to be safe.

The command stages and validates the corpus, chunks and index before
publishing. It replaces the retrieval index last and keeps a recovery
journal during publication. After an interrupted publication, the next
sync restores the previous snapshot before continuing. Dry runs do not
write files or call the embedding API. New or changed chunks require
`GEMINI_API_KEY`. Sync locking uses POSIX file locks on macOS and Linux.

The standalone rebuild commands remain available for manual development.
They write their outputs directly, so use the sync command when updating
an active index.

### Monitoring and recovery

Inspect the local index and recent operations without contacting Gemini
or the Wiki endpoint.

```bash
python -m retrieval.wiki_health
python -m retrieval.wiki_health --max-sync-hours 48 --max-document-days 120
```

The JSON report checks corpus, chunk and vector consistency, pending
publications, last successful sync age, document timestamps and recent
operational events. Exit codes are 0 for healthy, 1 for degraded and
2 for unhealthy. Document age is a review signal and does not establish
that a page is outdated.

If publication was interrupted, restore the journaled previous snapshot
under the sync lock.

```bash
python -m retrieval.wiki_health --recover
```

The next successful sync also performs journal recovery automatically.
Recovery refuses incomplete backups. Preserve the journal and backup
directory for manual investigation if recovery fails.

Sync attempts and CLI answer outcomes are recorded locally in
`knowledge_base/.kai-operations.jsonl`. The log rotates at approximately
1 MB and retains one previous file. Events contain counts, durations,
statuses and error types, without question text or Wiki content. The
health report summarizes up to 200 recent events. These local checks can
be run by a scheduler when deployment monitoring is added.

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
Select it with `KAI_RETRIEVAL_STRATEGY=bm25_rrf`. With
`bm25_expanded`, query suggestions are ignored and the original question
is searched once. The legacy `bm25` alias is available for direct API
callers and retains its previous behavior.

The offline comparison can be reproduced with
`python -m evaluation.compare_bm25_rrf`. On the 15 answerable sample
cases, expanded BM25 and RRF both scored 1.0000 for MRR and Recall@7.
Expanded BM25 scored 0.9946 NDCG@7 versus 0.9925 for RRF, so expanded
BM25 remains the default. The comparison uses deterministic synonym
variants as a proxy for generated queries. It does not establish how
RRF will perform with live query analysis. See
`evaluation/bm25_rrf_comparison.md` for per-case results.

---

## Answer Generation and Citations

KAI checks generated answers locally for citation placement and unknown
source IDs. If the check fails, it makes one corrective generation attempt
and keeps the revision when it reduces the number of issues and includes
a source reference or an explicit abstention. The response includes
`citation_coverage` with the remaining issues and repair status.
The CLI warns when placement issues remain.

This check uses sentence and list-item boundaries. It does not establish
whether a cited source supports a claim. The semantic judge evaluates
that separately. The runtime also checks each cited segment against the
source text in one Gemini verification request. The verifier selects
numbered excerpts from the cited chunks. KAI validates the references
and retries once when they are invalid. It allows one revision for unsupported
content, and verifies that revision before returning it. Partial answers
include a notice about missing evidence. If verification fails or is
unavailable, KAI returns an abstention and exposes the reason through the
`grounding` response field. Verification adds API latency and quota usage.
The RAG report also records fact coverage against the
test case's expected facts when the coverage judge returns valid results.
Invalid or incomplete judge output leaves coverage unavailable.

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

The [single-model baseline](evaluation/phase3_phase4_readiness.md#single-model-baseline)
completed all 16 cases on Gemini 3.5 Flash Lite. Fifteen passed (93.75%),
one failed and zero were blocked. RAG-012 passed both full runs on this
model. RAG-002 abstained despite retrieving the relevant refresh policy.
The [refresh recheck](evaluation/phase3_phase4_readiness.md#refresh-and-pull-request-investigation)
passed RAG-002 with 4/4 expected facts on 3.5 Flash Lite. Quota blocked
completion of the post-change suite. Fact coverage is reported separately.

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

Use `--model` to select the Gemini model for answer generation, evidence
verification, semantic judging and fact coverage for one evaluation run.
Keep results from different models in separate reports.

```bash
python -m evaluation.evaluate_rag --model gemini-3.5-flash-lite \
  --case RAG-008 --report evaluation/rag-008-flash-lite-report.json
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

The Gemini client retries temporary service errors and network failures up
to twice with backoff. Short rate limits use the existing rate-limit backoff.
Confirmed daily quota exhaustion stops requests for that model for the rest
of the process. A request that still fails is surfaced to the caller and a
semantic evaluation is reported as blocked when the judge cannot finish.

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
| Developer-facing UI | Local Wiki panel with follow-ups and section links |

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
- Expanded BM25 remains the default based on the offline comparison. Live RRF query-analysis performance remains unverified.
- End-to-end quality still needs a clean full run on the revised code. See `evaluation/phase3_phase4_readiness.md`.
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

**Status:** In progress. Retrieval selection and answer safeguards are
implemented. The full baseline is recorded. RAG-002 and answer completeness remain open. See
`evaluation/phase3_phase4_readiness.md` for results and Phase 4 readiness.

### Phase 4 — Enterprise Readiness

- Integrate a real enterprise Wiki.
- Implement user authentication.
- Connect document permissions to enterprise identity.
- Implement incremental Wiki synchronization.
- Track document versions and freshness.
- Add monitoring and failure recovery.

**Status:** In progress. Incremental demo Wiki synchronization and
document freshness metadata are implemented, along with local health
reporting, operational events and journal recovery. Deployment monitoring
and enterprise integration remain planned.

### Phase 5 — Product Experience

The local Wiki panel supports multi-turn questions, navigation to cited
sections and retrying failed requests. The [demo walkthrough](docs/demo.md)
covers setup and a two-turn example. See the [browser acceptance results](evaluation/phase3_phase4_readiness.md)
for the checks performed on the local demo.

**Status:** Local demo implemented. Deployment and operational workflows remain open.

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
