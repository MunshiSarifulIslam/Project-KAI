# How Ask KAI answers a Wiki question

A developer can ask “How long does an access token last?”, follow up with
“When does the BFF refresh it?”, and open the second answer’s citation.
The browser remembers the exchange. Python resolves the follow-up and
searches the local index again. The source of the refresh rule is the
Wiki section retrieved for the second turn.

![Wiki panel and CLI connecting to Python retrieval, Gemini and the local index](architecture.svg)

The two Gemini boxes represent calls to the same external service.
The default search reads text from the local index. The sync job requests
embeddings for new or changed text. Semantic search also embeds the query.
The [diagram source](architecture.dot) can be rendered with
`dot -Tsvg docs/architecture.dot -o docs/architecture.svg`.

## One question through the system

```mermaid
sequenceDiagram
    actor Reader
    participant Panel as Ask KAI
    participant API as Express
    participant Worker as Python worker
    participant Index as Local index
    participant Model as Gemini
    Reader->>Panel: Send question
    Panel->>API: POST /api/kai with question and recent turns
    API->>Worker: Start wiki_bridge.py and send JSON on stdin
    Worker->>Model: Resolve references and decide whether to search
    Model-->>Worker: Query analysis
    alt Wiki evidence required
        Worker->>Index: Rank permitted chunks
        Index-->>Worker: Top results
        alt Evidence available
            Worker->>Model: Draft answer from numbered sources
            Model-->>Worker: Answer with inline citations
            Worker->>Worker: Check source IDs and sentence coverage
            Worker->>Model: Check claims against numbered excerpts
            Model-->>Worker: Evidence references and coverage
            Worker->>Worker: Validate references and decide what to return
        else No results
            Worker->>Worker: Abstain
        end
    else Outside Wiki scope
        Worker->>Worker: Explain scope
    end
    Worker-->>API: JSON on stdout
    API-->>Panel: Answer, status and cited sections
    Reader->>Panel: Open citation
    Panel->>Panel: Resolve article and section locally
```

The sequence shows the usual successful path. The response can also be
partial, abstain for insufficient evidence, or report that verification
was unavailable. A citation repair and an evidence revision are separately
bounded. A valid excerpt reference establishes where the excerpt came
from. Semantic support still depends on model judgment.

## Request and response contract

The Wiki panel (`src/components/KaiPanel.tsx`)
keeps chat history in memory. A refresh or **New chat** clears it.
Up to three recent verified or partial turns go to query analysis. The
current question and each history field are limited to 2,000 characters.
An example follow-up request to `POST /api/kai` looks like this.

```json
{
  "question": "When does the BFF refresh it?",
  "history": [
    {
      "question": "How long does an access token last?",
      "answer": "An access token lasts at most 15 minutes [S1]."
    }
  ]
}
```

[wiki_bridge.py](../wiki_bridge.py) returns an answer, a grounding status
and cited source metadata. Source IDs restart for each response.
The Wiki looks up the document and section IDs in its article collection.
This example shows the shape of a verified response.

```json
{
  "answer": "The BFF initiates refresh when less than 120 seconds remain [S1].",
  "status": "verified",
  "sources": [
    {
      "source_id": "S1",
      "document_id": "MSI-AUTH-002",
      "section_id": "proactive-renewal",
      "section_heading": "Proactive BFF Renewal & Logout Revocation",
      "document_title": "Access Token & Refresh Token Lifecycle"
    }
  ]
}
```

The Express route accepts local requests and runs one Python worker at a
time. It returns HTTP 400 for invalid questions or history, 403 for
disallowed origins or hosts, 429 when busy and 503 for worker failures.
It terminates a disconnected worker and sets a four-minute timeout.
The CLI calls the same [Python pipeline](../main.py) directly.

## From an article edit to a searchable index

```mermaid
flowchart TD
    W["Complete Wiki snapshot"] --> V{"Valid pages, sections and counts?"}
    V -->|No| Stop["Reject snapshot and keep current index"]
    V -->|Yes| P["Compare page IDs, metadata and content hashes"]
    P --> D{"Dry run?"}
    D -->|Yes| Show["Report changes and embedding work"]
    D -->|No| C["Chunk incoming pages and omit deleted pages"]
    C --> R["Reuse compatible unchanged vectors"]
    C --> E["Embed new or changed chunks"]
    R --> S["Validate and stage the complete snapshot"]
    E --> S
    S --> B["Back up active files and write recovery journal"]
    B --> I["Publish corpus and chunks, then replace the index"]
    I -->|Success| Done["Remove journal and record success"]
    I -->|Interrupted| Recover["Restore backups under the sync lock"]
```

The [sync command](../retrieval/sync_wiki.py) reads a complete snapshot.
A missing document means deletion. Preview the plan before publishing.
The Wiki may show an edit before KAI knows about it. A successful sync
makes it available to subsequent requests. The local sync timestamp and
the Wiki's article update timestamp measure different events.

## Data boundaries

- The sample Wiki contains fictional engineering documentation. The demo
  has no user sign-in. The optional document filter relies on the caller
  supplying allowed document IDs.
- Python sends questions, eligible history and retrieved evidence to
  Gemini as needed. The browser receives the answer and cited metadata.
  Store the API key in the Python project's local environment.
- The [operations log](../core/operations.py) records timing, outcomes
  and counts. CLI output and evaluation logs can include questions,
  answers and source excerpts.
- The live evaluator runs generation and independent claim checks.
  It bypasses the browser and Express. The default expanded BM25
  evaluation also bypasses the application's query-analysis step.
  See the [validation results](../evaluation/phase3_phase4_readiness.md).
