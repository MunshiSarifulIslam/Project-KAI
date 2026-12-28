# Run the Ask KAI demo

Use the MSI Engineering Wiki to demonstrate a cited answer, a follow-up
and the underlying article in about three minutes. Gemini response times
vary. The [architecture guide](architecture.md) explains each step.

## Choose a demo path

| Available resources | What you can demonstrate |
| --- | --- |
| Wiki and existing local index, Gemini quota exhausted | Browse the [token policy](http://localhost:3000/docs/authentication-identity/token-lifecycle#proactive-renewal), inspect index health and run the offline retrieval comparison. |
| Wiki, local index and available Gemini quota | Ask questions, resolve a follow-up and open the evidence behind the answer. |

Start with the local setup and index check below. If Gemini is unavailable,
skip the live chat and use the [offline checks](#check-retrieval-without-gemini-requests).

## Start locally

Use a Mac or Linux machine with Python 3.11, Node.js 22.12+ and npm.
The examples assume two sibling directories, `Project-KAI` and
`msi-technologies-engineering-wiki`. The Express worker uses the POSIX
path `.venv/bin/python` and the sync lock uses `fcntl`.

In the Project-KAI directory, prepare Python. Existing installations
can activate their virtual environment and skip dependency installation.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

Set `GEMINI_API_KEY` in the Python project's `.env`. The local acceptance
run used `KAI_APP_MODEL=gemini-3.5-flash-lite`. Availability depends on
your project quota. Keep credentials out of browser code and version control.

In another terminal, start the Wiki from its project directory.

```bash
npm ci
npm run dev
```

If the projects are in different locations, set `KAI_ROOT` to the absolute
Python project path in the Wiki terminal before starting the server.
Express starts the Python worker on demand. Open [the Wiki](http://localhost:3000)
using the local HTTP address.

## Check the index

In the activated Python terminal, inspect the complete snapshot first.

```bash
python -m retrieval.sync_wiki --dry-run
python -m retrieval.wiki_health
```

The tested snapshot contained 18 documents and 49 chunks. Counts can
change as articles evolve. Check the deletion list against intentional
edits. If the index is missing or the snapshot has expected changes,
run the following commands after reviewing the preview.

```bash
python -m retrieval.sync_wiki
python -m retrieval.wiki_health
```

A sync can consume embedding quota. A health check reads local files.
A healthy local index alone cannot confirm that the Wiki or Gemini is
reachable.

## Demonstrate the workflow

| Action | What to check |
| --- | --- |
| Open **Ask KAI** and enter “What is the maximum lifetime of an access token?” | The sample policy sets a 15-minute hard cap. Look for an inline source link. |
| Ask “When does the BFF refresh it?” | KAI resolves “it” to the access token and gives the threshold below 120 seconds. |
| Open the follow-up citation | The [renewal section](http://localhost:3000/docs/authentication-identity/token-lifecycle#proactive-renewal) explains the threshold. |
| Reopen **Ask KAI** | Both turns remain visible. Each turn has its own source links. |
| Select **New chat** and ask about tomorrow's weather | KAI should decline to answer from the engineering Wiki. |

The sample questions use the fictional MSI corpus. Check the source if
the answer differs. A partial answer identifies an evidence gap. A
verification outage can also prevent KAI from returning an answer.

## Resolve common demo issues

| Symptom | Check |
| --- | --- |
| Wiki loads but Ask KAI fails | Start Express with `npm run dev`, check `KAI_ROOT`, and run `python main.py` in the activated Python environment to isolate the worker. |
| HTTP 403 | Open the panel at `http://localhost:3000` on the host machine. |
| HTTP 429 from Express | Wait for the other local question to finish. The bridge permits one request at a time. |
| Gemini reports daily quota exhaustion | Check the project quota for the selected model. Short retries cannot restore a daily allowance. |
| A cited article has changed | Preview the current snapshot and sync the intended updates. |
| Health reports a pending journal | Run `python -m retrieval.wiki_health --recover` and inspect the resulting report before publishing the next snapshot. |

## Check retrieval without Gemini requests

From the Python project with its environment activated, run these commands.
The comparison writes a temporary report so the saved baseline stays intact.

```bash
python -m evaluation.compare_bm25_rrf --output /tmp/kai-retrieval-review.md
python -m evaluation.evaluate_rag --list-cases
```

The demo snapshot has 16 questions including one out-of-scope question.
Across the 15 answerable questions, expanded BM25 retrieved all 18
expected chunks within the first seven results. The first result was
relevant for every answerable question. Open the [per-case comparison](../evaluation/bm25_rrf_comparison.md)
to inspect the rankings. These metrics describe retrieval only.

## Reproduce the live evaluation

The [validation record](../evaluation/phase3_phase4_readiness.md) covers
two runs. Seven cases passed on 3.1 Flash Lite before quota blocked nine.
The 3.5 Flash Lite recheck passed eight of those nine. RAG-012 retrieved
the pull-request guidelines and declined to answer. A full run on a
single model is still pending.

When Gemini quota is available, start with RAG-012. A full evaluation
can make many calls for generation, verification and individual claim
judgments. Run the second command when you have quota for all 16 cases.
Choose a fresh report filename for each run to preserve earlier results.

```bash
python -m evaluation.evaluate_rag --model gemini-3.5-flash-lite --case RAG-012 --report evaluation/rag-demo-pr-report.json
python -m evaluation.evaluate_rag --model gemini-3.5-flash-lite --report evaluation/rag-demo-baseline-report.json
```

Keep the model, case set, index and retrieval settings consistent when
comparing runs. Check the blocked count before interpreting a pass rate.
The [project README](../README.md) covers retrieval options, access
filtering and the evaluation components.
