# Phase 3 validation and Phase 4 readiness

## Retrieval and answer quality

Expanded BM25 remains the default. The offline comparison on 15 answerable
sample questions found equal MRR and Recall@7 for expanded BM25 and RRF.
Expanded BM25 had slightly higher NDCG@7. RRF used deterministic query
variants, so the comparison does not measure live query-analysis output.
See [the comparison](bm25_rrf_comparison.md).

The answer path checks citation placement and verifies cited evidence.
It allows a bounded revision for unsupported content and abstains when
verification cannot complete. This introduces a dependency on Gemini
availability and quota. The verification model can still make mistakes.

## Validation results

The full run recorded in the local
`evaluation/rag-phase3-validated-report.json` used expanded BM25, top-k 7,
and Gemini 3.1 Flash Lite for generation and judging. It completed all
16 cases with 12 passed, 4 failed and none blocked (75% pass rate).
RAG-002 and RAG-014 failed after abstaining. RAG-006 and RAG-007 failed
independent semantic judging. Their failures involved endpoint scope and
the grouping of asynchronous use cases.

A focused recheck of those four cases passed after revisions. The
focused results are separate from the full run.

## Release evaluation after live Wiki sync

The revised suite used expanded BM25 with seven results and Gemini
3.1 Flash Lite for generation and independent semantic judging. The local
report is `evaluation/rag-phase3-release-report.json`.

| Cases | Outcome |
| --- | --- |
| RAG-001 through RAG-007 | 7 passed, including the weather abstention |
| RAG-008 | Daily Gemini quota exhausted during semantic judging |
| RAG-009 through RAG-016 | 8 blocked before an answer could be generated |

The run completed 7 of 16 cases (43.75%). All seven completed cases
passed. The nine blocked cases were evaluated separately below.
A separate offline retrieval check found all 18 expected chunks within
the top seven results across all 15 answerable questions. The first
result was relevant in each case.

| Case | Expected facts covered |
| --- | --- |
| RAG-001 and RAG-002 | Judge excerpts failed verbatim validation |
| RAG-003 | 2/3 |
| RAG-004 | Out-of-scope question, no expected facts |
| RAG-005 | 0/3 |
| RAG-006 | 1/2 |
| RAG-007 | 3/3 |

The four scored answers covered 6 of 11 expected facts. Coverage is
diagnostic. RAG-003 omitted the exposure rationale. RAG-005 described
major versions in URL paths, breaking changes and the deprecation window.
The expected facts focus on general policy compliance. Review these
criteria against the Wiki before using coverage as a release threshold.

## Follow-up with Gemini 3.5 Flash Lite

All nine previously blocked cases completed using expanded BM25 at k=7.
Eight passed and RAG-012 failed. The local report is
`evaluation/rag-phase3-remaining-35-report.json`. The model override was
applied to generation, evidence verification, semantic judging and fact
coverage for this process.

| Case | Outcome | Facts covered |
| --- | --- | --- |
| RAG-008 | Passed | 2/3 |
| RAG-009 | Passed | 3/3 |
| RAG-010 | Passed | 2/3 |
| RAG-011 | Passed | 1/2 |
| RAG-012 | Failed | 0/3 |
| RAG-013 | Passed | 1/3 |
| RAG-014 | Passed | 3/3 |
| RAG-015 | Passed | Unavailable |
| RAG-016 | Passed | Unavailable |

The coverage judge reported 12 of 20 expected facts across seven usable
scores. RAG-015 and RAG-016 lacked valid verbatim evidence excerpts.
RAG-012 retrieved the expected pull-request guidelines and chunk, then
abstained before semantic verification. The report records zero verification
attempts. Inspect the draft and citation placement before changing retrieval.

The two runs cover all 16 cases across two models. A consistent release
baseline still requires the full suite on one model.

```bash
python -m evaluation.evaluate_rag --model gemini-3.5-flash-lite --case RAG-008,RAG-009,RAG-010,RAG-011,RAG-012,RAG-013,RAG-014,RAG-015,RAG-016 --report evaluation/rag-phase3-remaining-35-report.json
```

## Phase 4 scope

The demo uses a local sample corpus. User authentication and
identity-derived allow-lists are outside the current demo scope. The
existing optional document filter remains available for callers that
provide an allow-list.

The corpus already includes document `pageId` and `lastUpdated` values,
and the incremental embedding step reuses vectors for unchanged text.
The chunk output does not currently carry `lastUpdated`. Corpus ingestion
is a fixed-count localhost fetch, and the chunk and embedding scripts
write their output files directly.

## Recommended implementation order

1. Add incremental corpus synchronization with stable document IDs,
   content hashes, update timestamps, deletion detection and a dry run.
2. Propagate version and freshness metadata to chunks and source
   responses. Preserve existing IDs for unchanged content.
3. Stage and validate updated artifacts before replacing the active
   index. Preserve the previous index if ingestion or embedding fails.
4. Add sync and request diagnostics for failures, last successful sync,
   and stale documents. Test interrupted updates and recovery.

The demo now includes incremental sync, freshness metadata, local health
reporting, bounded operational events and journal recovery. The health
command is `python -m retrieval.wiki_health`. Use `--recover` to restore
a journaled publication. Remote deployment monitoring remains open.

These steps can use the demo Wiki endpoint. Enterprise identity and
permissions can be revisited when the project connects to a real
enterprise Wiki.

## Phase 5 local demo acceptance

The local Wiki passed a two-turn Chrome check using Gemini 3.5 Flash Lite
through Express and the Python bridge. The access-token lifetime answer
gave 15 minutes. The follow-up “When does the BFF refresh it?” resolved
the token reference and identified the threshold below 120 seconds.
The citation opened the Wiki's `token-lifecycle#proactive-renewal` section.

Browser checks with simulated responses covered five viewport widths
from 320 to 1440 pixels, cancellation, retry, conversation history,
section navigation, keyboard dismissal and starting a new chat. Four
API checks rejected blank or oversized questions, malformed history
and a foreign origin. TypeScript, the production build, 10 Wiki tests
and 27 offline Python modules completed successfully.

The first live attempt failed on the previous model. A subsequent follow-up
encountered a Gemini server error. Query analysis now uses the shared retry
client. Set `KAI_APP_MODEL=gemini-3.5-flash-lite` in the local Python
environment to reproduce the successful application configuration.
RAG-012 and the single-model evaluation baseline remain open.
