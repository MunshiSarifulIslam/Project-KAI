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

The run preceded a fix for uncited introductory sentences and additional
instructions on preserving source categories. A focused recheck of the
four failed cases passed 4/4, with no blocked cases. Its local report is
`evaluation/rag-phase3-recheck-report.json`. A fresh full run is needed
before declaring the revised Phase 3 baseline verified. The focused
results cannot be combined with the earlier full run as a single run.

The full run's fact-coverage judge reported 19 of 38 expected facts
covered across the 13 answerable cases with usable coverage results.
Coverage was unavailable for RAG-001 and RAG-013. Fact coverage is
currently reported as a diagnostic and does not determine pass/fail.
Review the missing facts and judge behavior before setting a threshold.

Phase 3 remains open. The offline regression modules passed, but live
answer quality and unnecessary abstention still require validation.
The next validation step is a full run on the revised code, followed by
review of fact coverage and any remaining semantic failures.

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
