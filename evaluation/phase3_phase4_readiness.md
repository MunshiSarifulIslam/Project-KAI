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

The two runs cover all 16 cases across two models. The subsequent
[single-model baseline](#single-model-baseline) evaluates every case together.

```bash
python -m evaluation.evaluate_rag --model gemini-3.5-flash-lite --case RAG-008,RAG-009,RAG-010,RAG-011,RAG-012,RAG-013,RAG-014,RAG-015,RAG-016 --report evaluation/rag-phase3-remaining-35-report.json
```

## Single-model baseline

The revised run completed **16 of 16 cases** with **15 passed, one failed
and zero blocked (93.75%)**. It used Gemini 3.5 Flash Lite for generation,
evidence verification, semantic judging and fact coverage. Retrieval used
expanded BM25 with seven results. The pass criteria were held fixed.

| Run | Passed | Failed | Blocked |
| --- | ---: | ---: | ---: |
| Focused RAG-012 recheck | 1 | 0 | 0 |
| First full run | 13 | 1 | 2 |
| Separate retry of the two blocked cases | 1 | 1 | 0 |
| Revised full run used as baseline | 15 | 1 | 0 |

RAG-012 passed the focused check and both full runs. Its earlier
abstention did not recur. The focused check supported all seven judged
claims and cited all eight checked segments. Coverage varied across the
three attempts (1/3, unavailable, 0/3). The expected fact about providing
context to reviewers still merits review.

The first full run split a cookie description into separate claims.
“This cookie” lost its identifier when judged in isolation. RAG-001 failed
that check. RAG-002 and RAG-007 were blocked at verification and judging
respectively. The separate retry passed RAG-002 and failed RAG-007 for
mixing event examples with long-running workflows. The revised prompt
asks for exact identifiers within each claim. RAG-001 and RAG-007 passed
in the revised suite. Model variability limits causal conclusions.

**RAG-002 baseline failure.** Both expected refresh chunks were retrieved.
The system abstained before evidence verification, with zero verification
attempts. The [follow-up investigation](#refresh-and-pull-request-investigation) covers the citation path.
The successful separate retry is excluded from the revised baseline.

| Case | First full run | Revised full run | Revised fact coverage |
| --- | --- | --- | --- |
| RAG-001 | failed | passed | 4/4 |
| RAG-002 | blocked | failed | 0/4 |
| RAG-003 | passed | passed | 1/3 |
| RAG-004 | passed | passed | Out of scope |
| RAG-005 | passed | passed | 0/3 |
| RAG-006 | passed | passed | 0/2 |
| RAG-007 | blocked | passed | Unavailable |
| RAG-008 | passed | passed | 2/3 |
| RAG-009 | passed | passed | 3/3 |
| RAG-010 | passed | passed | 2/3 |
| RAG-011 | passed | passed | 1/2 |
| RAG-012 | passed | passed | 0/3 |
| RAG-013 | passed | passed | 3/3 |
| RAG-014 | passed | passed | 3/3 |
| RAG-015 | passed | passed | 3/3 |
| RAG-016 | passed | passed | Unavailable |

Across the 13 answerable cases with valid coverage evidence, the fact
judge marked 22 of 39 expected facts covered. RAG-007 and RAG-016 lacked
valid verbatim quotes. RAG-004 tests abstention. Coverage is diagnostic
and is excluded from the pass criteria.

Reproduce the baseline in a new report file with the following command.

```bash
python -m evaluation.evaluate_rag --model gemini-3.5-flash-lite --report evaluation/rag-35-baseline-reproduction-report.json
```

The local JSON files are `evaluation/rag-single-model-35-report.json` and
`evaluation/rag-35-revised-baseline-report.json`. Git excludes generated
reports. The table preserves both full runs for comparison.

## Refresh and pull-request investigation

### RAG-002

Both refresh chunks were present when the previous run abstained. The
unsupported status with zero verifier attempts identifies the local
citation gate. The old report only checked the final abstention. The
rejected draft was unavailable, so its specific citation error cannot
be reconstructed. A traced live generation produced a valid cited answer
on the first attempt.

The original draft received introduction cleanup while a repaired
draft could still fail placement on an uncited lead before a cited
list. Both repair paths now apply the same cleanup. Repair instructions
identify uncited segments and invalid IDs. The answer still has to pass
citation and evidence validation. The offline regression in
`evaluation/test_answer_quality.py` exercises a refresh draft with a
repaired introduction and checks that the cited steps reach verification.

The focused Gemini 3.5 Flash Lite check passed. Its fact score was
unavailable because the judge did not provide a verbatim quote. The
subsequent suite on the same model passed RAG-002 with 4/4 facts.
The answer covered the threshold below 120 seconds, coordination per
session, the Redis mutex and the refresh-token exchange.

### RAG-012

The earlier 0/3 score came from the completeness judge. The original
criteria overlap and include a context requirement that the referenced
Wiki section does not state explicitly. The focused recheck scored 1/3
with valid evidence. The underlying fact list and pass criteria stayed
fixed.

| Expected fact | Diagnosis from the focused recheck |
| --- | --- |
| Follow documented guidelines | The answer lists specific rules without an explicit general compliance statement. The judge marked this missing. |
| Provide sufficient context for reviewers | The source recommends focused changes under 400 net lines and defines the review window. A general author context requirement is absent from the cited guidelines. |
| Satisfy review requirements before merge | The judge accepted the cited CI vulnerability gate as evidence. The answer also identified blocking comments. |

The Wiki's `MSI-DEV-002_pr-expectations_001` and
`MSI-DEV-002_review-checklist_001` provide concrete regression targets
for a future versioned rubric. Distinguish review turnaround, scope,
blocking comments and reviewer checks when comparing answer completeness.
The existing scores retain their original rubric.

### Run records

The local reports include per-fact coverage judgments and verbatim excerpts
when available. The draft citation diagnostics contain counts, invalid
IDs and repair outcomes. A judge excerpt that fails validation makes
coverage unavailable for that case. A quota block leaves the case open.

| Model | Passed | Failed | Blocked | Local JSON file in `evaluation/` |
| --- | ---: | ---: | ---: | --- |
| gemini-3.5-flash-lite | 5 | 0 | 11 | `rag-refresh-review-full-report.json` |
| gemini-3.1-flash-lite | 0 | 0 | 16 | `rag-refresh-review-31-full-report.json` |
| gemini-3.6-flash | 0 | 1 | 15 | `rag-refresh-review-36-full-report.json` |
| gemini-3-flash-preview | 2 | 1 | 13 | `rag-refresh-review-preview-full-report.json` |

All attempts used the same 16 cases and expanded BM25 at seven results.
Daily quota exhaustion interrupted each run. Service availability also
interfered with evidence checks. The previous single-model baseline
remains the last complete comparison. RAG-001 failed independent semantic
judging on 3.6 Flash.

In the preview run, RAG-002 started with one uncited segment. Citation
repair removed that issue. Verification then rejected the answer and the
revision did not reach a second verification. The final repair prompt now
provides the exact claim text alongside each verifier index and label.
The corresponding offline test in `evaluation/test_evidence_verifier.py`
requires the revised response to be verified before delivery. This last
change awaits live validation.

After quota renewal use a fresh file to keep the run comparable.

```bash
python -m evaluation.evaluate_rag --model gemini-3.5-flash-lite --report evaluation/rag-refresh-confirmation-report.json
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
The [single-model baseline](#single-model-baseline) records the remaining RAG-002 failure.
