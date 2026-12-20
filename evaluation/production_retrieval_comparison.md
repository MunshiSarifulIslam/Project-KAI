# Production Retrieval Ranking Comparison

- Baseline: `ASPECT_AWARE`
- Candidate: `BM25_EXPANDED`
- Evaluated cases: 15
- Evaluation cutoff: @7
- Evaluation mode: Offline; no embedding or LLM API calls

## Aggregate Metrics

| Metric | ASPECT_AWARE | BM25_EXPANDED | Difference |
|---|---:|---:|---:|
| Top-1 Accuracy | 0.8667 | 1.0000 | +0.1333 |
| MRR | 0.9167 | 1.0000 | +0.0833 |
| NDCG@7 | 0.9299 | 0.9946 | +0.0647 |
| Recall@7 | 1.0000 | 1.0000 | +0.0000 |

## Per-Metric Improvements

| Metric | Improved | Regressed | Unchanged |
|---|---:|---:|---:|
| Top-1 Accuracy | 2 | 0 | 13 |
| MRR | 2 | 0 | 13 |
| NDCG@7 | 3 | 0 | 12 |
| Recall@7 | 0 | 0 | 15 |

## Per-Question Ranking Analysis

| Case | Baseline MRR | Candidate MRR | Baseline NDCG | Candidate NDCG | Baseline Top-1 | Candidate Top-1 | Ranking Changed |
|---|---:|---:|---:|---:|---:|---:|---|
| RAG-001 | 1.0000 | 1.0000 | 0.9675 | 1.0000 | 1 | 1 | Yes |
| RAG-002 | 1.0000 | 1.0000 | 0.9197 | 0.9197 | 1 | 1 | Yes |
| RAG-003 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1 | 1 | Yes |
| RAG-005 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1 | 1 | Yes |
| RAG-006 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1 | 1 | Yes |
| RAG-007 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1 | 1 | Yes |
| RAG-008 | 0.5000 | 1.0000 | 0.6309 | 1.0000 | 0 | 1 | Yes |
| RAG-009 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1 | 1 | Yes |
| RAG-010 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1 | 1 | Yes |
| RAG-011 | 0.2500 | 1.0000 | 0.4307 | 1.0000 | 0 | 1 | Yes |
| RAG-012 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1 | 1 | Yes |
| RAG-013 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1 | 1 | Yes |
| RAG-014 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1 | 1 | Yes |
| RAG-015 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1 | 1 | Yes |
| RAG-016 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1 | 1 | Yes |

## Ranking Differences

### RAG-001

- **ASPECT_AWARE:** MSI-AUTH-003_storage-policy_001, MSI-AUTH-003_cookie-attributes_001, MSI-AUTH-001_step-by-step-flow_001, MSI-AUTH-001_step-by-step-flow_002, MSI-AUTH-002_proactive-renewal_001, MSI-AUTH-002_token-lifetimes_001, MSI-AUTH-001_overview_001
- **BM25_EXPANDED:** MSI-AUTH-001_step-by-step-flow_002, MSI-AUTH-003_cookie-attributes_001, MSI-AUTH-003_storage-policy_001, MSI-AUTH-001_step-by-step-flow_001, MSI-ARCH-001_layered-architecture_002, MSI-AUTH-003_csrf-and-csp_001, MSI-AUTH-001_overview_001

### RAG-002

- **ASPECT_AWARE:** MSI-AUTH-002_proactive-renewal_001, MSI-AUTH-002_rotation-reuse-detection_001, MSI-AUTH-002_token-lifetimes_001, MSI-AUTH-001_step-by-step-flow_001, MSI-AUTH-001_step-by-step-flow_002, MSI-AUTH-003_storage-policy_001, MSI-AUTH-003_csrf-and-csp_001
- **BM25_EXPANDED:** MSI-AUTH-002_token-lifetimes_001, MSI-AUTH-002_rotation-reuse-detection_001, MSI-AUTH-002_proactive-renewal_001, MSI-AUTH-001_step-by-step-flow_002, MSI-AUTH-002_jwt-claims_001, MSI-API-002_query-audit-events_001, MSI-AUTH-001_step-by-step-flow_001

### RAG-003

- **ASPECT_AWARE:** MSI-AUTH-002_token-lifetimes_001, MSI-AUTH-002_proactive-renewal_001, MSI-AUTH-003_storage-policy_001, MSI-AUTH-001_step-by-step-flow_001, MSI-AUTH-001_step-by-step-flow_002, MSI-AUTH-002_rotation-reuse-detection_001, MSI-AUTH-003_csrf-and-csp_001
- **BM25_EXPANDED:** MSI-AUTH-002_token-lifetimes_001, MSI-AUTH-002_proactive-renewal_001, MSI-AUTH-001_step-by-step-flow_002, MSI-AUTH-002_jwt-claims_001, MSI-AUTH-002_rotation-reuse-detection_001, MSI-API-002_query-audit-events_001, MSI-AUTH-001_step-by-step-flow_001

### RAG-005

- **ASPECT_AWARE:** MSI-API-001_gateway-basics_001, MSI-API-001_error-envelope_001, MSI-AUTH-002_jwt-claims_001, MSI-SEC-003_threat-model-triggers_001, MSI-ARCH-001_layered-architecture_001, MSI-AUTH-001_overview_001, MSI-ARCH-001_layered-architecture_002
- **BM25_EXPANDED:** MSI-API-001_gateway-basics_001, MSI-API-001_error-envelope_001, MSI-API-001_pagination_001, MSI-DEV-001_trunk-based-workflow_001, MSI-AUTH-002_jwt-claims_001, MSI-SEC-003_threat-model-triggers_001, MSI-ARCH-001_layered-architecture_001

### RAG-006

- **ASPECT_AWARE:** MSI-API-001_pagination_001, MSI-API-002_list-workspace-projects_001, MSI-API-001_gateway-basics_001, MSI-AUTH-002_token-lifetimes_001, MSI-AUTH-003_csrf-and-csp_001, MSI-ARCH-001_ownership-rules_001, MSI-API-002_query-audit-events_001
- **BM25_EXPANDED:** MSI-API-001_pagination_001, MSI-API-001_gateway-basics_001, MSI-API-002_list-workspace-projects_001, MSI-AUTH-003_csrf-and-csp_001, MSI-API-001_error-envelope_001, MSI-ARCH-001_ownership-rules_001, MSI-AUTH-002_token-lifetimes_001

### RAG-007

- **ASPECT_AWARE:** MSI-ARCH-002_sync-vs-async_001, MSI-ARCH-001_ownership-rules_001, MSI-ARCH-001_layered-architecture_002, MSI-ARCH-002_distributed-tracing_001, MSI-ARCH-003_transactional-outbox_001, MSI-ARCH-001_layered-architecture_001, MSI-ARCH-003_recovery-objectives_001
- **BM25_EXPANDED:** MSI-ARCH-002_sync-vs-async_001, MSI-ARCH-002_distributed-tracing_001, MSI-ARCH-001_ownership-rules_001, MSI-ARCH-002_resilience-controls_001, MSI-API-002_query-audit-events_001, MSI-API-001_error-envelope_001, MSI-AUTH-003_cookie-attributes_001

### RAG-008

- **ASPECT_AWARE:** MSI-ARCH-002_sync-vs-async_001, MSI-ARCH-002_resilience-controls_001, MSI-ARCH-001_ownership-rules_001, MSI-ARCH-002_distributed-tracing_001, MSI-ARCH-001_layered-architecture_002, MSI-ARCH-001_layered-architecture_001, MSI-ARCH-003_transactional-outbox_001
- **BM25_EXPANDED:** MSI-ARCH-002_resilience-controls_001, MSI-API-003_delivery-retries_001, MSI-ARCH-002_sync-vs-async_001, MSI-ARCH-002_distributed-tracing_001, MSI-API-002_query-audit-events_001, MSI-ARCH-001_ownership-rules_001, MSI-API-001_gateway-basics_001

### RAG-009

- **ASPECT_AWARE:** MSI-SEC-001_classification-tiers_001, MSI-DEV-001_mandatory-repo-files_001, MSI-SEC-003_threat-model-triggers_001, MSI-ARCH-001_layered-architecture_002, MSI-AUTH-003_csrf-and-csp_001, MSI-ARCH-001_layered-architecture_001, MSI-SEC-002_vault-leases_001
- **BM25_EXPANDED:** MSI-SEC-001_classification-tiers_001, MSI-SEC-001_log-redaction_001, MSI-DEV-001_mandatory-repo-files_001, MSI-DEV-002_review-checklist_001, MSI-ARCH-001_layered-architecture_002, MSI-SEC-003_threat-model-triggers_001, MSI-API-001_pagination_001

### RAG-010

- **ASPECT_AWARE:** MSI-SEC-002_vault-leases_001, MSI-AUTH-002_proactive-renewal_001, MSI-ARCH-003_recovery-objectives_001, MSI-AUTH-002_token-lifetimes_001, MSI-SEC-001_classification-tiers_001, MSI-DEV-001_trunk-based-workflow_001, MSI-AUTH-002_rotation-reuse-detection_001
- **BM25_EXPANDED:** MSI-SEC-002_vault-leases_001, MSI-SEC-002_approved-primitives_001, MSI-DEV-001_trunk-based-workflow_001, MSI-ARCH-003_recovery-objectives_001, MSI-AUTH-001_bff-exchange-example_001, MSI-GOV-002_change-tiers_001, MSI-GOV-001_when-rfc-required_001

### RAG-011

- **ASPECT_AWARE:** MSI-SEC-001_classification-tiers_001, MSI-DEV-001_trunk-based-workflow_001, MSI-SEC-002_vault-leases_001, MSI-DEV-001_mandatory-repo-files_001, MSI-GOV-003_metadata-contract_001, MSI-GOV-003_stable-identifiers_001, MSI-DEV-003_test-pyramid_001
- **BM25_EXPANDED:** MSI-DEV-001_mandatory-repo-files_001, MSI-DEV-001_trunk-based-workflow_001, MSI-SEC-002_vault-leases_001, MSI-SEC-001_classification-tiers_001, MSI-DEV-003_test-pyramid_001, MSI-SEC-003_threat-model-triggers_001, MSI-AUTH-003_storage-policy_001

### RAG-012

- **ASPECT_AWARE:** MSI-DEV-002_pr-expectations_001, MSI-SEC-003_remediation-slas_001, MSI-DEV-001_trunk-based-workflow_001, MSI-GOV-001_when-rfc-required_001, MSI-DEV-002_review-checklist_001, MSI-SEC-002_vault-leases_001, MSI-DEV-001_mandatory-repo-files_001
- **BM25_EXPANDED:** MSI-DEV-002_pr-expectations_001, MSI-DEV-002_review-checklist_001, MSI-SEC-002_vault-leases_001, MSI-SEC-003_remediation-slas_001, MSI-DEV-001_trunk-based-workflow_001, MSI-API-001_gateway-basics_001, MSI-API-001_error-envelope_001

### RAG-013

- **ASPECT_AWARE:** MSI-DEV-003_canary-rollouts_001, MSI-API-002_create-deployment_001, MSI-GOV-003_metadata-contract_001, MSI-GOV-002_change-tiers_001, MSI-API-002_create-deployment_002, MSI-DEV-001_mandatory-repo-files_001, MSI-SEC-003_threat-model-triggers_001
- **BM25_EXPANDED:** MSI-DEV-003_canary-rollouts_001, MSI-API-002_create-deployment_001, MSI-GOV-002_change-tiers_001, MSI-DEV-003_test-pyramid_001, MSI-DEV-001_mandatory-repo-files_001, MSI-API-002_list-workspace-projects_001, MSI-API-002_create-deployment_002

### RAG-014

- **ASPECT_AWARE:** MSI-GOV-001_when-rfc-required_001, MSI-SEC-001_classification-tiers_001, MSI-GOV-002_change-tiers_001, MSI-DEV-002_review-checklist_001, MSI-SEC-003_threat-model-triggers_001, MSI-DEV-001_mandatory-repo-files_001, MSI-API-001_gateway-basics_001
- **BM25_EXPANDED:** MSI-GOV-001_when-rfc-required_001, MSI-SEC-001_classification-tiers_001, MSI-GOV-002_change-tiers_001, MSI-API-002_create-deployment_001, MSI-GOV-002_incident-severity-slas_001, MSI-ARCH-001_layered-architecture_002, MSI-DEV-001_mandatory-repo-files_001

### RAG-015

- **ASPECT_AWARE:** MSI-GOV-002_change-tiers_001, MSI-GOV-001_when-rfc-required_001, MSI-DEV-003_canary-rollouts_001, MSI-API-002_create-deployment_001, MSI-ARCH-003_recovery-objectives_001, MSI-SEC-003_remediation-slas_001, MSI-API-002_create-deployment_002
- **BM25_EXPANDED:** MSI-GOV-002_change-tiers_001, MSI-API-002_create-deployment_001, MSI-GOV-001_when-rfc-required_001, MSI-GOV-002_incident-severity-slas_001, MSI-API-001_gateway-basics_001, MSI-DEV-003_canary-rollouts_001, MSI-SEC-002_vault-leases_001

### RAG-016

- **ASPECT_AWARE:** MSI-GOV-002_incident-severity-slas_001, MSI-SEC-003_remediation-slas_001, MSI-GOV-002_change-tiers_001, MSI-DEV-002_pr-expectations_001, MSI-API-001_gateway-basics_001, MSI-ARCH-003_recovery-objectives_001, MSI-SEC-001_classification-tiers_001
- **BM25_EXPANDED:** MSI-GOV-002_incident-severity-slas_001, MSI-SEC-003_remediation-slas_001, MSI-GOV-002_change-tiers_001, MSI-DEV-002_pr-expectations_001, MSI-AUTH-001_bff-exchange-example_002, MSI-API-001_gateway-basics_001, MSI-AUTH-001_bff-exchange-example_001


## Interpretation

- Higher MRR means the first relevant chunk appears earlier.
- Higher NDCG means relevant chunks are ranked more effectively.
- Higher Top-1 accuracy means more questions have a relevant first result.
- Recall measures how many expected relevant chunks were retrieved.

These metrics evaluate retrieval ranking, not final answer correctness, citation grounding, or hallucination.
