
# Semantic Grounding Annotation Guidelines

## 1. supported

Use when the supplied evidence supports all meaningful factual components of the claim.

Equivalent wording and semantic paraphrases are acceptable.

## 2. partially_supported

Use when:
- At least one meaningful factual component of the claim is supported.
- One or more other meaningful components are missing or unverified.
- The supported component is relevant to the actual claim.

Do not require every detail to be supported for this label.

Example:
Claim: The BFF refreshes every user's access token exactly once per hour.

Evidence: The BFF initiates token refresh when the access token TTL falls below 120 seconds.

Reason: The refresh behaviour is supported, but the hourly frequency and every-user scope are not established.

## 3. contradicted

Use when the supplied evidence explicitly conflicts with a meaningful factual component of the claim.

Do not classify missing information as contradiction.

## 4. unsupported

Use when the evidence does not establish any meaningful factual component of the claim and does not explicitly contradict it.

Do not use unsupported when a meaningful part of the claim is positively established by the evidence.

## 5. unverifiable

Use when the source is absent, empty, corrupted, or otherwise insufficient to make a reliable judgment.

## General annotation rules

1. Evaluate the meaning of claims, not exact wording.
2. Break compound claims into meaningful factual components.
3. Distinguish supported components from missing components.
4. Do not infer details that the source does not establish.
5. Do not treat missing information as contradictory evidence.
6. Apply the same definitions consistently across all gold cases.
7. Record a concise rationale explaining why the selected label applies.
