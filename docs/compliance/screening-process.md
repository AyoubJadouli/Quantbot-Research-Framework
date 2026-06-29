# Screening Process

1. Select a policy mode.
2. For conditional mode, maintain `config/asset-screening.example.yaml` or an approved replacement.
3. Each asset entry must include authority/source, screening date, review expiry, status, stablecoin status, reason, evidence reference, and prohibited activity flags.
4. Expired, missing, ambiguous, or prohibited entries fail closed.
5. Changes require human review and audit entry; the LLM supervisor cannot alter screening.

Public-data universe scans may produce `needs_scholar_review` candidate lists to
help prioritize research. These lists are not an allowlist and must not be used
as approval without human evidence and screening expiry metadata.
