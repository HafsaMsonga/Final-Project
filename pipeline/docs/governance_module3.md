# Module 3 governance and privacy
Status: local synthetic prototype. No bank extract, live policy enforcement or model approval is claimed. The supplied Module 2 privacy checklist remains authoritative for future live use.

| Asset | Proposed access | Prototype retention |
|---|---|---|
| Raw CSV and quarantine | Steward/learner, authorised assessor | Assessment plus 90 days |
| Minimal training features | Authorised analyst/assessor | Assessment plus 90 days |
| Protected-attribute audit | M&E and compliance | Assessment plus 90 days |
| Local pipeline audit logs | Compliance/IT reviewer | Assessment plus 90 days |
| Published aggregates | Suppress cells below ten | Owner-approved retention |

Course retention needs may override prototype deletion only after documented review. Operational retention needs a separate owner/protection-lead decision; these are not statutory periods.

Each generated/raw read, transformation output, GX audit, Fairlearn audit and release marker logs UTC time, actor role, asset, action and row count where relevant. Source/output SHA-256 hashes support lineage. Logs contain no individual record values. External file-system reads are not captured. Production requires central immutable storage-access logs, real actor identity, least privilege, encryption, managed keys and denied-read events.

Generated IDs are fictional. PII fields are dropped before joins/exports. For live use, replace original IDs with keyed HMAC tokens, isolate the key/lookup and restrict linkage. Pseudonymisation is not irreversible anonymisation, and sensitive attributes or combinations can still identify people. Protected fields remain outside X; audit geography/remoteness despite their exclusion from this minimal feature file.

Fairlearn counts sample groups and label availability. Verified population denominators are unavailable, so no claim of representative sampling or predictive fairness is justified. A >10 percentage point availability gap or subgroup <30 triggers investigation; unresolved live harms require human review. Module 4 preserves the primary FNR-gap review threshold >0.10, with counts/uncertainty and cells below ten suppressed in public outputs. No automated lending is permitted.

Sources: supplied Msonga (2026) Module 2 report and privacy checklist; NIST AI RMF (2023). Live legal applicability, sharing, hosting and cross-border safeguards require a protection-lead review.
