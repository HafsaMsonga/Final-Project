# Implemented dictionary and lineage
The original supplied contract is preserved verbatim in data_dictionary.csv. There are eight source tables; features and actions are derived tables. actions is not fabricated before model training.

| Output field | Source and operation | Missingness/validation |
|---|---|---|
| household_id, decision_date | Household key plus fixed 2025-09-30 snapshot | Unique composite key; split/join only |
| group_id, region, route_cluster, remote_flag | Roster many-to-one join to groups | Require matched group; check region consistency |
| days_since_activity | Decision minus latest past customer-initiated event known by decision | Null means no known past customer event; never zero-fill by default |
| attendance_90d | Mean attended over known, nonmissing mentorship events in preceding 90 days | Null means no observed nonmissing attendance |
| savings_frequency_90d | Mean saved over nonmissing savings events in preceding 90 days | Observed savings-event share, not events/day; absent/unknown remains null |
| attendance_unknown, savings_unknown | Count null flags in otherwise eligible historical events | Do not count unknown as nonattendance/non-saving |
| target_inactive_90d | No customer-initiated event in next 90 days | Label only account holders at decision with observation_end >= horizon end |
| has_account | Opened by decision, not closed by decision | False enters separate onboarding view |
| target_unknown | observation_end absent or before horizon end | Exclude from supervised training |
| visit_slots | Capacity table by week_start + route_cluster | Nonnegative integer; unavailable implies zero |

`received_at` gates mentorship/activity feature availability, while `event_date` defines historical windows. Savings has no receipt field in the supplied dictionary; its event dates are assumed available when dated. This limitation requires a receipt timestamp in a live implementation. Account/roster snapshots are assumed current at decision. No future target fields enter training X. A new production ingestion contract must version these source snapshots.

Training output contains only household_id, decision_date, five historical features and target_inactive_90d. Sensitive/audit fields stay separate. capacity is validated now for later ranking but does not create recommendations in Module 3. Quarantine retains reason codes for correction; conflicting entity keys stop the build rather than arbitrarily selecting a row. Twelve core pandas checks and separate source checks run before GX validation. Source and output hashes appear in validation_report.json.
