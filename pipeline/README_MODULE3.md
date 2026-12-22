# Module 3 execution and handoff

## Continuity
Authoritative inputs: Hafsa_Msonga_Module_2_DREAMS_Report.docx (14 Nov 2026) and DREAMS_Module_2_Technical_Pack.zip supplied by the learner. The report plans synthetic profiles, decision-date features and human-reviewed outreach. This revision uses its seed 42 and eight input types: households, groups, mentorship, accounts, activity, observations, capacity and savings. Model-generated actions remain Module 4/5.

## Reproduce (Python 3.12)
```
pip install -r requirements-module3.txt
python -m pytest -q
python -m src.dag_prefect
```
Use pinned requirements-module3.txt for this implemented pipeline. requirements.txt is the broader Module 2 proposed cloud/model environment. requirements-lock.txt records the local environment for diagnosis and includes unrelated preinstalled packages. Prefect starts a temporary local server. Environments with a SOCKS proxy may need localhost proxy exemption. No external Prefect account is needed.

## Actual evidence
- Seed 42, 6,000 unique fictional households, 200 groups.
- 12 pandas quality checks, 6 GX expectations and 14 unit tests pass.
- 3,715 labelled account holders; 342 account holders with unknown follow-up; 1,943 onboarding households.
- 12 exact roster duplicates and 8 exact mentor-event duplicates removed; 3 invalid events quarantined with reason.
- 20 route-week capacity records, simulated weekly k=85, including inaccessible routes with zero slots.
- Prefect completes extract, transform, GX, Fairlearn and release tasks. release_ready.json is written only after these complete; it is not permission for operational use.
- Actual GX HTML Data Docs: docs/gx_data_docs/index.html. The inserted evidence visual is rendered from saved GX JSON, not a browser screenshot.

## Inputs and outputs
Eight generated source CSVs refresh when the DAG runs. Proposed live cadence is documented in the slide notes. household_features_DEMO.csv is a restricted staging/audit table. training_DEMO.csv is the minimal supervised table; drop household_id and decision_date from model X and use them for splitting only. Protected sex/age/geography fields remain outside this feature matrix. Missing historical feature values remain missing and need training-fold-only imputation in Module 4. Onboarding, protected audit, capacity and quarantine have separate exports.

Feature cutoff: 2025-09-30. Features only use earlier events; mentor/account events must have arrived by cutoff. Target: no customer-initiated activity during [cutoff, cutoff+90 days). Account presence and complete observation are both required for a label. The generated extract assumes availability by cutoff+100 days, covering simulated reporting delays. Event-time and receipt-time tests prevent leakage. Unknown follow-up is never assigned inactivity. attendance_90d and savings_frequency_90d are shares among observed, nonmissing events, not counts or household coverage rates.

## Docker
```
docker build -t dreams-module3 .
docker run --rm dreams-module3
```
Dockerfile supplied with matching Python 3.12 and pinned direct dependencies. Docker engine unavailable here; image build/run is unverified.

## Submission evidence still needed
The supplied Module 2 report and pack themselves mark the live GitHub link and board pending. Add this code to that repository and insert its real URL into slide 11. Keep generated records outside Git under the supplied .gitignore. Capture a literal browser screenshot from the actual GX HTML Data Docs if required. Confirm the final institutional AI disclosure form and course policy. The synthetic design aligns with the supplied Module 2 plan; no independent assessor approval is asserted.

## Later modules
No scoring, model performance or causal impact is claimed. Module 4 must compare models at the same k, use time-based household-disjoint validation and check subgroup FNR gaps. Module 5 implements reviewed actions and dashboard feedback. Azure Data Factory, Blob, PostgreSQL, Entra and deployment remain architecture proposals.
