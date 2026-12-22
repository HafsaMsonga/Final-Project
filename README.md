# DREAMS financial inclusion and mentorship analytics
Hafsa Msonga | BAN6800 integrated capstone | 20 December 2026

**Synthetic demonstration only.** The frozen candidate is NOT APPROVED for operational deployment, lending, automatic outreach or eligibility. The data is fictional; no actual beneficiary records belong in this repository.

## Evidence and continuity
Evidence files are retained separately in the academic submission package, not in this public repository.
- `evidence/module2_documents/`: data dictionary, project backlog, RAID and architecture.
- `pipeline/`: revised Module 3 seed-42 eight-source pipeline, raw/processed DEMO data, tests, Prefect/GX/Fairlearn logs.
- `model/`: Module 4 frozen candidate, model card, fairness reports, tracked runs, notebook, original FastAPI source and tests.
- `dashboard/`: original Module 5 dashboard, exact frozen model, original API adapter and outputs.
- `monitoring/`: new baseline checks, Streamlit monitoring view, optional Evidently later-cohort adapter and candidate-only MLflow retraining.
- `evidence/final_integration_tests.txt`: newly run three tests; `monitoring/status.json`: recalculated baseline and hash evidence.
- `governance/`: final acceptance, explanation-store and incident framework.

Module 3 earlier seed-6800 output is superseded by the November 25 seed-42 version. SHA-256 training hash 9eacd5741a0641a2482b89111f02842c87210ac3722e8aa81e10cb28d91e429d matches M3, M4 and M5; M4/M5 frozen model hash is 61adf39b16b6774d91f86d8d74f051fd157f3a81e62b563f48078d13ca416389. 6,000 demo rows, 3,715 labelled, 743 held out; 61/85 identified, 10.6 pp age FNR gap. Do not promote.

## Local verification (Python 3.12)
Install the pinned model requirements in a clean environment; for dashboard use dashboard/requirements.txt. Install matching pipeline requirements separately if necessary.
```sh
python -m pip install -r model/requirements.txt
python -m unittest discover -s tests -v
python monitoring/check.py
cd model
python -m pytest -q
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```
From the repository root in other terminals:
```sh
cd dashboard
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.port 8501
```
```sh
python -m streamlit run monitoring/app.py --server.port 8502
```
API documentation http://127.0.0.1:8000/docs; POST /predict; stakeholder dashboard http://127.0.0.1:8501; monitoring http://127.0.0.1:8502. These are local addresses, not public hosted links.
To inspect MLflow: from model/ run `python -m src.restore_tracking` then `mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000`. Capture the actual experiment and registered candidate screenshots after opening.
Docker: `docker compose build` then `docker compose up -d api dashboard monitoring`. Run `docker compose run --rm pipeline` for a separate reproducible pipeline; it does not automatically overwrite the frozen model inputs. CI definition in .github/workflows/ci.yml. Docker and CI are not yet executed. No production credentials are included.

## Deployment checklist
1. Confirm the institution accepts the synthetic dataset. Do not replace or tune against held-out outcomes without documenting changes.
2. Publish the technical files to the designated capstone repository after learner review, checking visibility and excluding confidential documents. Repository: https://github.com/HafsaMsonga/Final-Project. Record genuine screenshots of the project board and GitHub Actions separately.
3. Deploy dashboard/app.py to Streamlit Community Cloud; reported URL https://dreams-module5-hafsa.streamlit.app (live, four tabs verified on 20 December 2026). Deploy monitoring/app.py separately; configure dashboard/requirements.txt dependencies for monitoring or use the root requirements. Verify in private browser. Deploy FastAPI as a synthetic-only demo service using the provided Dockerfile and model working directory/command; record public /predict URL and test. Never expose operational data.
4. Inspect original registry using local MLflow; capture genuine screenshots. Never substitute fabricated UI.
5. Complete and sign official NXU AI Disclosure Form, including additional personal review and corrections. No grade guaranteed.

## Monitoring and retraining
Baseline status JSON is a result of a fresh script run, not a later-cohort comparison. For a later fictional labelled cohort, supply CSV with household_id, y_true, forest_probability, sex, age_band, region and travel_cluster; run `python monitoring/check.py later_predictions_DEMO.csv`. All IDs must begin DEMO-. Score PSI and fairness compare baseline vs current, but verify cohort provenance and observation dates independently. Optional `pip install evidently` then `python monitoring/evidently_report.py later_predictions_DEMO.csv`; not tested here. No later cohort was invented.
For candidate-only retraining, supply a later fictional multi-date CSV with target_inactive_90d, decision_date, five features, household_id and audit dimensions. `python monitoring/retrain.py later_training_DEMO.csv` requires MLflow. It logs a new candidate without changing served files; verify complete outcome windows independently and perform governance review. The retraining and Evidently adapters have not been executed. No auto-promotion or remote deployment credentials are configured.

## Additional submission packaging
See DEPLOYMENT.md for optional Docker web-service settings and the manual deploy-hook workflow. These additional deployment files were prepared for the final package, not deployed or verified. Keep the approved-for-demo model frozen and do not use real beneficiary data.

## Distinctive route feasibility extension
The new Route feasibility tab joins frozen held-out predictions to the existing synthetic route and capacity files. It demonstrates the distinction between ranking, feasible visits, and fairness—not a claim of improved impact. The global 85-list overbooks 22 slots; route-constrained ranking fills 85 with no overbooking, but precision declines from 71.8% to 68.2% and the age FNR gap rises from 10.6 pp to 16.5 pp. Both are retrospective diagnostics; protected fields are used only after selection for audit. The frozen model and prior metrics are unchanged. Six integration tests passed locally, including outcome-label invariance and hypothetical closure constraints. The enhanced dashboard and monitoring UI rendered locally on 21 December 2026; separate public hosting is not yet verified.

Run from the root:
```sh
python dashboard/route_planner.py
python -m unittest discover -s tests -v
```
Artifacts: dashboard/outputs/route_feasibility.json, route_feasibility_by_route.csv, route_tradeoff.png; evidence/route_feasibility_run.json and unique_integration_tests.txt. See governance/reach_and_reconcile_protocol.md and field_followup_blank_TEMPLATE.csv (blank fictional-use schema).

## Local verification, 21 December 2026

Six integration tests and eight model/API tests passed. The local HTTP POST returned 200 with deployment approval false. MLflow experiment and registry, the enhanced dashboard and monitoring UI were checked locally. Public deployment, CI and Docker are separate outstanding checks. AI assistance is documented in the academic disclosure, which is submitted privately with the university report.
