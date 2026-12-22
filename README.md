# DREAMS Module 4 validation pack
Hafsa Msonga, BAN6800, 28 November 2026.

This project uses the exact Module 3 seed-42 CSV, verified by SHA-256. No beneficiary records are present. The frozen candidate is a random forest, version 1 in the included MLflow SQLite registry, Staging and alias candidate. It is NOT approved for live deployment: the top-85 age FNR gap exceeds the 0.10 review trigger.

## Open the report and evidence
See ../00_START_HERE.txt. Disclosure materials are in ../02_AI_Disclosure/.
- Main report: ../01_Model_Validation_Report/ (AI-assisted draft for independent review).
- Fairness report and model card: documents/ (AI-assisted drafts for independent review).
- SHAP notebook with actual captured outputs: notebooks/SHAP_Analysis.ipynb.
- Serialized pipelines: models/forest.joblib and models/logistic.joblib.
- Full scores, group counts, bootstrap intervals, counterfactuals and sensitivity: outputs/.
- Actual MLflow run database: mlflow.db; artifact files: mlartifacts/.
- Data provenance: data/module3_manifest.json and outputs/split_manifest.csv.

## Reproduce
From this directory, use Python 3.12:
```
pip install -r requirements.txt
python -m src.train
python -m src.fairness
python -m src.explain
python -m src.plots
python -m src.execute_notebook
python -m pytest -q
```
Training creates new runs and registry versions while preserving existing history. It is not necessary to retrain to inspect delivered results. The notebook can run normally in Jupyter. In the producing environment a TCP kernel could not start, so execute_notebook.py executed its actual cells sequentially and captured stdout, tables and generated figures; this is recorded in notebook metadata.

## Inspect real MLflow tracking
After moving/unzipping this folder, first relocate artifact paths:
```
python -m src.restore_tracking
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```
Open http://127.0.0.1:5000 and select DREAMS_Module4. Direct experiment link: http://127.0.0.1:5000/#/experiments/1 . This link works on the computer running the command, not as a public hosted service. All timestamps and failed development runs remain in the database. outputs/MLflow_Run_Extract.html is a human-readable export, not a fabricated UI screenshot.

## Run the local prediction API
```
uvicorn src.api:app --host 127.0.0.1 --port 8000
```
POST http://127.0.0.1:8000/predict with:
```
{"days_since_activity":20,"attendance_90d":0.5,"savings_frequency_90d":0.5,"attendance_unknown":0,"savings_unknown":0}
```
Historical fields may be null and will be imputed. Protected attributes and extra inputs are rejected. The response is an educational probability and threshold flag, not a route-feasible ranked list or lending decision. deployment_approved remains false. Tests exercise the endpoint with FastAPI TestClient, not a claimed public deployment.

## Important interpretation
- Train/validation/test = 2229/743/743; one decision date prevents temporal holdout.
- Forest test ROC-AUC = 0.608741; precision@85 = 0.717647; target prevalence = 0.491252.
- At threshold 0.5 the FNR is 0.569863, so substantial need remains missed.
- Capacity top85 is separate from thresholding. The age FNR gap is 0.105757.
- Four validation-calibrated Fairlearn postprocessors are diagnostic only. The age variant fails the review gate and is not a fixed-capacity policy. These variants are not served by the API.
- DiCE alternatives include record-completion indicators and must be read as data-correction scenarios. Each was verified with the original entire pipeline.
- Local perturbation stability does not prove rank, missingness or population-shift robustness.

## Remaining submission step
No accessible live GitHub repository was returned, and the supplied prior project marked publication pending. Upload this project to the existing Module 2 repository and insert its real URL in the submission. Do not invent a hosted link. Review the official AI disclosure form and your institution's AI policy before submitting. The report and evidence do not guarantee a grade.

The assignment prohibits hypothetical data; instructor acceptance of the exact Module 3 synthetic export is not established. Obtain confirmation or replace with authorised data and revalidate. See ../00_START_HERE.txt.
