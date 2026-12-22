# DREAMS Module 5 stakeholder dashboard

Educational synthetic-data demonstration. No real beneficiary records. Original Module 4 forest and FastAPI route copied unchanged; deployment_approved stays false. No lending or automatic outreach use.

## Local run
Use Python 3.13 (original model was tested with scikit-learn 1.8.0). From this `dashboard` directory:

```sh
python -m venv .venv
# Activate your virtual environment, then:
python -m pip install -r requirements.txt
python api_demo.py
python -m streamlit run app.py
```

For a separately running local API:

```sh
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
# In another terminal:
python api_demo.py --url http://127.0.0.1:8000
```

The Streamlit what-if view invokes the same FastAPI `/predict` endpoint using an in-process HTTP test client, so no separate public service is required. The standalone demo script can also call a real local HTTP server. API has no production authentication and must not be publicly exposed as a production service.

## Required cloud deployment (not yet completed)
1. Add the entire dashboard directory to your existing Module 2 GitHub repository. Keep the same relative paths and include the serialized model and synthetic CSVs. Do not add real beneficiary data, credentials or internal bank extracts.
2. In Streamlit Community Cloud (https://share.streamlit.io/), sign in with GitHub and create an app for your repository, branch and `dashboard/app.py` path (or `app.py` if this folder is the repository root). Ensure the requirements file is alongside the app. Select a Python runtime compatible with scikit-learn 1.8.0.
3. Deploy; inspect logs, verify all four tabs work, including Fairlearn custom top-k checks. Confirm the default top-85 results are 61 inactive, 71.8% precision, and age missed-case gap 10.6 pp. Verify what-if score 62.9% to 47.6% when a missing date is replaced with 52 days.
4. Open the URL in an incognito window to verify access. Replace the URL placeholder on slide 13 with the actual accessible dashboard URL and make it clickable. Record the GitHub link and include it in the slide notes or appendix.

## Evidence status
Executed locally: original API, three demo predictions, top-85 and age-gap checks. Streamlit and Fairlearn were not installed in the current execution environment, so their interface/runtime and cloud deployment were not executed here. Archived fairness outputs from Module 4 are retained; custom calculations were checked against those outputs. The app optionally verifies custom metrics with Fairlearn when installed. `offline_preview.html` offers an independent browser-based preview using archived data, not the required hosted dashboard.
