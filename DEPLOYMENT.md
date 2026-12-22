# Deployment of synthetic demo only

These two supplemental Dockerfiles and the optional manual deploy-hook workflow were prepared for the final submission package. They have not been built or executed in a cloud service. The existing CI file performs tests and container smoke checks. Read START_HERE.txt in the private package for the submission procedure.

## API
Use a Docker-capable hosting service linked to your GitHub repository. Build context: repository root. Dockerfile path: Dockerfile.api. Its default CMD uses the host PORT (or 8000). Do not add real data or credentials to the repo. After deployment, access https://YOUR-API-HOST/health and https://YOUR-API-HOST/docs; POST the included request to /predict. A GET of /predict is not a prediction.

## Monitoring
Create another Docker web service with root build context and Dockerfile.monitoring. It runs the existing Streamlit monitoring/app.py on the provider's PORT (or 8502). Verify that the dashboard displays the same baseline metrics and says drift is not measured. For the rubric's requested Evidently integration, the optional adapter is monitoring/evidently_report.py and requires a compatible Evidently installation and a later labelled fictional cohort. Do not claim later-cohort drift is measured.

## CI/CD
Run the existing DREAMS synthetic release checks workflow on GitHub. Optional: if the selected hosting service provides deploy-hook URLs, create secrets API_DEPLOY_HOOK and MONITOR_DEPLOY_HOOK in the repository (or the synthetic-demo environment), then manually run Publish synthetic demonstration. Secrets never belong in Git or screenshots. Only use provider-approved web hooks from your own synthetic services. Disable automatic operational releases. After a deployment request, independently verify the hosted endpoints and capture evidence; a successful request is not proof that hosting succeeded.

## Request
POST /predict with Content-Type: application/json and payload:
```json
{"days_since_activity":null,"attendance_90d":0,"savings_frequency_90d":1,"attendance_unknown":0,"savings_unknown":0}
```
Expected frozen-demo probability approx. 0.62932185. Replacing null days_since_activity with 52 returns approx. 0.47616920. Both must report deployment_approved: false and requires_human_review: true.

The revised stakeholder dashboard has five tabs. Deploy dashboard/app.py from the final full repository, not the isolated old Module 5 folder: the Route feasibility tab also reads pipeline/data/processed/household_features_DEMO.csv and capacity_DEMO.csv. Test baseline and one hypothetical closure after hosting; do not change the frozen model or tune against test outcomes. The updated dashboard URL may differ from the original public URL. Add the actual tested URL to the final report.
