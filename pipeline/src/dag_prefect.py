"""Prefect 3 DAG: synthetic data -> ETL -> GX validation; run: python -m src.dag_prefect."""
from pathlib import Path
import json
from prefect import flow,task
from src.event_pipeline import generate
from src.event_pipeline import run,audit
from src.gx_validation import run as validate_gx
from src.bias_suite import run as bias_run
@task(retries=1,retry_delay_seconds=5)
def extract():
    Path('data/processed/release_ready.json').unlink(missing_ok=True)
    return len(generate())
@task(retries=1)
def transform():return run()
@task(retries=0)
def quality_gate():return validate_gx()
@task(retries=0)
def representation_gate():return bias_run().shape[0]
@task(retries=0)
def release():
    manifest=json.loads(Path('data/processed/validation_report.json').read_text())
    Path('data/processed/release_ready.json').write_text(json.dumps({'status':'DEMO_VALIDATED','seed':manifest['seed'],'sha256':manifest['output_sha256']}))
    audit('.','write','release_ready.json')
    return manifest['rows']
@flow(name='DREAMS synthetic demonstration data pipeline',log_prints=True)
def dreams_demo_flow():
    extract(); transform(); quality_gate(); representation_gate(); return release()
if __name__=='__main__':dreams_demo_flow()
