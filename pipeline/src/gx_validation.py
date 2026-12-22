"""Great Expectations 1.x validation entrypoint; requires pip install -r requirements-module3.txt."""
from pathlib import Path
import json
import pandas as pd
import great_expectations as gx
from src.event_pipeline import audit

def run(root='.'):
    df=pd.read_csv(Path(root)/'data/processed/household_features_DEMO.csv')
    audit(root,'read','household_features_DEMO.csv for GX',len(df))
    context=gx.get_context(mode='ephemeral')
    source=context.data_sources.add_pandas('dreams_demo_source')
    asset=source.add_dataframe_asset(name='household_features')
    batch_def=asset.add_batch_definition_whole_dataframe('full_demo_batch')
    suite=gx.ExpectationSuite(name='dreams_household_quality')
    for column in ('household_id','region','enrolment_date'):
        suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column=column))
    suite.add_expectation(gx.expectations.ExpectColumnValuesToBeUnique(column='household_id'))
    suite.add_expectation(gx.expectations.ExpectTableRowCountToBeBetween(min_value=5000,max_value=1000000))
    suite.add_expectation(gx.expectations.ExpectColumnValuesToBeInSet(column='region',value_set=['Tabora','Katavi']))
    context.suites.add(suite)
    definition=context.validation_definitions.add(gx.ValidationDefinition(name='dreams_validation',data=batch_def,suite=suite))
    checkpoint=context.checkpoints.add(gx.Checkpoint(name='dreams_checkpoint',validation_definitions=[definition]))
    checkpoint_result=checkpoint.run(batch_parameters={'dataframe':df})
    result=next(iter(checkpoint_result.run_results.values()))
    docs=context.build_data_docs()
    import shutil
    from urllib.parse import urlparse
    if docs:
        source=Path(urlparse(next(iter(docs.values()))).path).parent
        shutil.copytree(source,Path(root)/'docs/gx_data_docs',dirs_exist_ok=True)
    Path(root,'data/processed/gx_validation_result.json').write_text(json.dumps(result.to_json_dict(),indent=2,default=str))
    audit(root,'validate_write','GX suite result and Data Docs')
    if not result.success:raise RuntimeError('Great Expectations validation failed')
    return result.success
if __name__=='__main__':print(run())
