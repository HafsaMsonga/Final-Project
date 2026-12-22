import pandas as pd
import pytest
from src.event_pipeline import generate,transform,checks,run,FEATURES,DECISION

@pytest.fixture
def inputs(tmp_path):
    return generate(tmp_path)

def test_full_reconciliation(inputs):
    df,q,cap,m=transform(inputs)
    assert len(df)==6000 and len(q)==3
    assert m['exact_duplicates_removed']['households']==12
    assert m['exact_duplicates_removed']['mentorship']==8
    assert len(df[['household_id','decision_date']].drop_duplicates())==6000
    assert all(checks(df).values())

def test_future_event_does_not_change_features(inputs):
    before=transform(inputs)[0]
    extra=pd.DataFrame([['FUTURE',inputs['accounts'].iloc[0].household_id,'2025-10-01','2025-10-02',1]],columns=inputs['activity'].columns)
    inputs['activity']=pd.concat([inputs['activity'],extra],ignore_index=True)
    after=transform(inputs)[0]
    pd.testing.assert_frame_equal(before[FEATURES],after[FEATURES])

def test_late_received_event_excluded(inputs):
    before=transform(inputs)[0]
    extra=pd.DataFrame([['LATE','DEMO-00000','2025-09-29','2025-10-02',1]],columns=inputs['mentorship'].columns)
    inputs['mentorship']=pd.concat([inputs['mentorship'],extra],ignore_index=True)
    pd.testing.assert_frame_equal(before[FEATURES],transform(inputs)[0][FEATURES])

def test_unknown_observation_not_negative(inputs):
    inputs['observations']['observation_end']=None
    assert transform(inputs)[0].target_inactive_90d.isna().all()

def test_no_account_separate(inputs):
    df=transform(inputs)[0]
    assert (~df.has_account).any()
    assert df.loc[~df.has_account,'target_inactive_90d'].isna().all()

def test_missing_attendance_stays_unknown(inputs):
    inputs['mentorship']['attended']=None
    df=transform(inputs)[0]
    assert df.attendance_90d.isna().all()
    assert df.attendance_unknown.sum()>0

def test_conflicting_key_blocks(inputs):
    extra=inputs['households'].head(1).copy();extra['sex']='X'
    inputs['households']=pd.concat([inputs['households'],extra])
    with pytest.raises(ValueError,match='conflicting'):transform(inputs)

def test_unknown_group_blocks(inputs):
    inputs['households'].loc[0,'group_id']='MISSING'
    with pytest.raises(ValueError):transform(inputs)

def test_bad_capacity_blocks(inputs):
    inputs['capacity'].loc[0,'visit_slots']=-1
    with pytest.raises(ValueError,match='capacity'):transform(inputs)

def test_closed_account_at_cutoff_excluded(inputs):
    hid=inputs['accounts'].iloc[0].household_id
    inputs['accounts'].loc[0,'closed_date']=str(DECISION.date())
    df=transform(inputs)[0]
    row=df.set_index('household_id').loc[hid]
    assert not row.has_account and pd.isna(row.target_inactive_90d)

def test_deterministic_generation(tmp_path):
    first=generate(tmp_path/'a');second=generate(tmp_path/'b')
    for name in first:pd.testing.assert_frame_equal(first[name],second[name])

def test_export_minimisation(tmp_path):
    generate(tmp_path);run(tmp_path)
    train=pd.read_csv(tmp_path/'data/processed/training_DEMO.csv')
    assert not {'sex','age_band','region','travel_cluster','full_name','customer_initiated','observation_end'}.intersection(train.columns)
    assert train.target_inactive_90d.notna().all()
    assert set(FEATURES).issubset(train.columns)


def test_label_from_future_customer_event(inputs):
    hid=inputs['accounts'].iloc[0].household_id
    inputs['observations'].loc[inputs['observations'].household_id==hid,'observation_end']='2025-12-29'
    inputs['activity']=inputs['activity'].loc[inputs['activity'].household_id!=hid]
    before=transform(inputs)[0].set_index('household_id').loc[hid]
    assert before.target_inactive_90d==1
    extra=pd.DataFrame([['OUTCOME',hid,'2025-10-01','2025-10-02',1]],columns=inputs['activity'].columns)
    inputs['activity']=pd.concat([inputs['activity'],extra],ignore_index=True)
    after=transform(inputs)[0].set_index('household_id').loc[hid]
    assert after.target_inactive_90d==0
    pd.testing.assert_series_equal(before[FEATURES],after[FEATURES])

def test_future_noncustomer_event_not_participation(inputs):
    hid=inputs['accounts'].iloc[0].household_id
    inputs['observations'].loc[inputs['observations'].household_id==hid,'observation_end']='2025-12-29'
    inputs['activity']=inputs['activity'].loc[inputs['activity'].household_id!=hid]
    extra=pd.DataFrame([['SYSTEM',hid,'2025-10-01','2025-10-02',0]],columns=inputs['activity'].columns)
    inputs['activity']=pd.concat([inputs['activity'],extra],ignore_index=True)
    assert transform(inputs)[0].set_index('household_id').loc[hid,'target_inactive_90d']==1
