"""Optional later-cohort drift evidence. No simulated later cohort is fabricated."""
import sys
from pathlib import Path
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from check import baseline,ROOT
if len(sys.argv)!=2:raise SystemExit('Provide an approved fictional later cohort CSV with forest_probability and DEMO household IDs.')
cur=pd.read_csv(sys.argv[1])
if not cur.household_id.astype(str).str.startswith('DEMO-').all():raise ValueError('Synthetic-only')
ref=baseline()
report=Report([DataDriftPreset()])
snapshot=report.run(reference_data=ref[['forest_probability']],current_data=cur[['forest_probability']])
snapshot.save_html(str(ROOT/'monitoring/evidently_drift.html'))
