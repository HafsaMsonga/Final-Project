"""Relocate original artifact paths without changing run times, metrics or model versions."""
import json,sqlite3
from src.common import ROOT

def run():
    old=json.loads((ROOT/'outputs/results.json').read_text())['original_root']
    new=str(ROOT)
    con=sqlite3.connect(ROOT/'mlflow.db')
    for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        if not table.replace('_','').isalnum():continue
        cols=con.execute(f'PRAGMA table_info("{table}")').fetchall()
        for col in cols:
            name,kind=col[1],col[2].upper()
            if not name.replace('_','').isalnum() or not any(k in kind for k in ['TEXT','CHAR']):continue
            con.execute(f'UPDATE "{table}" SET "{name}"=replace("{name}", ?, ?) WHERE "{name}" LIKE ?', (old,new,'%'+old+'%'))
    con.commit();con.close();print('Tracking artifact paths relocated. Experiment timestamps and metrics retained.')
if __name__=='__main__':run()
