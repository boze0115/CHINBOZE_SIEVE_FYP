"""P3 r2.1 data windows per variant (cache/exposure_windows.csv). For each export part, first and last record time of
the Security export (auth) and of the whole export (auth + Sysmon process records); cut = Phase 1 first attack action
(qa.json, clock already shifted) - 30 min. train_v9.py reads this file; WINDOW_SOURCE there picks the column pair."""
import os, json, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); TAB = os.path.join(H, '..', '03_tables'); rows = []
for v in (2, 4, 5, 6, 7, 8, 9, 10):
    r = dict(variant=v, cut=pd.Timestamp(json.load(open(os.path.join(H, '..', '04_labels', 'out', f'v{v}', 'qa.json')))['first_action_utc']) - pd.Timedelta(minutes=30))
    for part in ('benign', 'attack'):
        t = {x: pd.to_datetime(pd.read_csv(os.path.join(TAB, f'v{v}', part, f'{x}.csv.gz'), usecols=['ts']).ts, utc=True, format='ISO8601') for x in ('auth', 'proc')}
        r[f'{part}_auth_start'], r[f'{part}_auth_end'] = t['auth'].min(), t['auth'].max()
        r[f'{part}_export_start'] = min(t['auth'].min(), t['proc'].min()); r[f'{part}_export_end'] = max(t['auth'].max(), t['proc'].max())
    rows.append(r); print(v, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(H, 'cache', 'exposure_windows.csv'), index=False)
