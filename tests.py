import pandas as pd
from core import schedule, tradeoff, note
df = pd.read_csv('replay.csv', parse_dates=['datetime', 'next_fail'])
assert (df.since_mnt >= 0).all()
r = df.iloc[0].copy(); r['has_history'], r['since_mnt'] = True, 0
assert 'reset' in note(r); print('AT-01 PASS: reset boundary flagged')
r['has_history'] = False
assert 'caution' in note(r); print('AT-02 PASS: no-history machine gets a limit note')
full, low = tradeoff(df, 8), tradeoff(df, 2)
assert low[1] >= full[1]; print(f'AT-03 PASS: missed events at 8 h = {full[1]}, at 2 h = {low[1]}')
