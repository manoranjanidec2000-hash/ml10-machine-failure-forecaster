import sys, pandas as pd
D = sys.argv[1] if len(sys.argv) > 1 else 'data'
r = lambda n: pd.read_csv(f'{D}/PdM_{n}.csv', parse_dates=['datetime'])
f, m, t = r('failures'), r('maint'), r('telemetry')
m = m.rename(columns={'datetime': 'replaced_at', 'comp': 'failure'})
h = pd.merge_asof(f.sort_values('datetime'), m.sort_values('replaced_at'), left_on='datetime', right_on='replaced_at',
                  by=['machineID', 'failure'], direction='forward')
h.to_csv('history.csv', index=False)
t = t[t.datetime >= '2015-10-01']
t.groupby(['machineID', t.datetime.dt.date])[['volt', 'rotate', 'pressure', 'vibration']].mean().round(2).to_csv('daily.csv')
