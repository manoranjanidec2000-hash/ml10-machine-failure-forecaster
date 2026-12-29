import sys, joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

H = 24  # fault horizon in operating hours
D = sys.argv[1] if len(sys.argv) > 1 else 'data'
S = ['volt', 'rotate', 'pressure', 'vibration']
read = lambda n: pd.read_csv(f'{D}/PdM_{n}.csv', parse_dates=['datetime'] if n != 'machines' else None)
tel, err, fail, mnt = map(read, ['telemetry', 'errors', 'failures', 'maint'])
key = ['machineID', 'datetime']
df = tel.sort_values(key).merge(read('machines'), on='machineID').sort_values(key).reset_index(drop=True)
gaps = (df.groupby('machineID').datetime.diff() > pd.Timedelta('1h')).sum()
print('time gaps:', gaps)

# hours since last maintenance (only past records are used)
m = mnt[key].drop_duplicates().assign(last_mnt=lambda x: x.datetime)
df = pd.merge_asof(df.sort_values('datetime'), m.sort_values('datetime'), on='datetime', by='machineID').sort_values(key).reset_index(drop=True)
df['since_mnt'] = (df.datetime - df.last_mnt).dt.total_seconds() / 3600

# rolling features restart at every maintenance (reset boundary)
g = df.groupby([df.machineID, df.last_mnt], sort=False)[S]
for name, t in [('mean', g.rolling(24, min_periods=1).mean()), ('std', g.rolling(24, min_periods=1).std())]:
    t = t.reset_index(level=[0, 1], drop=True).sort_index()
    for c in S:
        df[f'{c}_{name}24'] = t[c].fillna(0)
e = err.groupby(key).size().rename('e').reset_index()
df = df.merge(e, on=key, how='left').fillna({'e': 0})
df['errors24'] = df.groupby('machineID').e.transform(lambda s: s.rolling(24, min_periods=1).sum())

# label: a fault in the next H hours. Fault hour itself is excluded
f = fail[key].drop_duplicates().assign(next_fail=lambda x: x.datetime)
df = pd.merge_asof(df.sort_values('datetime'), f.sort_values('datetime'), on='datetime', by='machineID',
                   direction='forward', allow_exact_matches=False).sort_values(key).reset_index(drop=True)
df['y'] = ((df.next_fail - df.datetime) <= pd.Timedelta(hours=H)).astype(int)
df = df.merge(f[key].assign(at_fail=1), on=key, how='left')
df['censored'] = (df.y == 0) & (df.datetime > df.datetime.max() - pd.Timedelta(hours=H))
df = df[df.at_fail.isna() & ~df.censored]
print('rows:', len(df), ' positive %:', round(100 * df.y.mean(), 2))

# time ordered split with a 24h gap so labels do not overlap
gap, a, b = pd.Timedelta(hours=H), pd.Timestamp('2015-09-01'), pd.Timestamp('2015-11-01')
tr = df[df.datetime < a - gap]
va = df[(df.datetime >= a) & (df.datetime < b - gap)]
te = df[df.datetime >= b]

def score(d, p, th):
    """one alert per machine per H hours; returns event recall, false alarms/day, median lead"""
    last, caught, false = {}, {}, 0
    hit = d.assign(p=p)[p >= th]
    for mid, t, nf, y in zip(hit.machineID, hit.datetime, hit.next_fail, hit.y):
        if mid in last and t - last[mid] < gap:
            continue
        last[mid] = t
        if y: caught.setdefault((mid, nf), (nf - t).total_seconds() / 3600)
        else: false += 1
    events = d[d.y == 1][['machineID', 'next_fail']].drop_duplicates()
    days = (d.datetime.max() - d.datetime.min()).total_seconds() / 86400
    return len(caught) / len(events), false / days, np.median(list(caught.values()) or [0]), len(events)

full = S + [f'{c}_{n}24' for c in S for n in ['mean', 'std']] + ['errors24', 'since_mnt', 'age']
models = {
    'Usage-age baseline': (['since_mnt', 'age'], make_pipeline(StandardScaler(), LogisticRegression())),
    'Logistic Regression': (full, make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
    'Random Forest': (full, RandomForestClassifier(100, min_samples_leaf=20, n_jobs=-1, random_state=42))}
fit = pd.concat([tr[tr.y == 1], tr[tr.y == 0].sample(frac=0.15, random_state=42)])
rows = []
for name, (cols, model) in models.items():
    model.fit(fit[cols], fit.y)
    pv, pt = model.predict_proba(va[cols])[:, 1], model.predict_proba(te[cols])[:, 1]
    # threshold picked on validation: best recall with at most 2 false alarms/day
    ok = [(score(va, pv, t)[0], t) for t in np.unique(np.quantile(pv, np.linspace(.8, .999, 40)))
          if score(va, pv, t)[1] <= 2]
    th = max(ok)[1] if ok else 1.0
    r, fa, lead, n = score(te, pt, th)
    rows.append([name, round(r, 3), round(fa, 2), lead, n, round(th, 3)])
    joblib.dump({'model': model, 'features': cols, 'threshold': th, 'horizon': H, 'version': '1.0'},
                name.lower().replace(' ', '_') + '.joblib', compress=3)
res = pd.DataFrame(rows, columns=['model', 'event_recall', 'false_alarms_per_day', 'median_lead_h', 'test_events', 'threshold'])
res.to_csv('results.csv', index=False)
print(res.to_string(index=False))

# leakage check: retrain without error and maintenance features
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
rf = models['Random Forest'][1]
cols = [c for c in full if c not in ('errors24', 'since_mnt')]
m2 = clone(rf).fit(fit[cols], fit.y)
pv = m2.predict_proba(va[cols])[:, 1]
ok = [t for t in np.quantile(pv, np.linspace(.8, .999, 40)) if score(va, pv, t)[1] <= 2]
r, fa, _, _ = score(te, m2.predict_proba(te[cols])[:, 1], min(ok) if ok else 1.0)
pd.DataFrame([['RF without errors and maintenance', r, fa]], columns=['check', 'event_recall', 'false_alarms_per_day']).to_csv('leakage_check.csv', index=False)
print('leakage check recall', round(r, 3), 'false/day', round(fa, 2))

# replay file for the dashboard: calibrated confidence and unusual readings
info = joblib.load('random_forest.joblib')
cal = IsotonicRegression(out_of_bounds='clip').fit(rf.predict_proba(va[full])[:, 1], va.y)
out = te[key + ['y', 'next_fail', 'since_mnt']].copy()
out['score'] = rf.predict_proba(te[full])[:, 1]
out['confidence'] = cal.predict(out.score)
out['alert'] = out.score >= info['threshold']
watch = [f'{c}_mean24' for c in S] + ['vibration_std24', 'errors24']
z = ((te[watch] - tr[tr.y == 0][watch].mean()) / tr[tr.y == 0][watch].std()).values
out['factors'] = ['; '.join(f"{watch[i].replace('_mean24', ' avg').replace('_std24', ' variation').replace('errors24', 'errors')} {'high' if r[i] > 0 else 'low'}"
                  for i in np.argsort(-np.abs(r))[:3] if abs(r[i]) > 1) or 'no single unusual reading' for r in z]
out['has_history'] = out.machineID.isin(fail[fail.datetime < b].machineID)
out[out.datetime.dt.hour == 6].to_csv('replay.csv', index=False)
