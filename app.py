from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd, streamlit as st
from core import schedule, tradeoff, note

st.set_page_config('Machine Failure Forecaster', '🛠️', layout='wide')
here = Path(__file__).parent
@st.cache_data
def load(name, dates):
    return pd.read_csv(here / name, parse_dates=dates)
df = load('replay.csv', ['datetime', 'next_fail'])
hist = load('history.csv', ['datetime', 'replaced_at'])
daily = load('daily.csv', ['datetime'])
days = sorted(df.datetime.dt.date.unique())
ss = st.session_state
ss.setdefault('mid', None)

with st.sidebar:
    st.header('🛠️ Menu')
    page = st.radio('Page', ['Dashboard', 'Alerts', 'Defect History', 'Inspection Schedule', 'Model Results', 'Override & Audit'],
                    label_visibility='collapsed', on_change=lambda: ss.update(mid=None))
    st.divider()
    day = st.date_input('📅 Select date', days[21], min_value=days[0], max_value=days[-1], on_change=lambda: ss.update(mid=None))
    hours = st.slider('Technician hours', 0, 24, 8, 2)
    st.caption('2 hours per inspection (assumed)')

asof = pd.Timestamp(day) + pd.Timedelta(hours=6)
now = df[df.datetime == asof]
plan = schedule(now, hours)

def status(x):
    if pd.isna(x.replaced_at) or x.replaced_at > asof: return '🔴 Pending'
    again = hist[(hist.machineID == x.machineID) & (hist.failure == x.failure) & (hist.datetime > x.datetime) &
                 (hist.datetime <= min(asof, x.datetime + timedelta(days=7)))]
    return '🟠 Failed again within 7 days' if len(again) else '🟢 Part replaced'

def defects(d):
    d = d[d.datetime <= asof].sort_values('datetime', ascending=False)
    if d.empty: return st.info('No earlier defects recorded.')
    d = d.assign(status=d.apply(status, axis=1))
    st.dataframe(d[['datetime', 'machineID', 'failure', 'replaced_at', 'status']].assign(replaced_at=d.replaced_at.where(d.replaced_at <= asof)),
                 hide_index=True, width='stretch', column_config={'datetime': st.column_config.DatetimeColumn('Failed on', format='DD MMM YYYY'),
                 'machineID': 'Machine', 'failure': 'Component', 'replaced_at': st.column_config.DatetimeColumn('Replaced on', format='DD MMM YYYY'), 'status': 'Status'})

def cards(items):
    for col, (label, val) in zip(st.columns(len(items)), items):
        col.metric(label, val, border=True)

def alert_list():
    if plan.empty: return st.success('No alerts for this date.')
    for x in plan.itertuples():
        with st.container(border=True):
            a, b, c = st.columns([2, 3, 1], vertical_alignment='center')
            a.markdown(f"**{'🔴' if x.confidence >= .7 else '🟠'} Machine {x.machineID}**  \n{x.plan}")
            b.progress(float(x.confidence), f'{x.confidence:.0%} fault chance in next 24 hours')
            c.button('Open →', key=f'a{x.machineID}', on_click=lambda m=x.machineID: ss.update(mid=m), width='stretch')

def detail(mid):
    x = plan[plan.machineID == mid].iloc[0]
    st.button('← Back', on_click=lambda: ss.update(mid=None))
    st.title(f'Machine {mid}')
    cards([('Fault chance', f'{x.confidence:.0%}'), ('Time window', 'Next 24 h'), ('Plan', x.plan)])
    st.warning(f'**Unusual readings:** {x.factors}')
    if note(x): st.info(note(x))
    st.subheader('Last 14 days (daily average)')
    r = daily[(daily.machineID == mid) & (daily.datetime < pd.Timestamp(day))].tail(14).set_index('datetime')
    for col, name in zip(st.columns(2) + st.columns(2), ['vibration', 'pressure', 'volt', 'rotate']):
        col.caption(name.title()); col.line_chart(r[name], height=200)
    st.subheader('Past defects of this machine')
    defects(hist[hist.machineID == mid])

if ss.mid is not None and (plan.machineID == ss.mid).any():
    detail(ss.mid)
elif page == 'Dashboard':
    st.title('🛠️ Workshop Machine Failure Forecaster')
    st.caption('Offline replay of 2015 data. Recommends inspection only; cannot guarantee prevention of failures.')
    cards([('Machines', len(now)), ('Alerts', len(plan)), ('Inspect today', int((plan.plan == 'Inspect').sum())), ('Deferred', int((plan.plan == 'Deferred').sum()))])
    st.subheader("Today's alerts"); alert_list()
    st.subheader('Defects in the last 7 days')
    defects(hist[hist.datetime > asof - timedelta(days=7)])
elif page == 'Alerts':
    st.title('🚨 Alerts'); alert_list()
elif page == 'Defect History':
    st.title('🧾 Defect History')
    mid = st.selectbox('Machine', ['All'] + sorted(hist.machineID.unique()))
    defects(hist if mid == 'All' else hist[hist.machineID == mid])
    st.caption('“Part replaced” comes from maintenance records. It does not prove the problem is fully solved.')
elif page == 'Inspection Schedule':
    st.title('🗓️ Inspection Schedule')
    st.dataframe(plan[['plan', 'machineID', 'confidence']], hide_index=True, width='stretch')
    caught, missed = tradeoff(df, hours)
    cards([('Faults inspected in time (Nov–Dec)', caught), ('Faults missed', missed)])
    st.bar_chart(pd.DataFrame({'missed': [tradeoff(df, h)[1] for h in range(0, 25, 4)]}, index=range(0, 25, 4)), x_label='Technician hours per day')
elif page == 'Model Results':
    st.title('📊 Model Results')
    st.dataframe(load('results.csv', []), hide_index=True, width='stretch')
    st.subheader('Leakage check')
    st.dataframe(load('leakage_check.csv', []), hide_index=True, width='stretch')
else:
    st.title('📝 Override & Audit')
    log = here / 'audit.csv'
    with st.form('o', clear_on_submit=True):
        mid = st.selectbox('Machine', sorted(now.machineID))
        action = st.radio('Decision', ['Inspect', 'Skip', 'Defer'], horizontal=True)
        reason = st.text_input('Reason')
        if st.form_submit_button('Save decision', type='primary'):
            if not reason.strip(): st.error('Please enter a reason.')
            else:
                pd.DataFrame([[datetime.now().isoformat(timespec='seconds'), str(day), mid, action, reason]],
                             columns=['logged_at', 'date', 'machine', 'decision', 'reason']).to_csv(log, mode='a', header=not log.exists(), index=False)
                st.success('Saved.')
    if log.exists(): st.dataframe(pd.read_csv(log), hide_index=True, width='stretch')
