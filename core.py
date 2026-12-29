import pandas as pd
HOURS_PER_INSPECTION = 2  # assumption

def schedule(snapshot, technician_hours):
    a = snapshot[snapshot.alert].sort_values(['confidence', 'score'], ascending=False).copy()
    k = int(technician_hours // HOURS_PER_INSPECTION)
    a['plan'] = ['Inspect' if i < k else 'Deferred' for i in range(len(a))]
    return a

def tradeoff(replay, technician_hours):
    """daily 06:00 inspection policy: how many fault events get an inspection"""
    events = set(map(tuple, replay[replay.y == 1][['machineID', 'next_fail']].values))
    caught = set()
    for _, day in replay.groupby('datetime'):
        s = schedule(day, technician_hours)
        s = s[(s.plan == 'Inspect') & (s.y == 1)]
        caught |= set(map(tuple, s[['machineID', 'next_fail']].values))
    return len(caught), len(events) - len(caught)

def note(row):
    if not row.has_history: return 'No past failure for this machine: treat with caution'
    if row.since_mnt < 24: return 'Recently maintained: limited readings since reset'
    return ''
