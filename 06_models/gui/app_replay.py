"""P3 Stage 3b - REPLAY data (D2.3, D2a.5): the bundle's held-out group only (outer D = AInception variant 10).
Produced exactly as gui/accept_d26.py does (same library calls, same inputs, same order: extract per part over the 26 v10 hosts,
sessions per part, features over both parts, rarity with the bundle's training-benign counts, scores, no warm-up, the same tier
line), then ONLY the outer-D rows are kept: the sessions that the engine's frozen session-key cache cache/pt.pkl lists for
variant 10 (= the T1 held-out rows of fold D). Gate before anything is cached: B and M6 scores of the kept rows equal the T1
held-out scores in review/t1/t1_sessions.csv (<= 1e-12, rows equal), else STOP. The replay label comes from the same file.
Events, process-tree keys and process rows are reduced to the kept sessions (rows looked up by (part, host, sid) and
(host, guid), so every library lookup returns exactly what it returns on the full tables).
Cache: gui/cache/replay_D.pkl with the SHA-256 of every input (bundle, importer.py, explain.py, the v10 zip, cache/pt.pkl,
t1_sessions.csv, this file) and the Python / library versions; reused only if all match, else rebuilt."""
import os, time, zipfile, threading, numpy as np, pandas as pd, streamlit as st
import app_lib as L
xp, imp = L.xp, L.imp
HOSTS = ['dc', 'media', 'apps', 'ca', 'rootca', 'mailrelay'] + [f'hq{i:02d}' for i in range(1, 21)]     # = accept_d26.ACC_ALL
FILES = {'benign': 'variant10/logs/benign_days/{h}.ecslogs', 'attack': 'variant10/labelled_logs/bnhq10/attack/{h}.ecslogs'}
def paths():
    return {'bundle': L.BUNDLE, 'importer.py': os.path.join(L.GUI, 'importer.py'), 'explain.py': os.path.join(L.GUI, 'explain.py'),
            'SL300_variant_10.zip': os.path.join(L.AINCEPTION, 'SL300_variant_10.zip'), 'cache/pt.pkl': os.path.join(L.M6D, 'cache', 'pt.pkl'),
            'review/t1/t1_sessions.csv': os.path.join(L.M6D, 'review', 't1', 't1_sessions.csv'), 'app_replay.py': os.path.abspath(__file__)}
def cache_file(): return os.path.join(L.CACHE, 'replay_D.pkl')
_MEM, _LOCK = {}, threading.Lock()                                    # one copy per server process, shared by all browser sessions
def input_hashes(bar):
    """SHA-256 of every REPLAY input; computed once per server process (the 15 GB zip takes a while)"""
    if 'hashes' not in _MEM:
        out = {}
        for k, p in paths().items():
            if not os.path.exists(p): raise FileNotFoundError(f'REPLAY input missing: {p}')
            out[k] = L.sha256(p, lambda f, t: bar.progress(min(f, 1.0), text=f'Checking the REPLAY inputs (SHA-256) - {t}'), k)
        _MEM['hashes'] = out
    return _MEM['hashes']
def stage_extract(part, hosts=HOSTS, progress=None):
    """importer.extract over the v10 hosts of one part (accept_d26.py: one call per part, hosts in ACC_ALL order)"""
    z = zipfile.ZipFile(paths()['SL300_variant_10.zip'])
    def tick(gen):
        for i, (h, fh) in enumerate(gen):
            if progress: progress(i, h)
            yield h, fh
    proc, act, _st = imp.extract(tick((h, z.open(FILES[part].format(h=h))) for h in hosts)); return proc, act
def stage_score(proc, act, progress=lambda f, t: None):
    """sessions per part, features over both parts, rarity (bundle counts, no warm-up), scores, tiers - as accept_d26.py"""
    B = L.bundle(); assert B['fold'] == 'D', "REPLAY replays the bundle's held-out group D"
    pt = pd.concat([imp.sessions(proc[p_], p_, 10) for p_ in FILES], ignore_index=True)
    progress(0.0, 'Building B and M6 features'); D, E = imp.features(proc, act, pt, ['benign', 'attack'])
    progress(0.5, 'Rarity and scores (frozen bundle)'); R = imp.rarity(D, B['novelty_base']['token_counts']); sB, sM, eM = imp.score(B, D, R, E)
    S = D[['part', 'host', 'sid', 'start', 'is_artefact']].copy(); S['warmup'] = False
    for c in imp.B_RARITY: S[c] = R[c].values
    S['B_score'], S['M6_score'] = sB, sM; S['B_alert'], S['M6_alert'] = sB > B['B']['W080'], sM > B['M6']['W080']
    S['tier'] = np.where(S.B_alert & S.M6_alert, 'HIGH', np.where(S.B_alert, 'MEDIUM', np.where(S.M6_alert, 'LOW', '')))   # = accept_d26.py
    procs = pd.concat([proc['benign'], proc['attack']], ignore_index=True)
    return dict(S=S, D=D, E=E.assign(M6_event_score=eM), pt=pt, procs=procs, sB=sB, sM=sM)
def build(progress):
    """accept_d26.py's replay block in its library calls; progress(fraction, text) only reports"""
    t0 = time.time(); proc, act = {}, {}; n = 2 * len(HOSTS) + 4; k = 0
    for p_ in FILES:
        proc[p_], act[p_] = stage_extract(p_, HOSTS, lambda i, h, p_=p_, k=k: progress((k + i) / n, f'Extracting {p_} logs: host {h}')); k += len(HOSTS)
    st_ = stage_score(proc, act, lambda f, t: progress((k + 2 * f) / n, t))
    return stage_final(st_, lambda f, t: progress((k + 2 + 2 * f) / n, t), t0)
def stage_final(st_, progress=lambda f, t: None, t0=None):
    t0 = t0 or time.time(); B = L.bundle(); S, D, E, pt, procs, sB, sM = (st_[k] for k in ('S', 'D', 'E', 'pt', 'procs', 'sB', 'sM'))
    # ---- outer-D rows only (cache/pt.pkl, variant 10), gate vs T1 held-out scores
    progress(0.0, 'Keeping the held-out group D rows; checking scores against T1')
    keys = pd.read_pickle(paths()['cache/pt.pkl'])[['variant', 'part', 'host', 'sid']].astype({'sid': str})
    keys = keys.assign(state_row=np.arange(len(keys)))[lambda d: d.variant == 10]
    m = S.assign(sid=S.sid.astype(str), pos=np.arange(len(S))).merge(keys, on=['part', 'host', 'sid'], how='inner').sort_values('pos')
    if len(m) != len(keys): raise RuntimeError(f'STOP: {len(keys) - len(m)} engine sessions of group D are missing from the replay')
    t1 = pd.read_csv(paths()['review/t1/t1_sessions.csv'], usecols=['outer', 'row', 'label', 'B|score', 'M6-RF-default MAX|score'])
    t1 = t1[t1.outer == 'D'].set_index('row').reindex(m.state_row.values)
    if t1['B|score'].isna().any(): raise RuntimeError('STOP: replay rows differ from the T1 held-out rows of group D')
    gate = dict(rows=int(len(m)), B_max_abs_diff=float(np.abs(sB[m.pos.values] - t1['B|score'].values).max()),
                M6_max_abs_diff=float(np.abs(sM[m.pos.values] - t1['M6-RF-default MAX|score'].values).max()))
    if max(gate['B_max_abs_diff'], gate['M6_max_abs_diff']) > 1e-12: raise RuntimeError(f'STOP: replay scores differ from T1: {gate}')
    pos = m.pos.values; Sd = S.iloc[pos].reset_index(drop=True); Dd = D.iloc[pos].reset_index(drop=True)
    k3 = set(zip(Sd.part, Sd.host, Sd.sid.astype(str)))
    Ed = E[[k in k3 for k in zip(E.part, E.host, E.sid.astype(str))]].reset_index(drop=True)
    ptd = pt[[k in k3 for k in zip(pt.part, pt.host, pt.sid.astype(str))]].reset_index(drop=True)
    hg = {(h, g) for h, gs in zip(ptd.host, ptd.guids) for g in gs.split(' ')}
    Pd = procs[[k in hg for k in zip(procs.host, procs.guid)]].reset_index(drop=True)
    res = dict(sessions=Sd, features=Dd, events=Ed, procs=Pd, pt=ptd)
    progress(0.5, 'Alert queue (explain.alert_queue)'); Q = xp.alert_queue(res, B)
    meta = dict(all_sessions=int(len(S)), outer_D_sessions=int(len(Sd)), gate=gate, build_seconds=round(time.time() - t0, 1),
                built_utc=pd.Timestamp.now(tz='UTC').isoformat(timespec='seconds'))
    return dict(res=res, queue=Q, label=t1['label'].values, meta=meta)
def get():
    """the REPLAY dataset: from gui/cache/replay_D.pkl if every input hash (and the environment) matches, else rebuilt"""
    if 'data' in _MEM: return _MEM['data']
    with _LOCK:
        if 'data' in _MEM: return _MEM['data']
        box = st.empty(); bar = box.progress(0.0, text='Checking the REPLAY inputs (SHA-256)...')
        try:
            key = dict(inputs=input_hashes(bar), env=L.env_key()); p = cache_file(); data = None
            if os.path.exists(p):
                bar.progress(1.0, text='Loading the REPLAY cache (all input hashes checked)...')
                try:
                    c = pd.read_pickle(p)
                    if c.get('key') == key: data = c; data['meta']['cache'] = 'reused (all input hashes match)'
                except Exception: data = None
            if data is None:
                bar.progress(0.0, text='Building the REPLAY data (first build about 3-5 min)...')
                data = build(lambda f, t: bar.progress(min(f, 1.0), text=f'Building the REPLAY data - {t}')); data['key'] = key
                os.makedirs(L.CACHE, exist_ok=True); tmp = p + '.tmp'; pd.to_pickle(data, tmp); os.replace(tmp, p)
                data['meta']['cache'] = 'built now and saved'
        finally: box.empty()
        data.update(id='REPLAY', mode='REPLAY'); _MEM['data'] = data; return data
