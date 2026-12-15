"""P3 r15 + r15.1a BASELINES (config 'run11', PT, INNER folds of outer A-D only; never refits or tests; cannot replace B).
Reuses train_r14 / r13 / ... / v9 (frozen) unchanged; per-event units, features, labels and event->session mapping come from
the frozen train_v9.events() (= M6): 28 E_* process-level columns, no tree/session feature; tier D/S = 1, B = 0, U/BL never
train; session score = max over its events.
  M6RF  (r15.1)   per-event RF, B's regime: make('RF') = 300 trees, sqrt, balanced_subsample, SEED; RF grid {leaf 5, 20} x
                  {depth 8, 16}; ALL training-benign events of the fit groups; best() on session-level inner OOF
  M6RFD (r15.1a)  per-event RF, scikit-learn defaults: RandomForestClassifier(random_state=SEED, n_jobs=-1) (100 trees,
                  max_depth None, min_samples_leaf 1, sqrt, bootstrap True, class_weight None); one setting
  BDEF  (r15.1a)  session RF on B's units / CORE columns / all training-benign rows, the same scikit-learn defaults; one setting
  python3 train_r15.py fit    [--budget 150] [--smoke]   units -> runs/pt/run11/{M6RF,M6RFD,BDEF}__RF__<outer>__in<h>__s<si>.npz
  python3 train_r15.py check  [--smoke]                  r15.2
  python3 train_r15.py status [--smoke]
--smoke only: the default models use 10 trees (code test); the real run uses the scikit-learn default of 100."""
import os, sys, time, json, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
a15 = argparse.ArgumentParser(); a15.add_argument('mode', choices=['fit', 'check', 'status']); a15.add_argument('--budget', type=float, default=150); a15.add_argument('--smoke', action='store_true')
R15 = globals().get('R15') or a15.parse_args()
R14 = argparse.Namespace(mode='status', budget=R15.budget, smoke=R15.smoke); R14_IMPORT = True
__file__ = os.path.join(HERE, 'train_r14.py'); exec(open(os.path.join(HERE, 'train_r14.py')).read())   # frozen chain; inner-only guard
from sklearn.ensemble import RandomForestClassifier
M6COLS = ['E_pclass', 'E_il', 'E_acct', 'E_unsigned', 'E_cmd_len', 'E_cmd_entropy', 'E_n_ip_literals', 'E_n_portspec', 'E_flag_enc', 'E_flag_download',
          'E_flag_hidden', 'E_flag_adminshare', 'E_flag_regsave', 'E_flag_firewall', 'E_flag_archive', 'E_act_net', 'E_act_net_ext', 'E_act_dport',
          'E_act_file', 'E_act_file_exe', 'E_act_file_temp', 'E_act_reg', 'E_act_reg_persist', 'E_act_dns', 'E_act_dns_distinct', 'E_act_access_lsass',
          'E_act_remthread', 'E_act_pipe']                                                    # M6's columns, confirmed from events_v9 / train_v9.events()
RUN11 = dict(RUN3, name='run11', fsets=['M6RF'], grid=None)                                  # RF grid (frozen GRID['RF'])
RUN11D = dict(RUN3, name='run11', fsets=['M6RFD', 'BDEF'], grid={'RF': [{}]})                 # one default setting
MODELS15 = {'M6RF': RUN11, 'M6RFD': RUN11D, 'BDEF': RUN11D}
def make_default(): return RandomForestClassifier(random_state=SEED, n_jobs=-1, **({'n_estimators': 10} if R15.smoke else {}))
def fit_events(p, fit_g, pred_g=(), default=False, keep=False):
    """Per-event RF (M6 units / labels / columns), session score = max over its events (train_v9.fit_unit_m6 structure)."""
    s = state(False); ev = events(s); assert ev['cols'] == M6COLS, 'per-event columns differ from M6'
    G = s['groups']['logo'][ev['sess']]; fitm = np.isin(G, list(fit_g))
    pos = np.where(fitm & (ev['y'] == 1))[0]; neg = np.where(fitm & (ev['y'] == 0))[0]                 # ALL training-benign events (no cap)
    fi = np.concatenate([pos, neg]); assert np.isin(G[fi], list(fit_g)).all()                         # 0 validation / outer-test events
    Xf = ev['X'].iloc[fi].reset_index(drop=True); enc = Enc(Xf, ev['cats'], 'RF'); Zf = enc.tf(Xf)
    M = make_default() if default else make('RF', p, len(pos), len(neg)); M.fit(Zf, np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)); del Xf, Zf
    pe = np.where(np.isin(G, list(pred_g)))[0]; smax = np.full(s['n'], -np.inf)
    for a in range(0, len(pe), 200_000):
        b = pe[a:a + 200_000]; np.maximum.at(smax, ev['sess'][b], score(M, 'RF', enc.tf(ev['X'].iloc[b].reset_index(drop=True))))
    pi = np.where(np.isin(s['groups']['logo'], list(pred_g)))[0]; assert np.isfinite(smax[pi]).all()
    return (pi.astype(np.int32), smax[pi]) + (((M, enc),) if keep else ())
def fit_bdef(fit_g, pred_g=(), keep=False):
    """train_r13.fit_algo(algo='RF') (= B) step by step with the scikit-learn default RF."""
    s = state(False); G = s['groups']['logo']; yt = s['ytr']['evidence']
    fitm = np.isin(G, list(fit_g)); ok = yt >= 0
    pos = np.where(fitm & ok & (yt == 1))[0]; neg = np.where(fitm & ok & (yt == 0))[0]
    R = rarity(s, 'logo', fit_g, 'c1', 'main'); C = cols(RUN3, 'c1')
    fi = np.concatenate([pos, neg]); assert np.isin(G[fi], list(fit_g)).all()
    Xf = frame(s, C, fi, R); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    enc = Enc(Xf, s['cats'], 'RF'); Zf = enc.tf(Xf); M = make_default(); M.fit(Zf, y); del Xf, Zf
    pi = np.where(np.isin(G, list(pred_g)))[0]; sc = np.empty(len(pi), np.float64)
    for b in range(0, len(pi), 100_000): sc[b:b + 100_000] = score(M, 'RF', enc.tf(frame(s, C, pi[b:b + 100_000], R)))
    return (pi.astype(np.int32), sc) + (((M, enc, C, R),) if keep else ())
def units15():
    for m, cfg in MODELS15.items():
        for o in SPLITS['logo']:
            for h in inner_groups(cfg, o):
                for si in range(len(grid(cfg, 'RF'))): yield m, cfg, o, h, si
def fit_one(m, cfg, si, fg, pg, keep=False):
    if m == 'M6RF': return fit_events(grid(cfg, 'RF')[si], fg, pg, keep=keep)
    if m == 'M6RFD': return fit_events({}, fg, pg, default=True, keep=keep)
    return fit_bdef(fg, pg, keep=keep)
if globals().get('R15_IMPORT'): pass
elif R15.mode in ('fit', 'status'):
    n = dict(done=0, fitted=0, todo=0)
    for m, cfg, o, h, si in units15():
        p = upath(cfg, m, 'RF', o, f'in{h}', si)
        if os.path.exists(p): n['done'] += 1; continue
        if R15.mode == 'status' or left() <= 0: n['todo'] += 1; continue
        fg = [g for g in inner_groups(cfg, o) if g != h]; assert o not in fg and h not in fg; t = time.time()
        r, sc = fit_one(m, cfg, si, fg, [h])
        save(p, r, sc, cfg='run11', fset=m, model='RF', outer=o, stage='inner', setting=grid(cfg, 'RF')[si] or 'sklearn defaults', fit=fg, pred=[h],
             unit='event' if m.startswith('M6') else 'session', cols=M6COLS if m.startswith('M6') else cols(RUN3, 'c1'),
             trees=(10 if R15.smoke else 100) if m != 'M6RF' else NT, secs=round(time.time() - t, 1))
        n['done'] += 1; n['fitted'] += 1; log(f'run11 {m} outer={o} in{h} s{si} ({time.time()-t:.0f}s)')
    log('RUN11', json.dumps(n), 'ALL INNER UNITS DONE' if n['todo'] == 0 else 'rerun to continue')
elif R15.mode == 'check':
    s = state(False); ev = events(s); res = {}
    res['event_cols_equal_M6'] = ev['cols'] == M6COLS; res['n_events'] = int(len(ev['sess'])); res['sessions_with_events'] = int(len(np.unique(ev['sess'])))
    res['event_labels'] = {'D/S=1': int((ev['y'] == 1).sum()), 'B=0': int((ev['y'] == 0).sum()), 'U/BL/NA never train': int((ev['y'] == -1).sum())}
    # event -> session mapping and session rows identical to M6's: every run11 per-event unit scores exactly M6's session rows
    mm, nm = True, 0
    for m in ('M6RF', 'M6RFD'):
        for o in SPLITS['logo']:
            for h in inner_groups(RUN11, o):
                u = upath(MODELS15[m], m, 'RF', o, f'in{h}', 0); m6 = upath(cfgs()['main'], 'full', 'M6', o, f'in{h}', 0)
                if os.path.exists(u) and os.path.exists(m6): mm &= bool((loadu(u)[0] == loadu(m6)[0]).all()); nm += 1
    res['session_rows_identical_to_M6_units'] = f'{nm} units, all equal: {mm}'
    Cb = json.loads(str(np.load(upath(RUN4, 'B', 'RF', 'A', 'inB', 0))['meta']))['cols']; res['BDEF_cols_equal_B'] = cols(RUN3, 'c1') == Cb
    G = s['groups']['logo']; Ge = G[ev['sess']]; bad = 0
    for o in SPLITS['logo']:
        for h in inner_groups(RUN11, o):
            fg = [g for g in inner_groups(RUN11, o) if g != h]; fitm = np.isin(Ge, fg) & (ev['y'] >= 0)
            bad += int(np.isin(Ge[fitm], [o, h]).sum())                                              # training events from validation / outer test
    res['validation_or_test_events_in_fits'] = bad; uok = []
    for m, cfg, o, h, si in units15():
        u = upath(cfg, m, 'RF', o, f'in{h}', si)
        if os.path.exists(u): mt = json.loads(str(np.load(u)['meta'])); uok.append(o not in mt['fit'] and h not in mt['fit'] and mt['pred'] == [h])
    res['stored_units_ok'] = f'{sum(uok)}/{len(uok)}'; res['fit_rows_asserted_inside_fit_groups'] = True
    for k_, v in res.items(): print(k_, ':', v)
    os.makedirs(os.path.join(RUN, 'run11'), exist_ok=True); json.dump(res, open(os.path.join(RUN, 'run11', 'run11_check.json'), 'w'), indent=1, default=str)
    assert res['event_cols_equal_M6'] and mm and nm > 0 and res['BDEF_cols_equal_B'] and bad == 0 and all(uok) and len(uok) == 72, 'r15 check FAILED'
    log('RUN11 CHECK PASSED')
