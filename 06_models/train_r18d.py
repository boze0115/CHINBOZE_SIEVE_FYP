"""P3 r18.6 D-only sensitivity of the r18 raw event-level classifier (config 'run12', new fset 'RAWD'; PT; INNER folds of
outer A-D only; never refits or tests; cannot replace B; RAW (D+S) stays the PRIMARY r18 result).
Reuses the frozen train_r18.py (16 features, event loader ev18, sklearn-default RF, folds) unchanged; the existing RAW units
are only read, never written. Labels (r18.6): tier D = 1, tier B = 0; tier S (and U / BL / NA) grey - excluded from training.
  python3 train_r18d.py fit    [--budget 150] [--smoke]   12 inner units -> runs/pt/run12/RAWD__RF__<outer>__in<h>__s0.npz
  python3 train_r18d.py check  [--smoke]                  r18.5 checks for RAW and RAWD units (features, 0 validation/test
                                                          events in fits, stored units 12/12 each, RAW labelled rows == r16c)
  python3 train_r18d.py status [--smoke]"""
import os, sys, time, json, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
a = argparse.ArgumentParser(); a.add_argument('mode', choices=['fit', 'check', 'status']); a.add_argument('--budget', type=float, default=150); a.add_argument('--smoke', action='store_true')
R18D = globals().get('R18D') or a.parse_args()
R18 = argparse.Namespace(mode='status', budget=R18D.budget, smoke=R18D.smoke); R18_IMPORT = True
_argv = sys.argv; sys.argv = ['train_r18.py', 'status']; __file__ = os.path.join(HERE, 'train_r18.py'); exec(open(os.path.join(HERE, 'train_r18.py')).read()); sys.argv = _argv
def y_donly(e): return np.where(e['tier'] == 'D', 1, np.where(e['tier'] == 'B', 0, -1)).astype(np.int8)     # r18.6: S grey
def fit_rawd(fit_g, pred_g):
    """train_r18.fit_raw step by step with the D-only labels."""
    s = state(False); e = ev18(s); yd = y_donly(e); Ge = s['groups']['logo'][e['sess']]; fitm = np.isin(Ge, list(fit_g))
    pos = np.where(fitm & (yd == 1))[0]; neg = np.where(fitm & (yd == 0))[0]; fi = np.concatenate([pos, neg]); assert np.isin(Ge[fi], list(fit_g)).all()
    Xf = e['X'].iloc[fi].reset_index(drop=True); enc = Enc(Xf, e['cats'], 'RF'); Zf = enc.tf(Xf)
    M = make_default(); M.fit(Zf, np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)); del Xf, Zf
    pe = np.where(np.isin(Ge, list(pred_g)))[0]
    sc = np.concatenate([score(M, 'RF', enc.tf(e['X'].iloc[pe[k:k + 200_000]].reset_index(drop=True))) for k in range(0, len(pe), 200_000)])
    return pe.astype(np.int64), sc
if globals().get('R18D_IMPORT'): pass
elif R18D.mode in ('fit', 'status'):
    n = dict(done=0, fitted=0, todo=0)
    for o, h in units18():
        p = upath(RUN12, 'RAWD', 'RF', o, f'in{h}', 0)
        if os.path.exists(p): n['done'] += 1; continue
        if R18D.mode == 'status' or left() <= 0: n['todo'] += 1; continue
        fg = [g for g in inner_groups(RUN12, o) if g != h]; assert o not in fg and h not in fg; t = time.time()
        r, sc = fit_rawd(fg, [h])
        save(p, r, sc, cfg='run12', fset='RAWD', model='RF', outer=o, stage='inner', labels='D-only (tier D = 1, B = 0; S grey)', unit='event (row index into train_v9.events())',
             setting='sklearn defaults', fit=fg, pred=[h], cols=F16, trees=10 if R18D.smoke else 100, secs=round(time.time() - t, 1))
        n['done'] += 1; n['fitted'] += 1; log(f'run12 RAWD outer={o} in{h} ({time.time()-t:.0f}s)')
    log('RUN12 RAWD', json.dumps(n), 'ALL INNER UNITS DONE' if n['todo'] == 0 else 'rerun to continue')
elif R18D.mode == 'check':
    s = state(False); e = ev18(s); Ge = s['groups']['logo'][e['sess']]; yd = y_donly(e); res = {}
    R16REF = os.path.join(os.path.expanduser('~'), 'v9_smoke', 'review_r16', 'refit') if R18D.smoke else os.path.join(HERE, 'review', 'r16', 'refit')
    res['features'] = F16; res['n_features'] = len(F16); res['banned_present'] = [c for c in F16 if c.startswith('E_act_') or c in BANNED]
    res['donly_labels'] = {'D=1': int((yd == 1).sum()), 'B=0': int((yd == 0).sum()), 'S grey (excluded)': int((e['tier'] == 'S').sum())}
    for fs, lab in (('RAW', e['y']), ('RAWD', yd)):
        leak, uok, same, n = 0, [], True, 0
        for o, h in units18():
            fg = [g for g in inner_groups(RUN12, o) if g != h]; fitm = np.isin(Ge, fg) & (lab >= 0); leak += int(np.isin(Ge[fitm], [o, h]).sum())
            u = upath(RUN12, fs, 'RF', o, f'in{h}', 0)
            if os.path.exists(u):
                mt = json.loads(str(np.load(u)['meta'])); uok.append(mt['cols'] == F16 and o not in mt['fit'] and h not in mt['fit'] and mt['pred'] == [h] and mt['fset'] == fs)
                if fs == 'RAW':
                    r, _ = loadu(u); z = np.load(os.path.join(R16REF, f'M6RFD__{o}__in{h}.npz')); same &= bool(np.array_equal(np.sort(r[e['y'][r] >= 0]), np.sort(z['ev_idx'][e['y'][z['ev_idx']] >= 0]))); n += 1
        res[f'{fs}_validation_or_test_events_in_fits'] = leak; res[f'{fs}_stored_units_ok'] = f'{sum(uok)}/{len(uok)}'
        if fs == 'RAW': res['RAW_labelled_event_rows_identical_to_r16c'] = f'{n} units, all equal: {same}'
        assert leak == 0 and all(uok) and len(uok) == 12 and (fs != 'RAW' or (same and n == 12)), f'r18.6 check FAILED for {fs}'
    assert not res['banned_present']
    for k_, v in res.items(): print(k_, ':', v)
    json.dump(res, open(os.path.join(RUN, 'run12', 'run12d_check.json'), 'w'), indent=1, default=str); log('RUN12 RAW + RAWD CHECK PASSED')
