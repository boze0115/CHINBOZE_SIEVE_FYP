"""P3 r20c path-class ablation (config 'run14'; PT; INNER folds of outer A-D only; never refits or tests; B and the full models
stay final, no feature is removed from them). Reuses the frozen chain (train_r18d -> train_r18 -> train_r15 -> ... -> v9).
Every file opened is logged to runs/pt/run14/files_opened_<mode>.txt (no refit / test / report file allowed).
  python3 train_r20c.py repro  [--smoke]                  all-columns refits must reproduce the frozen units (run12 RAW, run4 B at B's
                                                          frozen chosen setting, run11 M6RFD): equal row sets and max |diff| <= 1e-12
                                                          (r20c.1a), 12 units each, else STOP -> runs/pt/run14/repro_check.json
  python3 train_r20c.py fit    [--budget 150] [--smoke]   needs a passed repro: RAWNP (14), BNP (45), M6RFDNP (27), 12 units each
  python3 train_r20c.py check  [--smoke]                  columns, 0 validation / outer-test rows in fits, stored units 12/12 each
  python3 train_r20c.py status [--smoke]"""
import os, sys, builtins, time, json, argparse, numpy as np, pandas as pd
OPENED = []; _o, _nl, _rc, _rp = builtins.open, np.load, pd.read_csv, pd.read_pickle
def _rec(p):
    try: OPENED.append(os.path.abspath(os.fspath(p)))
    except TypeError: pass
builtins.open = lambda f, *a, **k: (_rec(f), _o(f, *a, **k))[1]; np.load = lambda f, *a, **k: (_rec(f), _nl(f, *a, **k))[1]
pd.read_csv = lambda f, *a, **k: (_rec(f), _rc(f, *a, **k))[1]; pd.read_pickle = lambda f, *a, **k: (_rec(f), _rp(f, *a, **k))[1]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
a20 = argparse.ArgumentParser(); a20.add_argument('mode', choices=['repro', 'fit', 'check', 'status']); a20.add_argument('--budget', type=float, default=150); a20.add_argument('--smoke', action='store_true')
R20C = globals().get('R20C') or a20.parse_args()
R18D = argparse.Namespace(mode='status', budget=R20C.budget, smoke=R20C.smoke); R18D_IMPORT = True
_argv = sys.argv; sys.argv = ['train_r18d.py', 'status']; __file__ = os.path.join(HERE, 'train_r18d.py'); exec(open(os.path.join(HERE, 'train_r18d.py')).read()); sys.argv = _argv
PATH5 = ['F_share_path_sys32', 'F_share_path_winother', 'F_share_path_progfiles', 'F_share_path_writable', 'F_share_path_other']      # r20c (fixed)
COLS = {'RAWNP': [c for c in F16 if c not in ('E_pclass', 'E_curdir_pclass')], 'BNP': [c for c in cols(RUN3, 'c1') if c not in PATH5], 'M6RFDNP': [c for c in M6COLS if c != 'E_pclass']}
FULL = {'RAWNP': F16, 'BNP': cols(RUN3, 'c1'), 'M6RFDNP': M6COLS}
assert len(COLS['RAWNP']) == 14 and len(COLS['BNP']) == 45 and len(COLS['M6RFDNP']) == 27 and all(set(FULL[k]) - set(COLS[k]) for k in COLS), 'r20c column counts'
RUN14 = dict(RUN3, name='run14', fsets=list(COLS), grid=None)
def fit_raw_cols(keep, fit_g, pred_g):
    """train_r18.fit_raw step by step, restricted to `keep`."""
    s = state(False); e = ev18(s); Ge = s['groups']['logo'][e['sess']]; fitm = np.isin(Ge, list(fit_g))
    pos = np.where(fitm & (e['y'] == 1))[0]; neg = np.where(fitm & (e['y'] == 0))[0]; fi = np.concatenate([pos, neg]); assert np.isin(Ge[fi], list(fit_g)).all()
    Xa = e['X'][keep]; cats = [c for c in e['cats'] if c in keep]; Xf = Xa.iloc[fi].reset_index(drop=True); enc = Enc(Xf, cats, 'RF'); Zf = enc.tf(Xf)
    M = make_default(); M.fit(Zf, np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)); del Xf, Zf
    pe = np.where(np.isin(Ge, list(pred_g)))[0]
    sc = np.concatenate([score(M, 'RF', enc.tf(Xa.iloc[pe[k:k + 200_000]].reset_index(drop=True))) for k in range(0, len(pe), 200_000)])
    return pe.astype(np.int64), sc
def fit_b_cols(keep, p, fit_g, pred_g):
    """train_r13.fit_algo(algo='RF') (= B) step by step, restricted to `keep`."""
    s = state(False); G = s['groups']['logo']; yt = s['ytr']['evidence']; fitm = np.isin(G, list(fit_g)); ok = yt >= 0
    pos = np.where(fitm & ok & (yt == 1))[0]; neg = np.where(fitm & ok & (yt == 0))[0]; R = rarity(s, 'logo', fit_g, 'c1', 'main')
    fi = np.concatenate([pos, neg]); assert np.isin(G[fi], list(fit_g)).all()
    Xf = frame(s, keep, fi, R); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    enc = Enc(Xf, s['cats'], 'RF'); Zf = enc.tf(Xf); M = make('RF', p, int(y.sum()), len(neg)); M.fit(Zf, y); del Xf, Zf
    pi = np.where(np.isin(G, list(pred_g)))[0]; sc = np.empty(len(pi), np.float64)
    for b in range(0, len(pi), 100_000): sc[b:b + 100_000] = score(M, 'RF', enc.tf(frame(s, keep, pi[b:b + 100_000], R)))
    return pi.astype(np.int32), sc
def fit_m6_cols(keep, fit_g, pred_g):
    """train_r15.fit_events(default=True) step by step, restricted to `keep` (as review/r17_aggregation.py)."""
    s = state(False); ev = events(s); ES_ = ev['sess']; G_ = s['groups']['logo'][ES_]; fitm = np.isin(G_, list(fit_g))
    pos = np.where(fitm & (ev['y'] == 1))[0]; neg = np.where(fitm & (ev['y'] == 0))[0]; fi = np.concatenate([pos, neg]); assert np.isin(G_[fi], list(fit_g)).all()
    Xa = ev['X'][keep]; cats = [c for c in ev['cats'] if c in keep]; Xf = Xa.iloc[fi].reset_index(drop=True); enc = Enc(Xf, cats, 'RF'); Zf = enc.tf(Xf)
    M = make_default(); M.fit(Zf, np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)); del Xf, Zf
    pe = np.where(np.isin(G_, list(pred_g)))[0]; smax = np.full(s['n'], -np.inf)
    for k in range(0, len(pe), 200_000):
        b = pe[k:k + 200_000]; np.maximum.at(smax, ES_[b], score(M, 'RF', enc.tf(Xa.iloc[b].reset_index(drop=True))))
    pi = np.where(np.isin(s['groups']['logo'], list(pred_g)))[0]; assert np.isfinite(smax[pi]).all(); return pi.astype(np.int32), smax[pi]
def bset(o): return best(RUN4, 'B', 'RF', o)['setting']                                               # B's FROZEN chosen setting (not re-selected)
def fit_one(fs, keep, o, h):
    fg = [g for g in inner_groups(RUN14, o) if g != h]; assert o not in fg and h not in fg
    if fs == 'RAWNP': return fit_raw_cols(keep, fg, [h])
    if fs == 'BNP': return fit_b_cols(keep, GRID['RF'][bset(o)], fg, [h])
    return fit_m6_cols(keep, fg, [h])
REF = {'RAWNP': lambda o, h: loadu(upath(RUN12, 'RAW', 'RF', o, f'in{h}', 0)), 'BNP': lambda o, h: loadu(upath(RUN4, 'B', 'RF', o, f'in{h}', bset(o))),
       'M6RFDNP': lambda o, h: loadu(upath(RUN11D, 'M6RFD', 'RF', o, f'in{h}', 0))}
TOL = {'RAWNP': 1e-12, 'BNP': 1e-12, 'M6RFDNP': 1e-12}                                    # r20c.1a: max |diff| <= 1e-12 for all three; row sets must be equal
def si_of(fs, o): return bset(o) if fs == 'BNP' else 0
R14D = os.path.join(RUN, 'run14'); os.makedirs(R14D, exist_ok=True)
def write_opened():
    paths = sorted(set(OPENED)); _o(os.path.join(R14D, f'files_opened_{R20C.mode}.txt'), 'w').write('\n'.join(paths) + '\n')
    bad = [p for p in paths if any(b in p.replace(HERE, '') for b in ('__refit__', os.sep + 'report' + os.sep, 'test'))]
    if bad: print('STOP: forbidden file opened:', bad); sys.exit(1)
if globals().get('R20C_IMPORT'): pass
elif R20C.mode == 'repro':
    res = {}
    for fs in COLS:
        ok, d = True, 0.0
        for o, h in units18():
            r, sc = fit_one(fs, FULL[fs], o, h); r0, s0 = REF[fs](o, h); dd = float(np.abs(sc - s0).max()); d = max(d, dd); e_ = bool((r == r0).all() and dd <= TOL[fs]); ok &= e_
            log(f'repro {fs} (all columns) {o} in{h}: max diff {dd:.2e} {"OK" if e_ else "DIFFERS"}')
        res[fs] = dict(all_columns_reproduce_frozen=ok, max_abs_diff=d, tolerance=TOL[fs], frozen_reference={'RAWNP': 'run12 RAW', 'BNP': 'run4 B (frozen chosen setting)', 'M6RFDNP': 'run11 M6RFD'}[fs])
    json.dump(res, _o(os.path.join(R14D, 'repro_check.json'), 'w'), indent=1); write_opened(); print(json.dumps(res, indent=1))
    if not all(v['all_columns_reproduce_frozen'] for v in res.values()): print('STOP: an all-columns refit does not reproduce its frozen units'); sys.exit(1)
    log('R20C REPRO PASSED')
elif R20C.mode in ('fit', 'status'):
    rc = os.path.join(R14D, 'repro_check.json')
    if not (os.path.exists(rc) and all(v['all_columns_reproduce_frozen'] for v in json.load(_o(rc)).values())): print('STOP: run "repro" first; it must pass'); sys.exit(1)
    n = dict(done=0, fitted=0, todo=0)
    for fs, keep in COLS.items():
        for o, h in units18():
            p = upath(RUN14, fs, 'RF', o, f'in{h}', si_of(fs, o))
            if os.path.exists(p): n['done'] += 1; continue
            if R20C.mode == 'status' or left() <= 0: n['todo'] += 1; continue
            t = time.time(); r, sc = fit_one(fs, keep, o, h); fg = [g for g in inner_groups(RUN14, o) if g != h]
            save(p, r, sc, cfg='run14', fset=fs, model='RF', outer=o, stage='inner', cols=keep, dropped=sorted(set(FULL[fs]) - set(keep)), fit=fg, pred=[h],
                 setting=GRID['RF'][bset(o)] if fs == 'BNP' else 'sklearn defaults', secs=round(time.time() - t, 1))
            n['done'] += 1; n['fitted'] += 1; log(f'run14 {fs} {o} in{h} ({time.time()-t:.0f}s)')
    write_opened(); log('RUN14', json.dumps(n), 'ALL INNER UNITS DONE' if n['todo'] == 0 else 'rerun to continue')
elif R20C.mode == 'check':
    res = {}
    for fs, keep in COLS.items():
        uok = []
        for o, h in units18():
            u = upath(RUN14, fs, 'RF', o, f'in{h}', si_of(fs, o))
            if os.path.exists(u): mt = json.loads(str(np.load(u)['meta'])); uok.append(mt['cols'] == keep and o not in mt['fit'] and h not in mt['fit'] and mt['pred'] == [h])
        res[fs] = dict(n_cols=len(keep), dropped=sorted(set(FULL[fs]) - set(keep)), stored_units_ok=f'{sum(uok)}/{len(uok)}')
        assert all(uok) and len(uok) == 12, f'r20c check FAILED for {fs}'
    res['fit_rows_asserted_inside_fit_groups'] = True
    json.dump(res, _o(os.path.join(R14D, 'run14_check.json'), 'w'), indent=1); write_opened(); print(json.dumps(res, indent=1)); log('RUN14 CHECK PASSED')
