"""P3 r13 fit (config 'run9', PT, BEHAVIOUR-CORE, INNER folds of outer A-D only; never refits or tests).
Reuses train_r10 / r9 / r8 / r7 / v9 (frozen) unchanged. Candidate (r13.1, one only): ET = sklearn ExtraTreesClassifier,
B's CORE columns, ALL training-benign rows, n_estimators=NT, max_features='sqrt', class_weight='balanced_subsample',
bootstrap=False, random_state=SEED, grid = RF's {min_samples_leaf 5, 20} x {max_depth 8, 16}; best(); rule W 0.80.
fit_algo() follows train_r10.fit_rare(rare='main') (= B) step by step; only the estimator differs (algo='RF' -> frozen
make('RF') = B; algo='ET' -> Extra Trees). Encoding and scoring are B's (one-hot; predict_proba, float64).
  python3 train_r13.py fit    [--budget 150] [--smoke]   units -> runs/pt/run9/ET__RF__<outer>__in<h>__s<si>.npz
Units use the engine's model key 'RF' (feature-set name 'ET'): the frozen grid()/best() then give RF's grid, which r13.1
prescribes for ET; every unit's meta records estimator='ExtraTreesClassifier'.
  python3 train_r13.py check  [--smoke]                  r13.2: RF path == run4 B; columns; fit rows; stored units
  python3 train_r13.py status [--smoke]"""
import os, sys, time, json, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
a13 = argparse.ArgumentParser(); a13.add_argument('mode', choices=['fit', 'check', 'status']); a13.add_argument('--budget', type=float, default=150); a13.add_argument('--smoke', action='store_true')
R13 = globals().get('R13') or a13.parse_args()
R10 = argparse.Namespace(mode='status', budget=R13.budget, smoke=R13.smoke); R10_IMPORT = True
__file__ = os.path.join(HERE, 'train_r10.py'); exec(open(os.path.join(HERE, 'train_r10.py')).read())   # frozen chain; inner-only guard
from sklearn.ensemble import ExtraTreesClassifier
RUN9 = dict(RUN3, name='run9', fsets=['ET'], grid=None)                    # model key 'RF' -> frozen RF grid (r13.1)
MK = 'RF'
def make_et(p): return ExtraTreesClassifier(n_estimators=NT, max_features='sqrt', class_weight='balanced_subsample', bootstrap=False,
                                            random_state=SEED, n_jobs=-1, **p)
def fit_algo(p, fit_g, pred_g=(), algo='ET', keep=False):
    """train_r10.fit_rare(rare='main') step by step; only the estimator differs."""
    s = state(False); G = s['groups']['logo']; yt = s['ytr']['evidence']
    fitm = np.isin(G, list(fit_g)); ok = yt >= 0
    pos = np.where(fitm & ok & (yt == 1))[0]; neg = np.where(fitm & ok & (yt == 0))[0]
    R = rarity(s, 'logo', fit_g, 'c1', 'main'); C = cols(RUN3, 'c1')
    fi = np.concatenate([pos, neg]); assert np.isin(G[fi], list(fit_g)).all()                       # 0 rows outside the fit groups
    Xf = frame(s, C, fi, R); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    enc = Enc(Xf, s['cats'], 'RF'); Zf = enc.tf(Xf); M = make('RF', p, int(y.sum()), len(neg)) if algo == 'RF' else make_et(p); M.fit(Zf, y); del Xf, Zf
    pi = np.where(np.isin(G, list(pred_g)))[0]; sc = np.empty(len(pi), np.float64)
    for b in range(0, len(pi), 100_000): sc[b:b + 100_000] = score(M, 'RF', enc.tf(frame(s, C, pi[b:b + 100_000], R)))   # predict_proba, float64
    return (pi.astype(np.int32), sc) + (((M, enc, C, R),) if keep else ())
def units13():
    for o in SPLITS['logo']:
        for h in inner_groups(RUN9, o):
            for si in range(len(grid(RUN9, MK))): yield o, h, si
if globals().get('R13_IMPORT'): pass
elif R13.mode in ('fit', 'status'):
    n = dict(done=0, fitted=0, todo=0)
    for o, h, si in units13():
        p = upath(RUN9, 'ET', MK, o, f'in{h}', si)
        if os.path.exists(p): n['done'] += 1; continue
        if R13.mode == 'status' or left() <= 0: n['todo'] += 1; continue
        fg = [g for g in inner_groups(RUN9, o) if g != h]; assert o not in fg and h not in fg; t = time.time()
        r, sc = fit_algo(grid(RUN9, MK)[si], fg, [h], algo='ET')
        save(p, r, sc, cfg='run9', fset='ET', model=MK, outer=o, stage='inner', setting=grid(RUN9, MK)[si], fit=fg, pred=[h],
             estimator='ExtraTreesClassifier', bootstrap=False, cols=cols(RUN3, 'c1'), trees=NT, secs=round(time.time() - t, 1))
        n['done'] += 1; n['fitted'] += 1; log(f'run9 ET outer={o} in{h} s{si} ({time.time()-t:.0f}s)')
    log('RUN9', json.dumps(n), 'ALL INNER UNITS DONE' if n['todo'] == 0 else 'rerun to continue')
elif R13.mode == 'check':
    s = state(False); res = {}
    d, ok = 0.0, True                                                       # same code with RandomForestClassifier reproduces run4 B
    for o, h, si in units13():
        fg = [g for g in inner_groups(RUN9, o) if g != h]; r, sc = fit_algo(grid(RUN9, MK)[si], fg, [h], algo='RF')
        r4, s4 = loadu(upath(RUN4, 'B', 'RF', o, f'in{h}', si)); dd = float(np.abs(sc - s4).max()); d = max(d, dd); ok &= bool((r == r4).all() and dd <= 1e-12)
    res['rf_path_reproduces_run4_B'] = ok; res['rf_path_max_abs_diff'] = d
    Cc = cols(RUN3, 'c1'); Cb = json.loads(str(np.load(upath(RUN4, 'B', 'RF', 'A', 'inB', 0))['meta']))['cols']
    banned = [x for x in Cc if x in v9data.CORE_DROP['pt'] or any(k in x.lower() for k in ('_src', 'hour', 'host', 'time_of', 'weekday'))]
    res['cols_equal_B'] = Cc == Cb; res['banned_or_source_host_time_cols'] = banned; res['grid_equals_RF_grid'] = grid(RUN9, MK) == [dict(min_samples_leaf=a, max_depth=b) for a in (5, 20) for b in (8, 16)]
    et = make_et(GRID['RF'][0]).get_params(); res['et_params'] = {k: et[k] for k in ('n_estimators', 'max_features', 'class_weight', 'bootstrap', 'random_state')}
    uok = []
    for o, h, si in units13():
        u = upath(RUN9, 'ET', MK, o, f'in{h}', si)
        if os.path.exists(u): mt = json.loads(str(np.load(u)['meta'])); uok.append(mt['cols'] == Cc and mt['estimator'] == 'ExtraTreesClassifier' and o not in mt['fit'] and h not in mt['fit'] and mt['pred'] == [h])
    res['stored_units_ok'] = f'{sum(uok)}/{len(uok)}'; res['fit_rows_asserted_inside_fit_groups'] = True
    for k_, v in res.items(): print(k_, ':', v)
    os.makedirs(os.path.join(RUN, 'run9'), exist_ok=True); json.dump(res, open(os.path.join(RUN, 'run9', 'run9_check.json'), 'w'), indent=1, default=str)
    assert ok and res['cols_equal_B'] and not banned and res['grid_equals_RF_grid'] and all(uok) and res['et_params']['bootstrap'] is False, 'r13 check FAILED'
    log('RUN9 CHECK PASSED')
