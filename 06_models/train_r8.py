"""P3 r8 fit (config 'run4', PT, RF BEHAVIOUR-CORE, INNER folds of outer A-D only; never refits or tests).
Reuses train_v9 / train_r7 (frozen) unchanged. Models (r8.1):
  C1 = run3 c1 (reused, not refitted)
  B  = as C1 but trained on ALL training-benign rows of the fit groups (no 200k negative cap)
  HN = B + hard-negative weighting: pass 1 = B-type RF with the same setting, cross-fitted between the fit groups (each fit
       group's benign rows scored only by a model fitted on the other fit group(s)); benign rows in the top 1% of those
       cross-fitted scores get sample weight 5, every other row weight 1; then the final fit (1% and 5 fixed, not tuned).
fit_rf() follows train_v9.fit_unit step by step for RF on CORE; it only adds cap on/off and benign sample weights.
  python3 train_r8.py fit    [--budget 150] [--smoke]   units -> runs/pt/run4/{B,HN}__RF__<outer>__in<h>__s<si>.npz
  python3 train_r8.py check  [--smoke]                  (a) capped B == run3 c1; (b) pass-1 cross-fit leakage; (c) no outer-test rows
  python3 train_r8.py status [--smoke]"""
import os, sys, time, json, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
a8 = argparse.ArgumentParser(); a8.add_argument('mode', choices=['fit', 'check', 'status']); a8.add_argument('--budget', type=float, default=150); a8.add_argument('--smoke', action='store_true')
R8 = globals().get('R8') or a8.parse_args()
R7_IMPORT = True
sys.argv = ['train_r7.py', 'status', '--budget', str(R8.budget)] + (['--smoke'] if R8.smoke else []); __file__ = os.path.join(HERE, 'train_r7.py')
exec(open(os.path.join(HERE, 'train_r7.py')).read())              # train_v9 + train_r7 definitions; inner-only file guard active
HN_TOP, HN_W = 0.01, 5.0                                            # r8.1, fixed
MODELS8 = ['B', 'HN']
RUN4 = dict(RUN3, name='run4', fsets=MODELS8)
def fit_rf(p, fit_g, pred_g=(), capped=False, w_rows=None, w_val=HN_W, keep=False, score_rows=None):
    """RF on BEHAVIOUR-CORE exactly as train_v9.fit_unit(RUN3, 'c1', 'RF', ...) except: capped=False uses all training
    negatives; w_rows (row ids) get sample weight w_val (others 1). Returns rows, scores (and the model if keep)."""
    s = state(False); G = s['groups']['logo']; yt = s['ytr']['evidence']
    fitm = np.isin(G, list(fit_g)); ok = yt >= 0
    pos = np.where(fitm & ok & (yt == 1))[0]; neg = np.where(fitm & ok & (yt == 0))[0]
    if capped: neg = cap(neg, s['variant'])
    R = rarity(s, 'logo', fit_g, 'c1', 'main'); C = cols(RUN3, 'c1')
    fi = np.concatenate([pos, neg]); assert np.isin(G[fi], list(fit_g)).all()                   # (c) fit rows only from fit groups
    Xf = frame(s, C, fi, R); enc = Enc(Xf, s['cats'], 'RF'); Zf = enc.tf(Xf); M = make('RF', p, len(pos), len(neg))
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    if w_rows is None: M.fit(Zf, y)
    else:
        assert np.isin(G[w_rows], list(fit_g)).all() and (s['label'][w_rows] == 'benign').all()   # weights only on fit-group benign rows
        sw = np.where(np.isin(fi, w_rows), w_val, 1.0); M.fit(Zf, y, sample_weight=sw)
    del Xf, Zf
    pi = np.where(np.isin(G, list(pred_g)))[0] if score_rows is None else np.asarray(score_rows)
    sc = np.empty(len(pi), np.float64)
    for b in range(0, len(pi), 100_000): sc[b:b + 100_000] = score(M, 'RF', enc.tf(frame(s, C, pi[b:b + 100_000], R)))
    return (pi.astype(np.int32), sc, (M, enc, C, R)) if keep else (pi.astype(np.int32), sc)
def hn_weights(p, fit_g):
    """Pass 1: each fit group's benign rows scored by a B-type RF fitted on the other fit group(s) only; top 1% -> weight 5."""
    s = state(False); G = s['groups']['logo']; assert len(fit_g) >= 2
    rows, scs, rec = [], [], []
    for g in fit_g:
        other = [x for x in fit_g if x != g]
        br = np.where((G == g) & (s['label'] == 'benign'))[0]
        r, sc = fit_rf(p, other, score_rows=br)                                                    # B-type: no cap, same setting
        rows.append(r); scs.append(sc); rec.append(dict(scored_group=g, model_fit_groups=other, n_scored=int(len(r))))
    rows, scs = np.concatenate(rows), np.concatenate(scs); k = int(np.ceil(HN_TOP * len(rows)))
    top = rows[np.argsort(-scs, kind='stable')[:k]]
    return np.sort(top), dict(pass1=rec, n_benign_scored=int(len(rows)), n_weighted=k, cut_score=float(np.sort(scs)[::-1][k - 1])), rows, scs
def fit_model(m, p, fit_g, pred_g, keep=False):
    if m == 'B': return fit_rf(p, fit_g, pred_g, keep=keep) + ({},)
    top, info, _, _ = hn_weights(p, fit_g); out = fit_rf(p, fit_g, pred_g, w_rows=top, keep=keep)
    info['weighted_rows'] = top.tolist() if keep else None; return out + (info,)
def units8():
    for m in MODELS8:
        for o in SPLITS['logo']:
            for h in inner_groups(RUN4, o):
                for si in range(len(grid(RUN4, 'RF'))): yield m, o, h, si
if globals().get('R8_IMPORT'): pass
elif R8.mode in ('fit', 'status'):
    n = dict(done=0, fitted=0, todo=0)
    for m, o, h, si in units8():
        p = upath(RUN4, m, 'RF', o, f'in{h}', si)
        if os.path.exists(p): n['done'] += 1; continue
        if R8.mode == 'status' or left() <= 0: n['todo'] += 1; continue
        fg = [g for g in inner_groups(RUN4, o) if g != h]; assert o not in fg and h not in fg; t = time.time()
        r, sc, info = fit_model(m, grid(RUN4, 'RF')[si], fg, [h])
        save(p, r, sc, cfg='run4', fset=m, model='RF', outer=o, stage='inner', setting=grid(RUN4, 'RF')[si], fit=fg, pred=[h], capped=False,
             hn=info, cols=cols(RUN3, 'c1'), trees=NT, secs=round(time.time() - t, 1))
        n['done'] += 1; n['fitted'] += 1; log(f'run4 {m} RF outer={o} in{h} s{si} ({time.time()-t:.0f}s)')
    log('RUN4', json.dumps(n), 'ALL INNER UNITS DONE' if n['todo'] == 0 else 'rerun to continue')
elif R8.mode == 'check':
    s = state(False); G = s['groups']['logo']; res = {}
    # (a) B with the cap re-applied reproduces run3 c1 for every unit -> only the cap differs between C1 and B
    d, ok = 0.0, True
    for o in SPLITS['logo']:
        for h in inner_groups(RUN4, o):
            for si in range(len(grid(RUN4, 'RF'))):
                fg = [g for g in inner_groups(RUN4, o) if g != h]; r, sc = fit_rf(grid(RUN4, 'RF')[si], fg, [h], capped=True)
                r3, s3 = loadu(upath(RUN3, 'c1', 'RF', o, f'in{h}', si)); dd = float(np.abs(sc - s3).max()); d = max(d, dd); ok &= bool((r == r3).all() and dd <= 1e-12)
    res['a_capped_B_reproduces_run3_c1'] = ok; res['a_max_abs_diff'] = d
    # (b)+(c) HN pass 1 for every (outer, inner, setting): no benign row scored by a model that trained on it; no outer-test row anywhere
    bad_b = bad_c = 0; checked = 0
    for o in SPLITS['logo']:
        for h in inner_groups(RUN4, o):
            fg = [g for g in inner_groups(RUN4, o) if g != h]
            for si in range(len(grid(RUN4, 'RF'))):
                top, info, rows, _ = hn_weights(grid(RUN4, 'RF')[si], fg)
                for rec in info['pass1']:
                    bad_b += int(rec['scored_group'] in rec['model_fit_groups'])
                bad_c += int(np.isin(G[rows], [o, h]).sum()) + int(np.isin(G[top], [o, h]).sum())       # scored / weighted rows outside fit groups
                bad_c += int(any(g in (o, h) for rec in info['pass1'] for g in rec['model_fit_groups']))  # pass-1 fit groups
                checked += 1; u = upath(RUN4, 'HN', 'RF', o, f'in{h}', si)
                if os.path.exists(u):                                                                    # stored unit: fit / pred groups recorded
                    mt = json.loads(str(np.load(u)['meta'])); bad_c += int(o in mt['fit'] or h in mt['fit'] or mt['pred'] != [h])
    res['b_pass1_rows_scored_by_own_model'] = bad_b; res['c_outer_or_heldout_rows_in_fit_or_weights'] = bad_c; res['hn_units_checked'] = checked
    res['example_pass1'] = info
    for k, v in res.items(): print(k, ':', v)
    os.makedirs(os.path.join(RUN, 'run4'), exist_ok=True); json.dump(res, open(os.path.join(RUN, 'run4', 'run4_check.json'), 'w'), indent=1, default=str)
    assert res['a_capped_B_reproduces_run3_c1'] and bad_b == 0 and bad_c == 0, 'r8 check FAILED'
    log('RUN4 CHECK PASSED')
