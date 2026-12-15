"""P3 r9 fit (config 'run5', PT, RF BEHAVIOUR-CORE, INNER folds of outer A-D only; never refits or tests).
Reuses train_r8 / train_r7 / train_v9 (frozen) unchanged. AUG-k (r9.1), k in {1, 3}: B (all training benign, same grid,
best()) plus, for each fit-group malicious training session, k extra copies (label 1, weight 1) in which each of
F_rare_image_max, F_rare_template_max, F_n_novel_templates is independently replaced with probability 0.5 (at least one
replaced) by a value drawn at random from the training-benign rows of the SAME fit (the rarity frame R that fit uses:
fold-wise, leave-self-out). Fixed seed (train_v9 SEED). fit_aug(k=0) is train_r8 B exactly.
  python3 train_r9.py fit    [--budget 150] [--smoke]   units -> runs/pt/run5/{AUG1,AUG3}__RF__<outer>__in<h>__s<si>.npz
  python3 train_r9.py check  [--smoke]                  r9.4 (a)-(d)
  python3 train_r9.py status [--smoke]"""
import os, sys, time, json, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
a9 = argparse.ArgumentParser(); a9.add_argument('mode', choices=['fit', 'check', 'status']); a9.add_argument('--budget', type=float, default=150); a9.add_argument('--smoke', action='store_true')
R9 = globals().get('R9') or a9.parse_args()
R8 = argparse.Namespace(mode='status', budget=R9.budget, smoke=R9.smoke); R8_IMPORT = True
__file__ = os.path.join(HERE, 'train_r8.py'); exec(open(os.path.join(HERE, 'train_r8.py')).read())   # train_r8 + r7 + v9; inner-only guard
NOV = ['F_rare_image_max', 'F_rare_template_max', 'F_n_novel_templates']; KS = {'AUG1': 1, 'AUG3': 3}; P_REPLACE = 0.5
RUN5 = dict(RUN3, name='run5', fsets=list(KS))
def aug_plan(fit_g, k, R):
    """Deterministic augmentation plan for one fit: source malicious rows, replacement mask, sampled training-benign rows."""
    s = state(False); G = s['groups']['logo']; yt = s['ytr']['evidence']
    pos = np.where(np.isin(G, list(fit_g)) & (yt == 1))[0]; tb = np.where(np.isin(G, list(fit_g)) & (s['label'] == 'benign'))[0]
    rng = np.random.default_rng(SEED); src = np.tile(pos, k)
    mask = rng.random((len(src), len(NOV))) < P_REPLACE
    while (~mask.any(axis=1)).any():                                     # at least one feature replaced per copy
        z = ~mask.any(axis=1); mask[z] = rng.random((int(z.sum()), len(NOV))) < P_REPLACE
    samp = tb[rng.integers(0, len(tb), size=(len(src), len(NOV)))]       # one benign row per (copy, feature)
    vals = np.column_stack([R[c].values[samp[:, j]] for j, c in enumerate(NOV)])
    return dict(src=src, mask=mask, samp=samp, vals=vals, pos=pos, tb=tb)
def fit_aug(p, fit_g, pred_g=(), k=0, keep=False, score_rows=None, plan=False):
    """train_r8.fit_rf (B: no cap, no weights) step by step, plus k augmented copies of the fit-group malicious rows."""
    s = state(False); G = s['groups']['logo']; yt = s['ytr']['evidence']
    fitm = np.isin(G, list(fit_g)); ok = yt >= 0
    pos = np.where(fitm & ok & (yt == 1))[0]; neg = np.where(fitm & ok & (yt == 0))[0]
    R = rarity(s, 'logo', fit_g, 'c1', 'main'); C = cols(RUN3, 'c1')
    fi = np.concatenate([pos, neg]); assert np.isin(G[fi], list(fit_g)).all()
    Xf = frame(s, C, fi, R); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int); A_ = None
    if k > 0:
        A_ = aug_plan(fit_g, k, R); Xa = frame(s, C, A_['src'], R)
        for j, c in enumerate(NOV): Xa.loc[A_['mask'][:, j], c] = A_['vals'][A_['mask'][:, j], j]
        Xf = pd.concat([Xf, Xa], ignore_index=True); y = np.r_[y, np.ones(len(Xa), int)]
    enc = Enc(Xf, s['cats'], 'RF'); Zf = enc.tf(Xf); M = make('RF', p, int(y.sum()), len(neg)); M.fit(Zf, y); del Xf, Zf
    pi = np.where(np.isin(G, list(pred_g)))[0] if score_rows is None else np.asarray(score_rows)
    sc = np.empty(len(pi), np.float64)
    for b in range(0, len(pi), 100_000): sc[b:b + 100_000] = score(M, 'RF', enc.tf(frame(s, C, pi[b:b + 100_000], R)))
    out = (pi.astype(np.int32), sc) + (((M, enc, C, R),) if keep else ()) + ((A_,) if plan else ())
    return out
def units9():
    for m, k in KS.items():
        for o in SPLITS['logo']:
            for h in inner_groups(RUN5, o):
                for si in range(len(grid(RUN5, 'RF'))): yield m, k, o, h, si
if globals().get('R9_IMPORT'): pass
elif R9.mode in ('fit', 'status'):
    n = dict(done=0, fitted=0, todo=0)
    for m, k, o, h, si in units9():
        p = upath(RUN5, m, 'RF', o, f'in{h}', si)
        if os.path.exists(p): n['done'] += 1; continue
        if R9.mode == 'status' or left() <= 0: n['todo'] += 1; continue
        fg = [g for g in inner_groups(RUN5, o) if g != h]; assert o not in fg and h not in fg; t = time.time()
        r, sc = fit_aug(grid(RUN5, 'RF')[si], fg, [h], k=k)
        save(p, r, sc, cfg='run5', fset=m, model='RF', outer=o, stage='inner', setting=grid(RUN5, 'RF')[si], fit=fg, pred=[h], k=k,
             p_replace=P_REPLACE, novelty=NOV, cols=cols(RUN3, 'c1'), trees=NT, secs=round(time.time() - t, 1))
        n['done'] += 1; n['fitted'] += 1; log(f'run5 {m} RF outer={o} in{h} s{si} ({time.time()-t:.0f}s)')
    log('RUN5', json.dumps(n), 'ALL INNER UNITS DONE' if n['todo'] == 0 else 'rerun to continue')
elif R9.mode == 'check':
    s = state(False); G = s['groups']['logo']; L = s['label']; res = {}
    # (a) AUG with k=0 reproduces run4 B for every unit
    d, ok = 0.0, True
    for o in SPLITS['logo']:
        for h in inner_groups(RUN5, o):
            for si in range(len(grid(RUN5, 'RF'))):
                fg = [g for g in inner_groups(RUN5, o) if g != h]; r, sc = fit_aug(grid(RUN5, 'RF')[si], fg, [h], k=0)
                r4, s4 = loadu(upath(RUN4, 'B', 'RF', o, f'in{h}', si)); dd = float(np.abs(sc - s4).max()); d = max(d, dd); ok &= bool((r == r4).all() and dd <= 1e-12)
    res['a_k0_reproduces_run4_B'] = ok; res['a_max_abs_diff'] = d
    # (b) + (c) for every (outer, inner, k): copied / sampled rows only from the fit groups; values = that fit's R at a training-benign row
    bad_b = bad_c = n_rep = n_cp = 0
    for o in SPLITS['logo']:
        for h in inner_groups(RUN5, o):
            fg = [g for g in inner_groups(RUN5, o) if g != h]; R = rarity(s, 'logo', fg, 'c1', 'main')
            tbm = np.isin(G, fg) & (L == 'benign')
            for m, k in KS.items():
                A_ = aug_plan(fg, k, R); n_cp += len(A_['src'])
                bad_b += int(np.isin(G[A_['src']], [o, h]).sum() + np.isin(G[A_['samp']], [o, h]).sum())
                bad_b += int((~np.isin(G[A_['src']], fg)).sum() + (~np.isin(G[A_['samp']], fg)).sum())
                bad_c += int((L[A_['src']] != 'malicious').sum() + (~tbm[A_['samp']]).sum())                 # copies are malicious, samples training benign
                for j, c in enumerate(NOV):
                    mk = A_['mask'][:, j]; n_rep += int(mk.sum())
                    bad_c += int((A_['vals'][mk, j] != R[c].values[A_['samp'][mk, j]]).sum())               # value = R of the sampled row (same fit)
                res.setdefault('copies_per_k', {})[m] = len(A_['src']); res.setdefault('mask_share', {})[m] = A_['mask'].mean(axis=0).round(3).tolist()
                res.setdefault('min_replaced_per_copy', {})[m] = int(A_['mask'].sum(axis=1).min())
    res['b_rows_outside_fit_groups_or_from_validation_or_test'] = bad_b; res['c_bad_replacement_values_or_sources'] = bad_c
    res['copies_checked'] = n_cp; res['replacements_checked'] = n_rep
    # (d) features: identical to B / CORE, no time, host or tool-name feature
    Cb = cols(RUN3, 'c1'); unitc = []
    for m, k, o, h, si in units9():
        u = upath(RUN5, m, 'RF', o, f'in{h}', si)
        if os.path.exists(u): unitc.append(json.loads(str(np.load(u)['meta']))['cols'] == Cb)
    b4 = json.loads(str(np.load(upath(RUN4, 'B', 'RF', 'A', 'inB', 0))['meta']))['cols']
    banned = [c for c in Cb if c in v9data.CORE_DROP['pt'] or any(x in c.lower() for x in ('hour', 'host', 'time_of', 'weekday'))]
    res['d_cols_equal_B'] = bool(Cb == b4); res['d_units_with_B_cols'] = f'{sum(unitc)}/{len(unitc)}'; res['d_banned_or_time_host_cols'] = banned
    for k_, v in res.items(): print(k_, ':', v)
    os.makedirs(os.path.join(RUN, 'run5'), exist_ok=True); json.dump(res, open(os.path.join(RUN, 'run5', 'run5_check.json'), 'w'), indent=1, default=str)
    assert res['a_k0_reproduces_run4_B'] and bad_b == 0 and bad_c == 0 and res['d_cols_equal_B'] and all(unitc) and not banned, 'r9 check FAILED'
    log('RUN5 CHECK PASSED')
