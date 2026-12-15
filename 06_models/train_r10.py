"""P3 r10 fit (config 'run6', PT, RF BEHAVIOUR-CORE, INNER folds of outer A-D only; never refits or tests).
Reuses train_r9 / r8 / r7 / v9 (frozen) unchanged. BA8 (r10.1) = B (all training benign, same grid, best()) with the
frozen A8 masked rarity: rare='masked' (v9data.rarity -> template rarity and novel-template count from the masked
templates; no program-name rarity), so no tool name, path or file name enters any feature. fit_rare(rare='main') is B.
  python3 train_r10.py fit    [--budget 150] [--smoke]   units -> runs/pt/run6/BA8__RF__<outer>__in<h>__s<si>.npz
  python3 train_r10.py check  [--smoke]                  r10.4: (a) rare='main' == run4 B; (b) BA8 columns; (c) no validation/test row
  python3 train_r10.py status [--smoke]
E1 / E2 are score averages formed in review/r10_validation.py (no fit)."""
import os, sys, time, json, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
a10 = argparse.ArgumentParser(); a10.add_argument('mode', choices=['fit', 'check', 'status']); a10.add_argument('--budget', type=float, default=150); a10.add_argument('--smoke', action='store_true')
R10 = globals().get('R10') or a10.parse_args()
R9 = argparse.Namespace(mode='status', budget=R10.budget, smoke=R10.smoke); R9_IMPORT = True
__file__ = os.path.join(HERE, 'train_r9.py'); exec(open(os.path.join(HERE, 'train_r9.py')).read())   # train_r9/r8/r7/v9; inner-only guard
RUN6 = dict(RUN3, name='run6', fsets=['BA8'])
def cols_for(rare):
    C = cols(RUN3, 'c1')
    return [c for c in C if c != 'F_rare_image_max'] if rare == 'masked' else C
def fit_rare(p, fit_g, pred_g=(), rare='masked', keep=False):
    """train_r9.fit_aug(k=0) (= train_r8 B) step by step; only the rarity source differs (rare='main' -> B)."""
    s = state(False); G = s['groups']['logo']; yt = s['ytr']['evidence']
    fitm = np.isin(G, list(fit_g)); ok = yt >= 0
    pos = np.where(fitm & ok & (yt == 1))[0]; neg = np.where(fitm & ok & (yt == 0))[0]
    R = rarity(s, 'logo', fit_g, 'c1', rare); C = cols_for(rare)
    fi = np.concatenate([pos, neg]); assert np.isin(G[fi], list(fit_g)).all()                      # (c) fit rows only from fit groups
    Xf = frame(s, C, fi, R); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    enc = Enc(Xf, s['cats'], 'RF'); Zf = enc.tf(Xf); M = make('RF', p, int(y.sum()), len(neg)); M.fit(Zf, y); del Xf, Zf
    pi = np.where(np.isin(G, list(pred_g)))[0]; sc = np.empty(len(pi), np.float64)
    for b in range(0, len(pi), 100_000): sc[b:b + 100_000] = score(M, 'RF', enc.tf(frame(s, C, pi[b:b + 100_000], R)))
    return (pi.astype(np.int32), sc) + (((M, enc, C, R),) if keep else ())
def units10():
    for o in SPLITS['logo']:
        for h in inner_groups(RUN6, o):
            for si in range(len(grid(RUN6, 'RF'))): yield o, h, si
if globals().get('R10_IMPORT'): pass
elif R10.mode in ('fit', 'status'):
    n = dict(done=0, fitted=0, todo=0)
    for o, h, si in units10():
        p = upath(RUN6, 'BA8', 'RF', o, f'in{h}', si)
        if os.path.exists(p): n['done'] += 1; continue
        if R10.mode == 'status' or left() <= 0: n['todo'] += 1; continue
        fg = [g for g in inner_groups(RUN6, o) if g != h]; assert o not in fg and h not in fg; t = time.time()
        r, sc = fit_rare(grid(RUN6, 'RF')[si], fg, [h], rare='masked')
        save(p, r, sc, cfg='run6', fset='BA8', model='RF', outer=o, stage='inner', setting=grid(RUN6, 'RF')[si], fit=fg, pred=[h],
             rare='masked', mask_rules=v9data.MASK_RULES, cols=cols_for('masked'), trees=NT, secs=round(time.time() - t, 1))
        n['done'] += 1; n['fitted'] += 1; log(f'run6 BA8 RF outer={o} in{h} s{si} ({time.time()-t:.0f}s)')
    log('RUN6', json.dumps(n), 'ALL INNER UNITS DONE' if n['todo'] == 0 else 'rerun to continue')
elif R10.mode == 'check':
    s = state(False); G = s['groups']['logo']; res = {}
    # (a) the same code with rare='main' reproduces run4 B for every unit
    d, ok = 0.0, True
    for o, h, si in units10():
        fg = [g for g in inner_groups(RUN6, o) if g != h]; r, sc = fit_rare(grid(RUN6, 'RF')[si], fg, [h], rare='main')
        r4, s4 = loadu(upath(RUN4, 'B', 'RF', o, f'in{h}', si)); dd = float(np.abs(sc - s4).max()); d = max(d, dd); ok &= bool((r == r4).all() and dd <= 1e-12)
    res['a_main_rarity_reproduces_run4_B'] = ok; res['a_max_abs_diff'] = d
    # (b) BA8 columns: no program-name rarity, no time / host / banned column; template rarity comes from the masked tokens
    Cm = cols_for('masked'); Cb = cols(RUN3, 'c1')
    banned = [c for c in Cm if c in v9data.CORE_DROP['pt'] or any(x in c.lower() for x in ('hour', 'host', 'time_of', 'weekday'))]
    Rm = rarity(s, 'logo', ['B', 'C'], 'c1', 'masked'); Rr = rarity(s, 'logo', ['B', 'C'], 'c1', 'main')
    res['b_image_rarity_in_BA8'] = 'F_rare_image_max' in Cm or 'F_rare_image_max' in Rm.columns
    res['b_BA8_cols_equal_B_minus_image_rarity'] = Cm == [c for c in Cb if c != 'F_rare_image_max']; res['b_banned_or_time_host_cols'] = banned
    res['b_masked_template_rarity_differs_from_main'] = bool((Rm.F_rare_template_max.values != Rr.F_rare_template_max.values).any())
    res['b_mask_rules'] = v9data.MASK_RULES
    unitc = []
    for o, h, si in units10():
        u = upath(RUN6, 'BA8', 'RF', o, f'in{h}', si)
        if os.path.exists(u):
            mt = json.loads(str(np.load(u)['meta'])); unitc.append(mt['cols'] == Cm and mt['rare'] == 'masked' and o not in mt['fit'] and h not in mt['fit'] and mt['pred'] == [h])
    res['b_c_stored_units_ok'] = f'{sum(unitc)}/{len(unitc)}'
    # (c) no validation-group or outer-test row in any fit: asserted inside fit_rare for every fit above; recorded groups checked
    res['c_fit_rows_asserted_inside_fit_groups'] = True
    for k_, v in res.items(): print(k_, ':', v)
    os.makedirs(os.path.join(RUN, 'run6'), exist_ok=True); json.dump(res, open(os.path.join(RUN, 'run6', 'run6_check.json'), 'w'), indent=1, default=str)
    assert res['a_main_rarity_reproduces_run4_B'] and not res['b_image_rarity_in_BA8'] and res['b_BA8_cols_equal_B_minus_image_rarity'] and not banned \
        and res['b_masked_template_rarity_differs_from_main'] and all(unitc), 'r10 check FAILED'
    log('RUN6 CHECK PASSED')
