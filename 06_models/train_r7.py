"""P3 r7 fit wrapper (config 'run3', PT only, Random Forest only, INNER folds of outer A-D only; never refits/tests).
Reuses train_v9.py (frozen) functions unchanged: cap, Enc, make, score, fit_unit, best/istats, save/loadu, rarity.
Feature sets (r7.1, kind key amended by r7.1a):  c1 = BEHAVIOUR-CORE (baseline, must reproduce main core RF inner scores exactly)
                      g1 = CORE + F_rare_kind_max, F_n_novel_kinds (v9kind.py, fold-wise, leave-self-out, training benign)
                      g2 = g1 without F_rare_image_max
Grid = main RF grid; selection = frozen inner rule (best(): MAIN recall, then PR-AUC, then grid order).
  python3 train_r7.py fit   [--budget 150] [--smoke]     resumable; units -> runs/pt/run3/<fset>__RF__<outer>__in<h>__s<si>.npz
  python3 train_r7.py check [--smoke]                    C1 reproduction vs main + leakage proof for kind rarity
  python3 train_r7.py status [--smoke]"""
import os, sys, time, json, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
a = argparse.ArgumentParser(); a.add_argument('mode', choices=['fit', 'check', 'status']); a.add_argument('--budget', type=float, default=150); a.add_argument('--smoke', action='store_true')
R7 = a.parse_args()
sys.argv = ['train_v9.py', 'pt', '--stage', 'inner', '--budget', str(R7.budget)] + (['--smoke'] if R7.smoke else []); __file__ = os.path.join(HERE, 'train_v9.py')
exec(open(os.path.join(HERE, 'train_v9.py')).read().split("if __name__ == '__main__':")[0])   # --stage inner: loadu refuses non-inner files
import v9kind
FSETS = ['c1', 'g1', 'g2']
RUN3 = dict(cfgs()['main'], name='run3', models=['RF'], fsets=FSETS, demo=False, all_outer=False, all_sel=False, refit_gate=True, grid=None)
_cols, _rarity = cols, rarity
def cols(cfg, fset):                                                    # r7.1 feature sets; every other config unchanged
    if cfg['name'] != 'run3': return _cols(cfg, fset)
    c = _cols(cfgs()['main'], 'core')                                   # CORE incl. its r3.1 assertion
    if fset in ('g1', 'g2'): c = c + v9kind.KCOLS
    if fset == 'g2': c = [x for x in c if x != 'F_rare_image_max']
    assert not set(c) & set(v9data.CORE_DROP['pt']), 'banned feature in run3'
    return c
def rarity(s, split, fit_g, fset='full', rare='main'):
    if fset not in FSETS: return _rarity(s, split, fit_g, fset, rare)
    R = _rarity(s, split, fit_g, 'core', rare)
    if fset == 'c1': return R
    key = ('kind', split, tuple(sorted(fit_g)))
    if key not in s['rar']:
        tb = np.isin(s['groups'][split], list(fit_g)) & (s['label'] == 'benign')       # training-benign rows of the fit groups only
        s['rar'][key] = v9kind.kind_rarity(s['n'], tb, s['art']).astype(np.float32)
    return pd.concat([R.reset_index(drop=True), s['rar'][key].reset_index(drop=True)], axis=1)
def todo_units():
    for o in SPLITS['logo']:
        for fs in FSETS:
            for h in inner_groups(RUN3, o):
                for si in range(len(grid(RUN3, 'RF'))): yield o, fs, h, si
R7_IMPORT = globals().get('R7_IMPORT', False)          # r7_validation.py imports the definitions above without running a mode
if R7.mode in ('fit', 'status') and not R7_IMPORT:
    n = dict(done=0, fitted=0, todo=0)
    for o, fs, h, si in todo_units():
        p = upath(RUN3, fs, 'RF', o, f'in{h}', si)
        if os.path.exists(p): n['done'] += 1; continue
        if R7.mode == 'status' or left() <= 0: n['todo'] += 1; continue
        fg = [g for g in inner_groups(RUN3, o) if g != h]; t = time.time()
        r, sc = fit_unit(RUN3, fs, 'RF', grid(RUN3, 'RF')[si], fg, [h])
        save(p, r, sc, cfg='run3', fset=fs, model='RF', outer=o, stage='inner', setting=grid(RUN3, 'RF')[si], fit=fg, pred=[h],
             cols=cols(RUN3, fs), cap=CAP, trees=NT, secs=round(time.time() - t, 1))
        n['done'] += 1; n['fitted'] += 1; log(f'run3 {fs} RF outer={o} in{h} s{si} ({time.time()-t:.0f}s)')
    log('RUN3', json.dumps(n), 'ALL INNER UNITS DONE' if n['todo'] == 0 else 'rerun to continue')
if R7.mode == 'check' and not R7_IMPORT:
    s = state(False); res = {}
    # (1) C1 reproduction: run3 c1 inner units == main core RF inner units (RF is bit-reproducible)
    eq, dmax = [], 0.0
    for o, fs, h, si in todo_units():
        if fs != 'c1': continue
        p3, pm = upath(RUN3, 'c1', 'RF', o, f'in{h}', si), upath(cfgs()['main'], 'core', 'RF', o, f'in{h}', si)
        if os.path.exists(p3) and os.path.exists(pm):
            r3, s3 = loadu(p3); rm, sm = loadu(pm); d = float(np.abs(s3 - sm).max()); dmax = max(dmax, d); eq.append(bool((r3 == rm).all() and d <= 1e-12))
    res['c1_units_compared'] = len(eq); res['c1_reproduces_main_core_RF'] = all(eq) if eq else None; res['c1_max_abs_score_diff'] = dmax   # RF averaging: float rounding only
    # (2) leakage proof: kind rarity for fit groups must depend only on the fit groups' TRAINING-BENIGN rows
    ex, voc = v9kind.load_kind(False); G = s['groups']['logo']; rng = np.random.default_rng(SEED)
    for o in SPLITS['logo']:
        fg = inner_groups(RUN3, o); tb = np.isin(G, fg) & (s['label'] == 'benign'); base = v9kind.kind_rarity(s['n'], tb, ex=ex)
        trn = np.isin(G, fg)
        # (a) scramble every kind token of rows OUTSIDE the fit groups (outer test group): training-fold values must not move
        e2 = ex.copy(); out = ~trn[e2.row.values]; e2.loc[out, 'tid'] = rng.integers(0, len(voc) + 50, out.sum())
        a_ = v9kind.kind_rarity(s['n'], tb, ex=e2)
        # (b) scramble tokens of NON-BENIGN rows inside the fit groups (malicious / BL): benign training rows must not move
        e3 = ex.copy(); nb = trn[e3.row.values] & (s['label'][e3.row.values] != 'benign'); e3.loc[nb, 'tid'] = rng.integers(0, len(voc) + 50, nb.sum())
        b_ = v9kind.kind_rarity(s['n'], tb, ex=e3); keep = trn & (s['label'] == 'benign')
        # (c) leave-self-out: a training-benign row with a unique kind gets the "novel" value (count 0), not log1p(1)
        res[f'outer_{o}'] = dict(test_group_scrambled_training_rows_changed=int((base[trn] != a_[trn]).any(axis=1).sum()),
                                 nonbenign_scrambled_benign_training_rows_changed=int((base[keep] != b_[keep]).any(axis=1).sum()),
                                 test_rows_changed_by_test_scramble=int((base[~trn] != a_[~trn]).any(axis=1).sum()))
    # (d) r7.1a: scrambling F_rootparent / the root's parent image must change 0 kind-rarity values (all outer folds).
    #     F_rootparent == raw parent class of the root process (v9kind.check: 100%); every root's parent is outside the
    #     session, so scramble rclass_raw of ALL processes whose parent is outside the session and rebuild the kind tokens.
    #     Positive control: scrambling in-session parents' rclass_raw must change values (the check can detect a change).
    K = v9kind.proc_table(False); cls = np.array(sorted(set(K.rclass_raw)) + ['writable_bin', 'svc', 'wmi'], dtype=object)
    def rebuild(mask):
        K2 = K.copy(); K2.loc[mask, 'rclass_raw'] = cls[rng.integers(0, len(cls), int(mask.sum()))]
        K2['rclass'] = np.where(K2.pin_session, K2.rclass_raw, v9kind.ROOT_TOKEN); return v9kind.kind_tokens(K2)[0]
    ex_root, ex_ctrl = rebuild(~K.pin_session.values), rebuild(K.pin_session.values)
    for o in SPLITS['logo']:
        fg = inner_groups(RUN3, o); tb = np.isin(G, fg) & (s['label'] == 'benign'); base = v9kind.kind_rarity(s['n'], tb, ex=ex)
        res[f'outer_{o}']['root_parent_scrambled_values_changed'] = int((base.values != v9kind.kind_rarity(s['n'], tb, ex=ex_root).values).sum())
        res[f'outer_{o}']['control_in_session_parent_scrambled_rows_changed'] = int((base.values != v9kind.kind_rarity(s['n'], tb, ex=ex_ctrl).values).any(axis=1).sum())
    res['processes_parent_outside_session_scrambled'] = int((~K.pin_session).sum()); res['distinct_kinds'] = int(len(voc))
    cnt = np.bincount(ex.tid.values[tb[ex.row.values]], minlength=len(voc)); single = np.where(cnt == 1)[0]
    if len(single):
        r1 = ex[(ex.tid == single[0]) & tb[ex.row.values]].row.iloc[0]
        kr = v9kind.kind_rarity(s['n'], tb, ex=ex)
        res['leave_self_out_example'] = dict(kind=str(voc[single[0]]), training_benign_count=1, own_F_rare_kind_max=float(kr.F_rare_kind_max[r1]),
                                             own_F_n_novel_kinds=float(kr.F_n_novel_kinds[r1]), note='own row excluded: its unique kind counts as novel (count 0 -> -log1p(0) = 0)')
    for k, v in res.items(): print(k, ':', v)
    os.makedirs(os.path.join(RUN, 'run3'), exist_ok=True); json.dump(res, open(os.path.join(RUN, 'run3', 'run3_check.json'), 'w'), indent=1, default=str)
