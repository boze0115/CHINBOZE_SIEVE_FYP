"""P3 r14 fit (config 'run10', PT, RF BEHAVIOUR-CORE, INNER folds of outer A-D only; never refits or tests).
Reuses train_r13 / r10 / ... / v9 (frozen) unchanged. Candidate BX (r14.1, one only) = B with the RF grid extended to
min_samples_leaf {1, 2, 5} x max_depth {8, 16}. Grid order (frozen best() breaks ties by grid position, so leaf 5 first):
  s0 leaf 5 / depth 8   = run4 B s0   (copied byte-for-byte, not refitted)
  s1 leaf 5 / depth 16  = run4 B s1   (copied byte-for-byte, not refitted)
  s2 leaf 1 / depth 8,  s3 leaf 1 / depth 16,  s4 leaf 2 / depth 8,  s5 leaf 2 / depth 16   (new: 4 x 12 inner = 48 units)
New units use train_r13.fit_algo(algo='RF') - the path r13's check proved reproduces run4 B - with only min_samples_leaf changed.
  python3 train_r14.py fit    [--budget 150] [--smoke]   units -> runs/pt/run10/BX__RF__<outer>__in<h>__s<si>.npz
  python3 train_r14.py check  [--smoke]                  r14.3
  python3 train_r14.py status [--smoke]"""
import os, sys, time, json, shutil, hashlib, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
a14 = argparse.ArgumentParser(); a14.add_argument('mode', choices=['fit', 'check', 'status']); a14.add_argument('--budget', type=float, default=150); a14.add_argument('--smoke', action='store_true')
R14 = globals().get('R14') or a14.parse_args()
R13 = argparse.Namespace(mode='status', budget=R14.budget, smoke=R14.smoke); R13_IMPORT = True
__file__ = os.path.join(HERE, 'train_r13.py'); exec(open(os.path.join(HERE, 'train_r13.py')).read())   # frozen chain; inner-only guard
BXGRID = [dict(min_samples_leaf=5, max_depth=8), dict(min_samples_leaf=5, max_depth=16), dict(min_samples_leaf=1, max_depth=8),
          dict(min_samples_leaf=1, max_depth=16), dict(min_samples_leaf=2, max_depth=8), dict(min_samples_leaf=2, max_depth=16)]
assert BXGRID[0] == GRID['RF'][0] and BXGRID[1] == GRID['RF'][1], 'leaf-5 settings must be B s0 / s1'
REUSE = {0: 0, 1: 1}                                                                 # BX setting -> run4 B setting
RUN10 = dict(RUN3, name='run10', fsets=['BX'], grid={'RF': BXGRID})
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def units14():
    for o in SPLITS['logo']:
        for h in inner_groups(RUN10, o):
            for si in range(len(BXGRID)): yield o, h, si
if globals().get('R14_IMPORT'): pass
elif R14.mode in ('fit', 'status'):
    n = dict(done=0, copied=0, fitted=0, todo=0)
    for o, h, si in units14():
        p = upath(RUN10, 'BX', 'RF', o, f'in{h}', si)
        if os.path.exists(p): n['done'] += 1; continue
        if R14.mode == 'status': n['todo'] += 1; continue
        if si in REUSE:                                                              # leaf 5: B's unit, byte-for-byte
            src = upath(RUN4, 'B', 'RF', o, f'in{h}', REUSE[si]); os.makedirs(os.path.dirname(p), exist_ok=True); shutil.copyfile(src, p)
            assert sha(src) == sha(p); n['done'] += 1; n['copied'] += 1; continue
        if left() <= 0: n['todo'] += 1; continue
        fg = [g for g in inner_groups(RUN10, o) if g != h]; assert o not in fg and h not in fg; t = time.time()
        r, sc = fit_algo(BXGRID[si], fg, [h], algo='RF')
        save(p, r, sc, cfg='run10', fset='BX', model='RF', outer=o, stage='inner', setting=BXGRID[si], fit=fg, pred=[h], estimator='RandomForestClassifier',
             cols=cols(RUN3, 'c1'), trees=NT, secs=round(time.time() - t, 1))
        n['done'] += 1; n['fitted'] += 1; log(f'run10 BX outer={o} in{h} s{si} {BXGRID[si]} ({time.time()-t:.0f}s)')
    log('RUN10', json.dumps(n), 'ALL INNER UNITS DONE' if n['todo'] == 0 else 'rerun to continue')
elif R14.mode == 'check':
    s = state(False); res = {}; same = fsame = True; nu = 0; uok = []
    Cc = cols(RUN3, 'c1'); Cb = json.loads(str(np.load(upath(RUN4, 'B', 'RF', 'A', 'inB', 0))['meta']))['cols']
    for o, h, si in units14():
        p = upath(RUN10, 'BX', 'RF', o, f'in{h}', si)
        if not os.path.exists(p): uok.append(False); continue
        if si in REUSE:                                                              # leaf-5 units byte-identical to run4 B
            src = upath(RUN4, 'B', 'RF', o, f'in{h}', REUSE[si]); fsame &= sha(src) == sha(p)
            r0, s0 = loadu(src); r1, s1 = loadu(p); same &= bool((r0 == r1).all() and np.array_equal(s0, s1))
        else:
            mt = json.loads(str(np.load(p)['meta'])); nu += 1
            uok.append(mt['cols'] == Cc and mt['setting'] == BXGRID[si] and o not in mt['fit'] and h not in mt['fit'] and mt['pred'] == [h])
    banned = [x for x in Cc if x in v9data.CORE_DROP['pt'] or any(k in x.lower() for k in ('_src', 'hour', 'host', 'time_of', 'weekday'))]
    res = dict(leaf5_units_byte_identical_to_run4_B=bool(fsame), leaf5_scores_identical=bool(same), new_units=nu, new_units_ok=f'{sum(uok)}/{len(uok)}',
               cols_equal_B=Cc == Cb, banned_or_source_host_time_cols=banned, grid=BXGRID, fit_rows_asserted_inside_fit_groups=True)
    for k_, v in res.items(): print(k_, ':', v)
    os.makedirs(os.path.join(RUN, 'run10'), exist_ok=True); json.dump(res, open(os.path.join(RUN, 'run10', 'run10_check.json'), 'w'), indent=1, default=str)
    assert fsame and same and nu == 48 and all(uok) and res['cols_equal_B'] and not banned, 'r14 check FAILED'
    log('RUN10 CHECK PASSED')
