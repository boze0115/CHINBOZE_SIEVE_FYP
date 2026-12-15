"""P3 r23 information-matched fairness check - fits (config 'run18'; PT; INNER folds of outer A-D only; never refits or tests;
B (full) stays final). Reuses the frozen train_r20c.py (fit_b_cols = B's fit path, train_r13.fit_algo(algo='RF'), restricted to a
column subset; bset = B's frozen chosen setting per outer fold from run4 best(), not re-selected). Every file opened is logged
to runs/pt/run18/files_opened_<mode>.txt (no refit / test / report file allowed).
  python3 train_r23.py repro  [--smoke]                  all-columns refit (50) at B's frozen setting must reproduce run4 B (equal
                                                         rows, max |diff| <= 1e-12), 12 units, else STOP -> runs/pt/run18/repro_check.json
  python3 train_r23.py fit    [--budget 150] [--smoke]   needs a passed repro: BPC (37 columns) and BPCNN (34 columns), 12 units each
  python3 train_r23.py check / status [--smoke]
r23.1 B-PC = B's 50 columns minus the 13 F_act_* activity columns; B-PC-NN = B-PC minus F_rare_image_max, F_rare_template_max,
F_n_novel_templates. All training-benign rows (as B)."""
import os, sys, time, json, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
a = argparse.ArgumentParser(); a.add_argument('mode', choices=['repro', 'fit', 'check', 'status']); a.add_argument('--budget', type=float, default=150); a.add_argument('--smoke', action='store_true')
R23 = globals().get('R23') or a.parse_args()
R20C = argparse.Namespace(mode='status', budget=R23.budget, smoke=R23.smoke); R20C_IMPORT = True          # frozen train_r20c.py (installs the files-opened wrappers)
_argv = sys.argv; sys.argv = ['train_r20c.py', 'status']; __file__ = os.path.join(HERE, 'train_r20c.py'); exec(open(os.path.join(HERE, 'train_r20c.py')).read()); sys.argv = _argv
ACT13 = ['F_act_net', 'F_act_net_ext', 'F_act_dport', 'F_act_file', 'F_act_file_exe', 'F_act_file_temp', 'F_act_reg', 'F_act_reg_persist', 'F_act_dns', 'F_act_dns_distinct',
         'F_act_access_lsass', 'F_act_remthread', 'F_act_pipe']; NOV3 = ['F_rare_image_max', 'F_rare_template_max', 'F_n_novel_templates']          # r23.1 (fixed)
B50 = cols(RUN3, 'c1'); COLS23 = {'BPC': [c for c in B50 if c not in ACT13], 'BPCNN': [c for c in B50 if c not in ACT13 + NOV3]}
assert len(B50) == 50 and all(c in B50 for c in ACT13 + NOV3) and len(COLS23['BPC']) == 37 and len(COLS23['BPCNN']) == 34, 'r23.1 column lists'
assert not [c for c in COLS23['BPC'] if c.startswith('F_act_')] and not set(NOV3) & set(COLS23['BPCNN']), 'r23.1 dropped columns'
RUN18 = dict(RUN3, name='run18', fsets=list(COLS23), grid=None); R18D = os.path.join(RUN, 'run18'); os.makedirs(R18D, exist_ok=True)
def write_opened3(mode):
    paths = sorted(set(OPENED)); _o(os.path.join(R18D, f'files_opened_{mode}.txt'), 'w').write('\n'.join(paths) + '\n')
    bad = [p for p in paths if any(b in p.replace(HERE, '') for b in ('__refit__', os.sep + 'report' + os.sep, 'test'))]
    if bad: print('STOP: forbidden file opened:', bad); sys.exit(1)
if globals().get('R23_IMPORT'): pass
elif R23.mode == 'repro':
    res, ok, dmax = {}, True, 0.0
    for o, h in units18():
        fg = [g for g in inner_groups(RUN4, o) if g != h]; t = time.time(); r, sc = fit_b_cols(B50, GRID['RF'][bset(o)], fg, [h])
        r0, s0 = loadu(upath(RUN4, 'B', 'RF', o, f'in{h}', bset(o))); dd = float(np.abs(sc - s0).max()); e_ = bool((r == r0).all() and dd <= 1e-12); ok &= e_; dmax = max(dmax, dd)
        res[f'{o}_in{h}'] = dict(rows_equal=bool((r == r0).all()), max_abs_diff=dd); log(f'repro B (all 50 columns) {o} in{h}: max diff {dd:.2e} {"OK" if e_ else "DIFFERS"} ({time.time()-t:.0f}s)')
    json.dump(dict(reproduces_run4_B=ok, max_abs_diff=dmax, tolerance=1e-12, units=res), _o(os.path.join(R18D, 'repro_check.json'), 'w'), indent=1); write_opened3('repro')
    if not ok: print(f'STOP: all-columns refit does not reproduce run4 B (max |diff| {dmax:.2e} or rows differ)'); sys.exit(1)
    log('R23 REPRO PASSED')
elif R23.mode in ('fit', 'status'):
    rc = os.path.join(R18D, 'repro_check.json')
    if not (os.path.exists(rc) and json.load(_o(rc))['reproduces_run4_B']): print('STOP: run "repro" first; it must pass'); sys.exit(1)
    n = dict(done=0, fitted=0, todo=0)
    for fs, keep in COLS23.items():
        for o, h in units18():
            p = upath(RUN18, fs, 'RF', o, f'in{h}', bset(o))
            if os.path.exists(p): n['done'] += 1; continue
            if R23.mode == 'status' or left() <= 0: n['todo'] += 1; continue
            fg = [g for g in inner_groups(RUN4, o) if g != h]; t = time.time(); r, sc = fit_b_cols(keep, GRID['RF'][bset(o)], fg, [h])
            save(p, r, sc, cfg='run18', fset=fs, model='RF', outer=o, stage='inner', cols=keep, dropped=sorted(set(B50) - set(keep)), setting=GRID['RF'][bset(o)],
                 setting_source='run4 best() (frozen, not re-selected)', fit=fg, pred=[h], secs=round(time.time() - t, 1))
            n['done'] += 1; n['fitted'] += 1; log(f'run18 {fs} {o} in{h} ({time.time()-t:.0f}s)')
    write_opened3(R23.mode); log('RUN18', json.dumps(n), 'ALL INNER UNITS DONE' if n['todo'] == 0 else 'rerun to continue')
elif R23.mode == 'check':
    res = {}
    for fs, keep in COLS23.items():
        uok = []
        for o, h in units18():
            u = upath(RUN18, fs, 'RF', o, f'in{h}', bset(o))
            if os.path.exists(u): mt = json.loads(str(np.load(u)['meta'])); uok.append(mt['cols'] == keep and mt['setting'] == GRID['RF'][bset(o)] and o not in mt['fit'] and h not in mt['fit'] and mt['pred'] == [h])
        res[fs] = dict(n_cols=len(keep), stored_units_ok=f'{sum(uok)}/{len(uok)}'); assert all(uok) and len(uok) == 12, f'r23 check FAILED for {fs}'
    res['fit_rows_asserted_inside_fit_groups'] = True
    json.dump(res, _o(os.path.join(R18D, 'run18_check.json'), 'w'), indent=1); write_opened3('check'); print(json.dumps(res)); log('RUN18 CHECK PASSED')
