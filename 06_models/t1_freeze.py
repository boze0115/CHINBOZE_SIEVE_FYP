"""P3 T1 phase 1 (T1.3) - freeze every outer-fold threshold and calibrator BEFORE any outer-group score exists.
Uses ONLY existing inner-fold outputs (run4 B at best() per outer, run11 M6RFD, run12 RAW). The frozen engine runs with
--stage inner semantics, so its own guard refuses to open any non-inner unit; every unit's meta is additionally asserted to
exclude the outer group from its fit and prediction groups. Nothing of an outer group is opened, fitted or scored.
Every file opened is logged to runs/pt/t1/files_opened_freeze.txt (no refit / test / report file allowed).
  python3 t1_freeze.py [--smoke]     -> runs/pt/t1/frozen_thresholds.json  (smoke: ~/v9_smoke/pt/t1/)
Per outer o and model: (a) rule-W 0.80 = max over o's 3 inner groups h of the lowest score with precision >= 0.80 on h's inner
OOF scores alone (alert = score > threshold); RAW view A uses RAW's event-level threshold (D/S vs B events); RAW view B and
M6-RF-default use session MAX scores (malicious vs benign sessions). (b) MAIN / STRICT with the frozen engine (thr, expo) on
pooled inner OOF. (c) calibrator (train_v9.calibrator: isotonic if >= 30 positives, else Platt) on pooled inner OOF, stored as
numbers. (d) precision-target thresholds 0.80, 0.85, 0.90, 0.925, 0.95 as (a)."""
import os, sys, builtins, json, hashlib, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
a = argparse.ArgumentParser(); a.add_argument('--smoke', action='store_true'); VX = a.parse_args()
R23 = argparse.Namespace(mode='status', budget=1, smoke=VX.smoke); R23_IMPORT = True                       # frozen chain (train_r23 -> train_r20c installs files-opened wrappers)
_argv = sys.argv; sys.argv = ['train_r23.py', 'status']; __file__ = os.path.join(HERE, 'train_r23.py'); exec(open(os.path.join(HERE, 'train_r23.py')).read()); sys.argv = _argv
assert A.stage == 'inner', 'engine must run with --stage inner semantics (guard against non-inner units)'
TARGETS = [0.80, 0.85, 0.90, 0.925, 0.95]; T1D = os.path.join(RUN, 't1'); os.makedirs(T1D, exist_ok=True)
s = state(False); L = s['label']; G = s['groups']['logo']; e = ev18(s); ES, EY = e['sess'], e['y']
def tfp(sc, y, P):
    o = np.argsort(-sc, kind='stable'); ys = y[o]; prec = np.cumsum(ys) / np.arange(1, len(ys) + 1); ok = np.where(prec >= P)[0]
    if not len(ok): return np.inf
    i = ok[-1]; return float(sc[o][i + 1]) if i + 1 < len(sc) else -np.inf
def labm(r): lb = L[r]; mk = (lb == 'malicious') | (lb == 'benign'); return mk, (lb[mk] == 'malicious').astype(int)
def meta_ok(p, o, h):
    mt = json.loads(str(np.load(p)['meta'])); fit = mt.get('fit', []); pred = mt.get('pred', [h])
    assert o not in fit and o not in pred and pred == [h] and h not in fit, f'unit {p} touches the outer group or its own validation group'
def cal_json(rows, sc):
    """train_v9.calibrator (isotonic >= 30 positives else Platt) on pooled inner OOF; stored as numbers."""
    k = np.isin(L[rows], ['malicious', 'benign']); x = sc[k]; y = (L[rows][k] == 'malicious').astype(int); kind, c = calibrator(dict(art=False, labels='evidence', lofo=None), rows, sc)
    if kind == 'isotonic':
        d = dict(kind='isotonic', X=c.X_thresholds_.tolist(), Y=c.y_thresholds_.tolist())
        assert np.allclose(np.interp(np.clip(x, d['X'][0], d['X'][-1]), d['X'], d['Y']), c.predict(x), atol=1e-12), 'isotonic as numbers must equal sklearn'
    else: d = dict(kind='platt', coef=float(c.coef_[0][0]), intercept=float(c.intercept_[0]))
    d.update(n_pos=int(y.sum()), n_neg=int(len(y) - y.sum())); return d
def session_block(P):
    """P: {h: (rows, scores)} inner OOF session scores of one outer fold."""
    W = {str(t): max(tfp(P[h][1][labm(P[h][0])[0]], labm(P[h][0])[1], t) for h in P) for t in TARGETS}
    rp = np.concatenate([P[h][0] for h in P]); sp = np.concatenate([P[h][1] for h in P]); bp = L[rp] == 'benign'; hd = expo(s, rp[bp])
    return dict(W080=W['0.8'], targets=W, MAIN=thr(sp[bp], hd, MAIN), STRICT=thr(sp[bp], hd, STRICT), benign_hd_inner=hd, calibrator=cal_json(rp, sp),
                per_inner_W080={h: tfp(P[h][1][labm(P[h][0])[0]], labm(P[h][0])[1], 0.80) for h in P})
OUT = {'plan': 'P3_PLAN.md Revision T1 (T1.3)', 'smoke': VX.smoke, 'targets': TARGETS, 'MAIN_budget': MAIN, 'STRICT_budget': STRICT, 'outer': {}}
for o in SPLITS['logo']:
    H_ = inner_groups(RUN4, o); sb = bset(o); blk = {'B_setting_index': sb, 'B_setting': GRID['RF'][sb], 'inner_groups': H_}
    PB, PM, PR = {}, {}, {}
    for h in H_:
        for cfg_, fs, si, D in ((RUN4, 'B', sb, PB), (RUN11D, 'M6RFD', 0, PM), (RUN12, 'RAW', 0, PR)):
            p = upath(cfg_, fs, 'RF', o, f'in{h}', si); meta_ok(p, o, h); D[h] = loadu(p)                     # engine guard: inner units only
        for d in (PM, PR): assert np.isin(G[ES[d[h][0]]] if d is PR else G[d[h][0]], [h]).all()
    b = best(RUN4, 'B', 'RF', o); blk['B'] = session_block(PB)
    assert np.isclose(blk['B']['MAIN'], b['thr_main']) and np.isclose(blk['B']['STRICT'], b['thr_strict']), 'MAIN / STRICT must equal the frozen best() values for B'
    blk['M6RFD_MAX'] = session_block(PM)
    PRV = {h: (PB[h][0], pd.Series(PR[h][1]).groupby(ES[PR[h][0]]).max().reindex(PB[h][0]).values) for h in H_}  # RAW view B: session MAX
    assert all(np.isfinite(v[1]).all() for v in PRV.values()), 'every inner validation session needs >= 1 scored event'
    blk['RAW_viewB_MAX'] = session_block(PRV)
    EV = {h: (PR[h][1][EY[PR[h][0]] >= 0], EY[PR[h][0]][EY[PR[h][0]] >= 0].astype(int)) for h in H_}            # RAW event level, D/S vs B
    blk['RAW_event'] = dict(W080=max(tfp(EV[h][0], EV[h][1], 0.80) for h in H_), targets={str(t): max(tfp(EV[h][0], EV[h][1], t) for h in H_) for t in TARGETS},
                            per_inner_W080={h: tfp(EV[h][0], EV[h][1], 0.80) for h in H_}, note='RAW view A = session alerted if >= 1 event > W080')
    OUT['outer'][o] = blk; log(f'freeze outer {o}: B W {blk["B"]["W080"]:.4f}, M6RFD W {blk["M6RFD_MAX"]["W080"]:.4f}, RAW view B W {blk["RAW_viewB_MAX"]["W080"]:.4f}, RAW event W {blk["RAW_event"]["W080"]:.4f}')
paths = sorted(set(OPENED)); _o(os.path.join(T1D, 'files_opened_freeze.txt'), 'w').write('\n'.join(paths) + '\n')
units_opened = [p for p in paths if p.endswith('.npz')]; bad = [p for p in paths if any(b_ in p.replace(HERE, '') for b_ in ('__refit__', os.sep + 'report' + os.sep, 'test'))] + [p for p in units_opened if '__in' not in os.path.basename(p)]
if bad: print('STOP: phase 1 opened a forbidden file:', bad); sys.exit(1)
OUT['units_opened'] = len(units_opened); fp = os.path.join(T1D, 'frozen_thresholds.json'); _o(fp, 'w').write(json.dumps(OUT, indent=1, default=float) + '\n')
print('frozen_thresholds.json SHA-256:', hashlib.sha256(_o(fp, 'rb').read()).hexdigest()); log(f'T1 PHASE 1 DONE -> {fp} ({len(units_opened)} inner units opened, all inner)')
