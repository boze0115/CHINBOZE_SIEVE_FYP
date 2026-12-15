"""P3 T1 phase 2 (T1.2, T1.4-T1.6) - the single outer-fold evaluation of the PT models. Run ONCE, only after phase 1's
frozen_thresholds.json has been hashed into P3_SHA256.txt. Nothing is re-selected; results are reported as they are.
  python3 t1_test.py            real: refit B, RAW, M6-RF-default per outer group o on the other 3 groups (frozen fit paths)
                                and score group o once; frozen thresholds / calibrators applied unchanged
  python3 t1_test.py --smoke    CODE TEST ONLY: smoke-sized models; the "held-out group" is an INNER group h0 of each outer o and
                                the fits use the other two inner groups of o, so no real outer group is ever opened, fitted or scored
Outputs: runs/pt/t1/ (outer scores, gates) and review/t1/ (t1_outer.md + CSVs); every file opened -> runs/pt/t1/files_opened_test.txt.
Gates (T1.6), all BEFORE any outer score is computed, each STOPs on failure: (1) frozen_thresholds.json SHA-256 equals its
P3_SHA256.txt entry; (2) sanity refits of one inner unit per model with the frozen fit paths reproduce the stored unit (B <= 1e-12;
RAW and M6-RF-default <= 1e-12, rows equal); (3) the U-session column builder reproduces the engine's columns and rarity on
ordinary rows exactly. During refits every fit row is asserted to lie in the training groups (frozen fit paths assert it too).
T1.5a (amendment; frozen reference review/t1_test_FROZEN_eab92215.py): two SECONDARY alert rows, no new model / fit / threshold -
AND-M6 = B AND M6-RF-default MAX, AND-RAW (reported only) = B AND RAW view A, each partner at its own frozen value."""
import os, sys, builtins, glob, json, hashlib, time, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
a = argparse.ArgumentParser(); a.add_argument('--smoke', action='store_true'); VX = a.parse_args()
R23 = argparse.Namespace(mode='status', budget=1, smoke=VX.smoke); R23_IMPORT = True                       # frozen chain (train_r23 -> r20c -> r18d -> r18 -> r15 -> ... -> v9)
_argv = sys.argv; sys.argv = ['train_r23.py', 'status']; __file__ = os.path.join(HERE, 'train_r23.py'); exec(open(os.path.join(HERE, 'train_r23.py')).read()); sys.argv = _argv
T1D = os.path.join(RUN, 't1'); os.makedirs(T1D, exist_ok=True)
ROUT = os.path.join(os.path.expanduser('~'), 'v9_smoke', 'review_t1') if VX.smoke else os.path.join(HERE, 'review', 't1'); os.makedirs(ROUT, exist_ok=True)
GATE = {}
def stop(msg): GATE['STOP'] = msg; _o(os.path.join(T1D, 'gates.json'), 'w').write(json.dumps(GATE, indent=1, default=str)); print('STOP:', msg); sys.exit(1)
# ---- gate 1: frozen thresholds hash
FJ = os.path.join(T1D, 'frozen_thresholds.json')
if not os.path.exists(FJ): stop('frozen_thresholds.json missing - run t1_freeze.py (phase 1) first')
h_now = hashlib.sha256(_o(FJ, 'rb').read()).hexdigest()
if VX.smoke: reg = [l.split()[0] for l in _o(os.path.join(T1D, 'smoke_registered.sha256'))] if os.path.exists(os.path.join(T1D, 'smoke_registered.sha256')) else []   # smoke stand-in for the P3_SHA256 entry
else: reg = [l.split()[0] for l in _o(os.path.join(HERE, 'P3_SHA256.txt')) if l.strip().endswith('runs/pt/t1/frozen_thresholds.json')]
if not reg or reg[-1] != h_now: stop(f'frozen_thresholds.json SHA-256 {h_now} does not match its registered entry {reg[-1] if reg else "(none)"}')
FZ = json.load(_o(FJ)); assert FZ['smoke'] == VX.smoke, 'frozen file must come from the same mode'; GATE['frozen_thresholds_sha256'] = h_now
s = state(False); L = s['label']; G = s['groups']['logo']; e = ev18(s); ES, EY = e['sess'], e['y']; FAMV, VAR, HOST, ST0 = s['fam'], s['variant'], s['host'], s['t0']
B50 = cols(RUN3, 'c1')
# ---- gate 2: sanity refits (outer A, inner unit inB) with the frozen fit paths
o0, h0 = 'A', 'B'; fg0 = [g for g in inner_groups(RUN4, o0) if g != h0]
r, sc = fit_algo(GRID['RF'][bset(o0)], fg0, [h0], algo='RF'); r_, s_ = loadu(upath(RUN4, 'B', 'RF', o0, f'in{h0}', bset(o0))); d1 = float(np.abs(sc - s_).max())
r2, sc2 = fit_raw(fg0, [h0]); r2_, s2_ = loadu(upath(RUN12, 'RAW', 'RF', o0, f'in{h0}', 0)); d2 = float(np.abs(sc2 - s2_).max())
r3, sc3 = fit_events({}, fg0, [h0], default=True); r3_, s3_ = loadu(upath(RUN11D, 'M6RFD', 'RF', o0, f'in{h0}', 0)); d3 = float(np.abs(sc3 - s3_).max())
GATE['sanity_refit'] = dict(B=dict(rows_equal=bool((r == r_).all()), max_abs_diff=d1), RAW=dict(rows_equal=bool((r2 == r2_).all()), max_abs_diff=d2), M6RFD=dict(rows_equal=bool((r3 == r3_).all()), max_abs_diff=d3))
if not all(v['rows_equal'] and v['max_abs_diff'] <= 1e-12 for v in GATE['sanity_refit'].values()): stop(f'sanity refit failed: {GATE["sanity_refit"]}')
log(f'gate 2 passed: sanity refits B {d1:.1e}, RAW {d2:.1e}, M6RFD {d3:.1e}')
# ---- gate 3: U-session builder (v9data._read without the label filter) proven on ordinary rows
def read_pt(labels):
    fs = sorted(glob.glob(os.path.join(v9data.FEAT, 'v*', 'pt.csv.gz'))); D = []
    for f in fs:
        d = pd.read_csv(f, low_memory=False).drop(columns=['TOK_cmd_concat'], errors='ignore'); d['_v'] = int(os.path.basename(os.path.dirname(f))[1:])
        if 'variant' not in d: d['variant'] = d._v
        D.append(d.drop(columns=['_v']))
    D = pd.concat(D, ignore_index=True)
    if 'is_artefact' in D: D = D[D.is_artefact != 1]
    return D[D.label.isin(labels)].sort_values(['variant', 'part', 'host', 'start']).reset_index(drop=True)
def rarity_strings(Dx, counts):
    """v9data._lso_max for rows outside the training-benign set (leave-self-out has no effect there): tokens as in _write_tokens."""
    out = {}
    for col, sep, cnm, nnm in (('TOK_images', ' ', 'F_rare_image_max', None), ('TOK_templates', '\t', 'F_rare_template_max', 'F_n_novel_templates')):
        cd = counts[col]; rr, nn = [], []
        for t in Dx[col].fillna('').astype(str):
            toks = set(t.split(sep)); c = np.array([cd.get(x, 0) for x in toks]); rr.append(float((-np.log1p(c)).max())); nn.append(float((c == 0).sum()))
        out[cnm] = np.array(rr)
        if nnm: out[nnm] = np.array(nn)
    return pd.DataFrame(out)
C47 = [c for c in B50 if c in s['X'].columns]; RAR3 = [c for c in B50 if c not in s['X'].columns]
DK = read_pt(['malicious', 'benign', 'BL']); assert len(DK) == s['n'] and (DK.variant.values == VAR).all() and (DK.host.values == HOST).all(), 'builder row order must equal the engine state'
DT = {c: s['X'][c].dtype for c in C47}                                                                      # engine dtypes (float32 for numeric features)
GATE['U_builder_columns_equal_engine'] = bool(all(np.array_equal(DK[c].astype(DT[c]).values, s['X'][c].values, equal_nan=True) for c in C47 if DT[c] != object)
                                             and all((DK[c].astype(str).values == s['X'][c].astype(str).values).all() for c in C47 if DT[c] == object))
tbm = np.isin(G, fg0) & (L == 'benign'); Rg = rarity(s, 'logo', fg0, 'c1', 'main'); cnt0 = v9data.benign_counts('pt', tbm)
chk_rows = np.where(np.isin(G, [h0]))[0][:3000]; Rx = rarity_strings(DK.iloc[chk_rows], cnt0)
GATE['U_builder_rarity_equal_engine'] = bool(all(np.array_equal(Rx[c].values.astype(Rg[c].dtype), Rg[c].values[chk_rows]) for c in RAR3))   # engine rarity is float32
if not (GATE['U_builder_columns_equal_engine'] and GATE['U_builder_rarity_equal_engine']): stop(f'U-session builder does not reproduce the engine: {GATE}')
DU = read_pt(['U']); GU = DU.variant.map(v9data.G).values; GATE['U_sessions'] = int(len(DU)); log(f'gate 3 passed: U builder reproduces engine columns and rarity; {len(DU)} U sessions')
# ---- T1.4 refit and score each outer group once (smoke: an inner stand-in group)
SC = {}; tag = 'standin' if VX.smoke else 'outer'
for o in SPLITS['logo']:
    if VX.smoke: hold = inner_groups(RUN4, o)[0]; fg = [g for g in inner_groups(RUN4, o) if g != hold]; assert o not in fg and hold != o, 'smoke must never touch the real outer group'
    else: hold = o; fg = [g for g in SPLITS['logo'] if g != o]
    assert hold not in fg and len(set(fg)) == len(fg); t = time.time(); fz = FZ['outer'][o]
    rB, sB, (MB, encB, CB, RB) = fit_algo(GRID['RF'][bset(o)], fg, [hold], algo='RF', keep=True)          # B: frozen path, B's frozen setting
    assert list(CB) == B50 and bset(o) == fz['B_setting_index']
    mal = rB[L[rB] == 'malicious']; tb = np.isin(G, fg) & (L == 'benign')
    R1 = RB.copy(); R1.loc[mal, 'F_rare_image_max'] = RB.loc[tb, 'F_rare_image_max'].median(); RM = _rarity(s, 'logo', fg, 'core', 'masked')
    for c in ('F_rare_template_max', 'F_n_novel_templates'): R1.loc[mal, c] = RM.loc[mal, c].values                                        # M1b (r8)
    R2 = RB.copy()
    for c in NOV: R2.loc[mal, c] = RB.loc[tb, c].median()                                                                                 # M2 (masquerade_test)
    sM1b = score(MB, 'RF', encB.tf(frame(s, CB, mal, R1))); sM2 = score(MB, 'RF', encB.tf(frame(s, CB, mal, R2)))
    ku = GU == hold; XU = DU.loc[ku, C47].reset_index(drop=True).astype({c: DT[c] for c in C47 if DT[c] != object}); RU = rarity_strings(DU.loc[ku].reset_index(drop=True), v9data.benign_counts('pt', tb))
    for c in RAR3: XU[c] = RU[c].values.astype(RB[c].dtype)                                               # same dtypes as the engine's own rows
    sU = score(MB, 'RF', encB.tf(XU[CB])) if ku.any() else np.zeros(0)
    rR, sR = fit_raw(fg, [hold]); rM, sM = fit_events({}, fg, [hold], default=True)                       # RAW (events), M6-RF-default (session MAX)
    for rr_ in (rB, rM): assert np.isin(G[rr_], [hold]).all()
    assert np.isin(G[ES[rR]], [hold]).all() and (rM == rB).all()
    SC[o] = dict(hold=hold, fit=fg, rB=rB, sB=sB, mal=mal, sM1b=sM1b, sM2=sM2, sU=sU, U_rows=np.where(ku)[0], rR=rR, sR=sR, rM=rM, sM=sM)
    np.savez_compressed(os.path.join(T1D, f'{tag}_scores_{o}.npz'), **{k: v for k, v in SC[o].items() if isinstance(v, np.ndarray)}, meta=json.dumps(dict(outer=o, held_out=hold, fit_groups=fg, smoke=VX.smoke)))
    log(f'{tag} {o}: held-out {hold}, fit {fg} -> B {len(rB)} sessions, RAW {len(rR)} events, M6RFD {len(rM)} sessions, U {int(ku.sum())} ({time.time()-t:.0f}s)')
GATE['scored'] = {o: dict(held_out=v['hold'], fit_groups=v['fit']) for o, v in SC.items()}
# ---- T1.5 metrics (frozen thresholds and calibrators applied unchanged)
ATTACK = {'initial_access': 'TA0001', 'shell_other': 'TA0002', 'defense_evasion': 'TA0005', 'credential_access': 'TA0006', 'responder': 'TA0006', 'discovery': 'TA0007',
          'ad_discovery': 'TA0007', 'ping_sweep': 'TA0007', 'collection': 'TA0009', 'tool_staging_scan': 'TA0011 (ingress tool transfer) + TA0007 (scanning)', 'impact': 'TA0040', 'other': 'unmapped'}
def calp(cal, x):
    if cal['kind'] == 'isotonic': return np.interp(np.clip(x, cal['X'][0], cal['X'][-1]), cal['X'], cal['Y'])
    return 1.0 / (1.0 + np.exp(-(cal['coef'] * x + cal['intercept'])))
SCORE_MODELS = {'B': 'B', 'M6-RF-default MAX': 'M6RFD_MAX', 'RAW view B': 'RAW_viewB_MAX'}; ALLM = ['B', 'RAW view A', 'RAW view B', 'M6-RF-default MAX']
rows = []
for o, d in SC.items():
    rB = d['rB']; fz = FZ['outer'][o]; smax = pd.Series(d['sR']).groupby(ES[d['rR']]).max().reindex(rB)
    if smax.isna().any(): stop(f'held-out session without a scored event ({o})')
    anyA = pd.Series(d['sR'] > fz['RAW_event']['W080']).groupby(ES[d['rR']]).any().reindex(rB).values.astype(bool)
    D = pd.DataFrame(dict(outer=o, held_out=d['hold'], row=rB, label=L[rB], variant=VAR[rB], fam=FAMV[rB], host=HOST[rB], t0=ST0[rB]))
    for m, key in SCORE_MODELS.items():
        sc_ = {'B': d['sB'], 'M6-RF-default MAX': d['sM'], 'RAW view B': smax.values}[m]; D[f'{m}|score'] = sc_; D[f'{m}|prob'] = calp(fz[key]['calibrator'], sc_)
        D[f'{m}|W'] = sc_ > fz[key]['W080']; D[f'{m}|MAIN'] = sc_ > fz[key]['MAIN']; D[f'{m}|STRICT'] = sc_ > fz[key]['STRICT']
        for t in FZ['targets']: D[f'{m}|T{t}'] = sc_ > fz[key]['targets'][str(t)]
    D['RAW view A|W'] = anyA
    for t in FZ['targets']: D[f'RAW view A|T{t}'] = pd.Series(d['sR'] > fz['RAW_event']['targets'][str(t)]).groupby(ES[d['rR']]).any().reindex(rB).values.astype(bool)
    rows.append(D)
S_ = pd.concat(rows, ignore_index=True)
if VX.smoke: assert all(x.row.is_unique for _, x in S_.groupby('outer')), 'every session once per stand-in'   # smoke stand-ins overlap by construction
else: assert S_.row.is_unique and len(S_) == s['n'], 'T1.5: every session counted once (outer groups partition the sessions)'
# T1.5a.1: AND rows (decision level; each partner at its own frozen threshold; RAW view A has no MAIN / STRICT -> targets only)
AND_M6, AND_RAW = 'AND-M6', 'AND-RAW (reported only)'
S_[f'{AND_M6}|W'] = S_['B|W'] & S_['M6-RF-default MAX|W']; S_[f'{AND_RAW}|W'] = S_['B|W'] & S_['RAW view A|W']
for lv in ('MAIN', 'STRICT'): S_[f'{AND_M6}|{lv}'] = S_[f'B|{lv}'] & S_[f'M6-RF-default MAX|{lv}']
for t in FZ['targets']: S_[f'{AND_M6}|T{t}'] = S_[f'B|T{t}'] & S_[f'M6-RF-default MAX|T{t}']; S_[f'{AND_RAW}|T{t}'] = S_[f'B|T{t}'] & S_[f'RAW view A|T{t}']
ALLM = ALLM + [AND_M6, AND_RAW]
def met(D, col):
    al = D[col].values; lb = D.label.values; mal, ben, bl = lb == 'malicious', lb == 'benign', lb == 'BL'; tp, fn, fp, fpl = int((al & mal).sum()), int((~al & mal).sum()), int((al & ben).sum()), int((al & bl).sum())
    hb, hbl = expo(s, D.row.values[ben]), expo(s, D.row.values[bl]); pr = tp / (tp + fp) if tp + fp else np.nan; prb = tp / (tp + fp + fpl) if tp + fp + fpl else np.nan; rc = tp / (tp + fn) if tp + fn else np.nan
    ia = mal & (D.fam.values == 'initial_access')
    return dict(TP=tp, FN=fn, benign_FP=fp, BL_FP=fpl, precision=pr, precision_BL_as_FP=prb, recall=rc, F1=2 * pr * rc / (pr + rc) if pr and rc and pr + rc else np.nan,
                benign_fa_per_hd=fp / hb if hb else np.nan, bl_fa_per_hd=fpl / hbl if hbl else np.nan, initial_access=f'{int((al & ia).sum())}/{int(ia.sum())}')
def aucs(D, m):
    k = D.label.isin(['malicious', 'benign']).values; y = (D.label.values[k] == 'malicious'); sc_ = D[f'{m}|score'].values[k]; p = D[f'{m}|prob'].values[k]
    edges = np.linspace(0, 1, 11); b = np.clip(np.digitize(p, edges) - 1, 0, 9)
    curve = [dict(bin=f'{edges[i]:.1f}-{edges[i+1]:.1f}', n=int((b == i).sum()), mean_prob=float(p[b == i].mean()) if (b == i).any() else np.nan, observed=float(y[b == i].mean()) if (b == i).any() else np.nan) for i in range(10)]
    return dict(pr_auc=ap_(y, sc_) if y.any() and (~y).any() else np.nan, roc_auc=auc_(y, sc_) if y.any() and (~y).any() else np.nan, brier=float(np.mean((p - y) ** 2))), curve
MAINT, CURVES, LEVELS = [], {}, []
for m in ALLM:
    for scope, D in [('pooled', S_)] + [(f'outer {o}', x) for o, x in S_.groupby('outer')]:
        row = dict(model=m, scope=scope, **met(D, f'{m}|W'))
        if m in SCORE_MODELS: au, cv = aucs(D, m); row.update(au); CURVES[(m, scope)] = cv
        MAINT.append(row)
    if m in SCORE_MODELS or m == AND_M6:
        for lv in ('MAIN', 'STRICT'): LEVELS.append(dict(model=m, level=lv, **met(S_, f'{m}|{lv}')))
    for t in FZ['targets']: LEVELS.append(dict(model=m, level=f'target {t}', **met(S_, f'{m}|T{t}')))
MT = pd.DataFrame(MAINT); LV = pd.DataFrame(LEVELS)
WORST = MT[MT.scope != 'pooled'].groupby('model').agg(worst_fold_precision=('precision', 'min'), worst_fold_precision_BL=('precision_BL_as_FP', 'min'), worst_fold_recall=('recall', 'min'), worst_fold_F1=('F1', 'min')).reset_index()
TT = pd.read_pickle(os.path.join(v9data.CACHE, 'pt_TOK_templates.pkl')); TSET = TT.groupby('row').tid.apply(frozenset)
TI = pd.read_pickle(os.path.join(v9data.CACHE, 'pt_TOK_images.pkl')); VI = pd.read_pickle(os.path.join(v9data.CACHE, 'pt_TOK_images_vocab.pkl')).values
ISET = TI.groupby('row').tid.apply(lambda x: ' '.join(sorted(str(VI[i]) for i in set(x))))
camp, rep, famr = [], [], []
for o, d in SC.items():
    Dm = S_[(S_.outer == o) & (S_.label == 'malicious')]; trm = set(TSET.reindex(np.where(np.isin(G, d['fit']) & (L == 'malicious'))[0]).dropna().values)
    replayed = np.array([TSET.get(x, frozenset()) in trm for x in Dm.row.values])
    for m in ALLM:
        al = Dm[f'{m}|W'].values
        for v in np.unique(Dm.variant):
            k = Dm.variant.values == v; tt = Dm.t0.values[k]; det = al[k]
            camp.append(dict(model=m, outer=o, variant=int(v), n_mal=int(k.sum()), detected=int(det.sum()), campaign_detected=bool(det.any()), first_detection_delay_min=float((tt[det].min() - tt.min()) / np.timedelta64(1, 'm')) if det.any() else np.nan))
        for nm, k in (('replayed', replayed), ('non-replayed', ~replayed)): rep.append(dict(model=m, outer=o, subset=nm, n=int(k.sum()), TP=int(al[k].sum())))
        for f in np.unique(Dm.fam): k = Dm.fam.values == f; famr.append(dict(model=m, outer=o, family=f, attack_tactic=ATTACK.get(f, 'unmapped'), n=int(k.sum()), TP=int(al[k].sum())))
CA = pd.DataFrame(camp); REP = pd.DataFrame(rep).groupby(['model', 'subset'])[['n', 'TP']].sum().reset_index(); REP['recall'] = REP.TP / REP.n
FAM = pd.DataFrame(famr).groupby(['model', 'family', 'attack_tactic'])[['n', 'TP']].sum().reset_index(); FAM['recall'] = FAM.TP / FAM.n
CAS = CA.groupby('model').agg(campaigns=('variant', 'size'), detected=('campaign_detected', 'sum'), mean_delay_min=('first_detection_delay_min', 'mean'), max_delay_min=('first_detection_delay_min', 'max')).reset_index()
UT = []
for o, d in SC.items():
    fz = FZ['outer'][o]['B']; u = d['sU']; hu = DU.host.values[d['U_rows']] if len(d['U_rows']) else np.array([])
    UT.append(dict(outer=o, U_sessions=int(len(u)), alerted_W=int((u > fz['W080']).sum()), alerted_MAIN=int((u > fz['MAIN']).sum()), alerted_STRICT=int((u > fz['STRICT']).sum()),
                   alerted_W_by_host=json.dumps(pd.Series(hu[u > fz['W080']]).value_counts().to_dict()) if len(u) else '{}',
                   AND_M6_alerted_W='not computed: the frozen M6-RF-default path (train_r15.fit_events via train_v9.events) scores only sessions in the engine state; U sessions are not in it'))
UT = pd.DataFrame(UT)
BLA = S_[S_.label == 'BL'].assign(image_set=lambda x: ISET.reindex(x.row.values).fillna('').values)
BLT = pd.concat([BLA[BLA[f'{m}|W']].groupby(['host', 'image_set']).size().rename('alerts').reset_index().assign(model=m) for m in ALLM], ignore_index=True).sort_values(['model', 'alerts'], ascending=[True, False])
EVT = []
for scope, ks in [('pooled', list(SC))] + [(f'outer {o}', [o]) for o in SC]:
    y = np.concatenate([EY[SC[o]['rR']][EY[SC[o]['rR']] >= 0] == 1 for o in ks]); sc_ = np.concatenate([SC[o]['sR'][EY[SC[o]['rR']] >= 0] for o in ks])
    al = np.concatenate([SC[o]['sR'][EY[SC[o]['rR']] >= 0] > FZ['outer'][o]['RAW_event']['W080'] for o in ks]); rr_ = np.concatenate([SC[o]['rR'][EY[SC[o]['rR']] >= 0] for o in ks])
    tp, fn, fp = int((al & y).sum()), int((~al & y).sum()), int((al & ~y).sum()); pr = tp / (tp + fp) if tp + fp else np.nan; rc = tp / (tp + fn) if tp + fn else np.nan; hb = expo(s, np.unique(ES[rr_][~y]))
    EVT.append(dict(scope=scope, attack_events=int(y.sum()), benign_events=int((~y).sum()), TP=tp, FN=fn, FP=fp, precision=pr, recall=rc, F1=2 * pr * rc / (pr + rc) if pr and rc and pr + rc else np.nan,
                    pr_auc=ap_(y, sc_), roc_auc=auc_(y, sc_), fa_events_per_benign_hd=fp / hb if hb else np.nan))
EVT = pd.DataFrame(EVT)
STR = pd.DataFrame([dict(condition=c, n=sum(len(d['mal']) for d in SC.values()), TP=int(sum(((d[k] if k != 'orig' else d['sB'][np.isin(d['rB'], d['mal'])]) > FZ['outer'][o]['B']['W080']).sum() for o, d in SC.items())))
                    for c, k in (('original', 'orig'), ('M1b renamed tools', 'sM1b'), ('M2 novelty masked', 'sM2'))]); STR['recall'] = STR.TP / STR.n
STR.insert(0, 'model', 'B'); _st = []                                                                       # T1.5a.2: AND-M6 = B's stressed alert AND M6's normal alert
for c, k in (('original', 'orig'), ('M1b renamed tools', 'sM1b'), ('M2 novelty masked', 'sM2')):
    tp = n = 0
    for o, d in SC.items():
        mm = S_[(S_.outer == o) & (S_.label == 'malicious')]; assert (mm.row.values == d['mal']).all()
        bal = (d['sB'][np.isin(d['rB'], d['mal'])] if k == 'orig' else d[k]) > FZ['outer'][o]['B']['W080']; tp += int((bal & mm['M6-RF-default MAX|W'].values).sum()); n += len(d['mal'])
    _st.append(dict(model=AND_M6, condition=c, n=n, TP=tp, recall=tp / n if n else np.nan))
STR = pd.concat([STR, pd.DataFrame(_st)], ignore_index=True)
# ---- cluster bootstrap (1,000, seed 7): positives (variant, family), negatives (variant, host); paired B - RAW view A
def boot(D, models, nb=1000, seed=7):
    pos = D[D.label == 'malicious']; neg = D[D.label.isin(['benign', 'BL'])]
    pk = pd.factorize(list(zip(pos.variant, pos.fam)))[0]; nk = pd.factorize(list(zip(neg.variant, neg.host)))[0]; npk, nnk = pk.max() + 1, nk.max() + 1
    nben = np.bincount(nk, weights=(neg.label == 'benign').values, minlength=nnk); hd = np.array([expo(s, neg.row.values[(nk == i) & (neg.label.values == 'benign')]) for i in range(nnk)])
    TP = {m: np.bincount(pk, weights=pos[f'{m}|W'].values, minlength=npk) for m in models}; NP = np.bincount(pk, minlength=npk)
    FB = {m: np.bincount(nk, weights=(neg[f'{m}|W'].values & (neg.label.values == 'benign')), minlength=nnk) for m in models}
    FL = {m: np.bincount(nk, weights=(neg[f'{m}|W'].values & (neg.label.values == 'BL')), minlength=nnk) for m in models}
    rng = np.random.default_rng(seed); out = {m: [] for m in models}
    for _ in range(nb):
        wp = np.bincount(rng.integers(0, npk, npk), minlength=npk); wn = np.bincount(rng.integers(0, nnk, nnk), minlength=nnk)
        for m in models:
            tp, n, fb, fl, h = (TP[m] * wp).sum(), (NP * wp).sum(), (FB[m] * wn).sum(), (FL[m] * wn).sum(), (hd * wn).sum()
            pr = tp / (tp + fb) if tp + fb else np.nan; prb = tp / (tp + fb + fl) if tp + fb + fl else np.nan; rc = tp / n if n else np.nan
            out[m].append(dict(precision=pr, precision_BL_as_FP=prb, recall=rc, F1=2 * pr * rc / (pr + rc) if pr and rc and pr + rc else np.nan, benign_fa_per_hd=fb / h if h else np.nan))
    return {m: pd.DataFrame(v) for m, v in out.items()}
def ci(x): x = np.asarray(x, float); x = x[np.isfinite(x)]; return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (np.nan, np.nan)
BS = boot(S_, ALLM); CI = []
for m in ALLM:
    for k in ('precision', 'precision_BL_as_FP', 'recall', 'F1', 'benign_fa_per_hd'): lo, hi = ci(BS[m][k]); CI.append(dict(model=m, metric=k, point=float(MT[(MT.model == m) & (MT.scope == 'pooled')][k].iloc[0]), ci_low=lo, ci_high=hi))
CI = pd.DataFrame(CI); PAIR = []
for nm, D in (('all held-out groups', S_), ('without held-out group A', S_[S_.held_out != 'A'])):
    bs = BS if nm.startswith('all') else boot(D, ['B', 'RAW view A', AND_M6])
    for k in ('F1', 'precision', 'precision_BL_as_FP'):
        diff = bs['B'][k].values - bs['RAW view A'][k].values; pt = met(D, 'B|W')[k] - met(D, 'RAW view A|W')[k]; lo, hi = ci(diff)
        PAIR.append(dict(comparison='B - RAW view A', scope=nm, metric=k, point=pt, ci_low=lo, ci_high=hi, ci_excludes_0=bool(lo > 0 or hi < 0)))
    for k in ('precision', 'precision_BL_as_FP', 'recall', 'F1'):                                           # T1.5a.2: paired AND-M6 - B
        diff = bs[AND_M6][k].values - bs['B'][k].values; pt = met(D, f'{AND_M6}|W')[k] - met(D, 'B|W')[k]; lo, hi = ci(diff)
        PAIR.append(dict(comparison='AND-M6 - B', scope=nm, metric=k, point=pt, ci_low=lo, ci_high=hi, ci_excludes_0=bool(lo > 0 or hi < 0)))
PAIR = pd.DataFrame(PAIR)
# ---- outputs
paths = sorted(set(OPENED)); bad = [p for p in paths if any(b_ in p.replace(HERE, '') for b_ in ('__refit__', os.sep + 'report' + os.sep, 'test.npz'))]
GATE['files_opened'] = len(paths); GATE['forbidden'] = bad; _o(os.path.join(T1D, 'files_opened_test.txt'), 'w').write('\n'.join(paths) + '\n')
if bad: stop(f'forbidden file opened: {bad}')
CV = pd.DataFrame([dict(model=m, scope=sc_, **r) for (m, sc_), cv in CURVES.items() for r in cv])
for nm, d_ in (('t1_metrics_W080.csv', MT), ('t1_worst_fold.csv', WORST), ('t1_main_strict_targets.csv', LV), ('t1_bootstrap_ci.csv', CI), ('t1_paired_B_minus_RAW.csv', PAIR),
               ('t1_calibration_curves.csv', CV), ('t1_campaigns.csv', CA), ('t1_campaigns_summary.csv', CAS), ('t1_replayed_vs_nonreplayed.csv', REP), ('t1_family_attack.csv', FAM),
               ('t1_U_sessions_B.csv', UT), ('t1_BL_alerts_image_set_host.csv', BLT), ('t1_RAW_event_level.csv', EVT), ('t1_B_stress_M1b_M2.csv', STR), ('t1_sessions.csv', S_.drop(columns=['t0']))):
    d_.to_csv(os.path.join(ROUT, nm), index=False)
_o(os.path.join(T1D, 'gates.json'), 'w').write(json.dumps(GATE, indent=1, default=str))
show = ['model', 'scope', 'precision', 'precision_BL_as_FP', 'recall', 'F1', 'benign_FP', 'BL_FP', 'benign_fa_per_hd', 'bl_fa_per_hd', 'initial_access', 'pr_auc', 'roc_auc', 'brier']
md = ['# T1 outer-fold evaluation of the PT models (' + ('SMOKE CODE TEST: inner stand-in groups, smoke-sized models - NOT a result' if VX.smoke else 'run once') + ')', '',
      'Status (T1.0): reported as the "outer-fold evaluation", never as an untouched or fully independent test. Model and threshold choices were refined iteratively on validation data, and in nested',
      'leave-one-group-out every user group also served as inner validation, so outer-fold results may be optimistic. The VM attack-log test is the independent check (separate protocol).', '',
      f'Gates (T1.6): frozen_thresholds.json SHA-256 {GATE["frozen_thresholds_sha256"]} matches its registered entry; sanity refits {json.dumps(GATE["sanity_refit"])}; U builder reproduces the engine '
      f'(columns {GATE["U_builder_columns_equal_engine"]}, rarity {GATE["U_builder_rarity_equal_engine"]}); held-out vs fit groups {json.dumps(GATE["scored"])}; files opened {len(paths)}, forbidden {bad}.', '',
      '## PRIMARY: rule W 0.80 (frozen thresholds), session level; RAW view A = MAIN COMPARISON with B (Reporting decision 2)', MT[show].round(4).to_markdown(index=False), '', WORST.round(4).to_markdown(index=False), '',
      '## 95% cluster-bootstrap CIs (1,000 resamples, seed 7; positives clustered by (variant, family), negatives by (variant, host))', CI.round(4).to_markdown(index=False), '',
      '## Paired differences: B - RAW view A (main comparison) and AND-M6 - B (T1.5a; no ranking on differences inside the CI)', PAIR.round(4).to_markdown(index=False), '',
      'T1.5a: AND-M6 (B AND M6-RF-default MAX) and AND-RAW (B AND RAW view A, reported only) are SECONDARY rows - a post-hoc idea (r24, from r16b) with validation numbers; no new model, fit or threshold;',
      'B remains the primary result and B vs RAW view A the main comparison; no model is re-selected on T1 results. They have no score, so no PR-AUC / ROC-AUC / calibration.', '',
      '## MAIN, STRICT and the precision-target curve (secondary)', LV.round(4).to_markdown(index=False), '',
      '## Campaign-style detection (per held-out group and variant) and first-detection delay', CAS.round(2).to_markdown(index=False), '',
      '## Replayed vs non-replayed attacks (command-template set seen among the training groups\' malicious sessions)', REP.round(4).to_markdown(index=False), '',
      '## Recall per behaviour family with ATT&CK tactic (reporting only)', FAM.round(4).to_markdown(index=False), '',
      '## RAW at event level (r18 metrics; frozen event-level W 0.80)', EVT.round(4).to_markdown(index=False), '', '## Stress (no retraining; frozen W 0.80): M1b renamed tools, M2 novelty masked - B, and AND-M6 = B\'s stressed alert AND M6-RF-default\'s normal alert', STR.round(4).to_markdown(index=False), '',
      '## B alerts on U sessions (descriptive only)', UT.to_markdown(index=False), '', '## Same-time BL alerts by host and image set (top 20)', BLT.head(20).to_markdown(index=False), '',
      'Calibration curves (10 bins, calibrated probabilities): t1_calibration_curves.csv.']
_o(os.path.join(ROUT, 't1_outer.md'), 'w').write('\n'.join(md) + '\n')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(MT[MT.scope == 'pooled'][show].round(4).to_string(index=False)); print(PAIR.round(4).to_string(index=False)); log(f'T1 PHASE 2 DONE -> {ROUT}')
