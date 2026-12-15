"""V9 Phase 3 engine, exactly as P3_PLAN.md (r0 + r1 + r2 + r3 + r4 + r4a + r4b + r5 + r6; sha256 in P3_SHA256.txt). Classical ML only.
Every fitted unit is saved and skipped when present, so each call works until --budget seconds, then exits; rerun
until `--stage status` reports nothing left. Run order: fit -> shap -> demo -> report.
  python3 train_v9.py pt --stage fit    [--budget 150] [--only main,abl_A1]
  python3 train_v9.py pt --stage shap   [--budget 150]
  python3 train_v9.py pt --stage demo
  python3 train_v9.py pt --stage report [--budget 150]
  python3 train_v9.py pt --stage status
  python3 train_v9.py pt --stage inner  [--only run2]   validation-only summary from inner-fold files (r6.5b)
  python3 train_v9.py pt --only run2 [--refit]           r6 Run 2: inner folds only; refits (test scores) need --refit (r6.5d)
  --smoke: code test only (tiny caps/trees, writes to ~/v9_smoke, prints no metrics).
Outputs: runs/<kind>/<config>/*.npz (row ids into v9data.load + raw scores), runs/<kind>/shap, demo, report.
Where the plan is silent, the choice made is listed in NOTES and copied into the report."""
import os, sys, re, json, time, glob, zipfile, hashlib, argparse, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import lightgbm as lgb, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.calibration import calibration_curve
import v9data
from v9enc import Enc
H = v9data.H

ap = argparse.ArgumentParser()
ap.add_argument('kind', choices=['pt', 'ls', 'fb'])
ap.add_argument('--stage', default='fit', choices=['fit', 'shap', 'demo', 'report', 'status', 'inner'])
ap.add_argument('--refit', action='store_true', help='r6.5d: also fit refits (test scores) of configs with refit_gate, after approval')
ap.add_argument('--budget', type=float, default=150.0)
ap.add_argument('--only', default='')
ap.add_argument('--smoke', action='store_true')
A = ap.parse_args(); KIND = A.kind; T0 = time.time()
CAP, NT, NBOOT, SHAP_ALERTS, SHAP_BATCH = 200_000, 300, 1000, 400, 100      # plan 1, 4, 6; SHAP sizes: NOTES
if A.smoke: CAP, NT, NBOOT, SHAP_ALERTS, SHAP_BATCH = 3000, 10, 20, 30, 20
SEED, BSEED, MAIN, STRICT = 42, 7, 1.0, 0.1
WINDOW_SOURCE = 'auth'       # r2.1 + r3.4: window = first..last record of the Security (auth) export (matches exposure_reference.csv 48/48);
                             # 'export' (Security + Sysmon records) differs by <= 0.005 host-days in 23 of 48 rows
ROOT = os.path.join(os.path.expanduser('~'), 'v9_smoke') if A.smoke else os.path.join(H, 'runs')
RUN = os.path.join(ROOT, KIND); os.makedirs(RUN, exist_ok=True)
ONLY = {x for x in A.only.split(',') if x}
def left(): return A.budget - (time.time() - T0)
def log(*a): print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)

NOTES = {
 'tie_break': 'setting with highest inner recall at MAIN; ties -> higher inner PR-AUC -> earlier grid position',
 'test_conf': 'report: every test row (per fold and pooled) adds TP, FP (benign), FP (BL), FN, precision = TP/(TP+FP benign) and F1 '
              'at MAIN and STRICT (definitions as inner_detail); pooled counts are summed from per-fold alerts (per-fold thresholds) and '
              'asserted equal to the fold sums; reporting only',
 'inner_detail': '--stage inner also writes <config>_inner_detail.csv: per outer fold and feature set, for the inner-chosen setting, pooled inner OOF TP, FP (benign), FP (BL), FN, precision = TP/(TP+FP benign), F1, benign and BL false alarms per exposure host-day at MAIN and STRICT, PR-AUC, ROC-AUC; recall cross-checked against the existing <config>_inner.csv',
 'run2': 'r6: Logistic Regression only, C in {0.01, 0.03, 0.1, 0.3, 1.0}, FULL, CORE and CORE+A8 (core_a8 = CORE '
         'features with A8 masked rarity); folds, budgets, exposure, selection, eligibility, cap and scores as main; own '
         'folder runs/pt/run2; fit stage makes inner folds only, refits (test scores) only with --refit after approval',
 'scores': 'r5.1: scores computed and stored as float64 on an unbounded scale - LR decision_function (log-odds), LightGBM and '
           'M6 raw score (log-odds; M6 session score = max event raw score), RF predict_proba (float64), IF -score_samples; '
           'thresholds and calibration (isotonic/Platt) use these scores',
 'spw': 'r5.2: LightGBM/M6 scale_pos_weight in {1, sqrt(neg/pos)} of the capped fit set, tuned by inner CV; grid order '
        '(num_leaves, min_child_samples, spw) with spw innermost (1 before sqrt)',
 'selection_fset': 'ranking, eligibility (ii) and selection use FULL; BEHAVIOUR-CORE enters via rule 2(i); '
                   'r2.2: the demo model is the BEHAVIOUR-CORE version of the selected model (its own core setting, threshold, calibration)',
 'if_only_eligible': 'if no supervised model is eligible but M5 is, M5 is the best eligible and is selected (flagged)',
 'threshold': 'k = floor(budget x benign exposure host-days); threshold = (k+1)-th highest benign score; alert = score > threshold',
 'exposure': 'r2.1: sum over (variant, part-class, host with >= 1 session of that class there) of the window length in days; '
             'windows from cache/exposure_windows.csv (WINDOW_SOURCE); benign_days, pre_attack, BL; used for every budget and false-alarm rate',
 'rarity_counts': 'fold-wise rarity/novelty counted over ALL training-benign sessions of the fit groups (not the 200k sample)',
 'neg_cap': 'proportional to variant counts (largest remainder), numpy default_rng(42), drawn per variant in sorted order',
 'categoricals': 'one-hot / LightGBM category vocabulary from the fit rows only; unseen category -> all-zero / missing',
 'pooled_ranking': 'pooled-over-folds PR-AUC, ROC-AUC and Brier use calibrated probabilities; per-fold ones use raw scores',
 'attack_step': 'per session type: successful Windows-mapped actions (P1 rule: host from c2 session_host or target, '
                'clock -60 min, window [start-1 min, end+15 min]); mapped = >=1 malicious session of this type overlaps '
                'the window; recall = mapped actions with >=1 alerted malicious session / mapped actions',
 'bootstrap': 'positive clusters and negative clusters resampled separately; BL rows share the (variant, host) clusters; '
              'weighted AP ignores score ties',
 'secondary_artefacts': "'secondary analysis keeps artefacts' is run as ablation A7 (M4 and selected model)",
 'ablation_groups': 'see ABL in train_v9.py; groups that do not exist for a session type are reported as n/a',
 'lofo': 'the left-out family is removed from training positives (outer and inner) and from inner recall; '
         'model type = the main selected model of that outer fold, re-tuned on the inner grid',
 's7': 'positives = attack-day sessions with supplied_any = 1; negatives = all other sessions (incl. BL); '
       'threshold from inner OOF supplied negatives at MAIN; tested on evidence malicious and BL',
 'shap': f'per outer fold: all held-out malicious + up to {SHAP_ALERTS} MAIN alerts (seed 42); TreeExplainer (RF, IF), '
         'LightGBM pred_contrib, LinearExplainer with 1,000 fit rows as background (LR); one-hot mass summed per feature',
 'm6': 'PT only. Unit = one S1 process creation in a Phase 1 session (events_v9.py); own process features only '
       '(path class, integrity, account, unsigned, command length/entropy/IP/port counts, 7 command flags, 13 own Sysmon '
       'activity counts); image-family indicators, parent, tree, rarity excluded. Labels r2.3a: own tier D/S = 1, B = 0, '
       'U/BL/NA never train. Negatives capped at 200k events per fit (stratified by variant). Session score = max over '
       'its events; thresholds/exposure/metrics at session level as for M2-M5. FULL only (no rootparent/src in M6, so '
       'CORE is identical). Not in selection (section 8 ranks M2-M5), not in SHAP, not in secondary splits. '
       'r3.3: LS per-event M6 is not built: 100% of logon sessions (and of malicious ones) contain exactly one 4624 event, '
       'so a per-event logon unit equals the session unit minus its few aggregates; per-event vs session is reported for PT only.',
 'core_novelty': 'r3.1: LS/FB CORE computes F_novelty from (account class|role|logon type|auth package), without the source class; '
                 'FULL keeps the r0 key; asserted that no CORE feature is derived from F_src/F_rootparent',
 'demo_bundle': 'r3.2 + r4.3b: bundle stores training-benign count tables (PT images + templates, or masked templates under A8; '
                'LS/FB CORE novelty key) from all four groups, the column list and the SHA-256 of features_v9.py (and v9mask.py under A8); '
                'it carries no code. v9enc loads template/pclass from the hash-verified features_v9.py (only those definitions are compiled, '
                'because importing features_v9.py runs the Phase 2 pipeline) and refuses to score on a hash mismatch',
 'a8': 'r4.1 + r4a + r4b (PT, final): masked templates (v9mask.py, rules r4b: registry, OS binary (features_v9.FAM); r4a: switch, URL, quoted string, path, name/extension; built by masked_v9.py from raw command lines; unmasked re-derivation reproduces '
       'Phase 2 TOK_templates for every session); F_rare_template_max and F_n_novel_templates recomputed fold-wise with '
       'leave-self-out; F_rare_image_max removed; M4 and the selected model, FULL and CORE; inner folds of outer ALL are run '
       'for the selected model (CORE needed by r4.2)',
 'demo_rule': 'r4.2: for outer ALL, demo uses A8 rarity if CORE inner pooled-OOF recall at MAIN of the selected model with A8 '
              '>= 0.9 x the same with main rarity; otherwise main CORE. Both recalls are written to demo/demo_rule.json and the report',
 's5': 'PT only (bands are process counts)',
 'reuse': "inner fold h of outer 'ALL' is the same fit as the refit of outer h with that setting; reused when present",
}
GRID = {'LR': [dict(C=0.1), dict(C=1.0)],
        'RF': [dict(min_samples_leaf=a, max_depth=b) for a in (5, 20) for b in (8, 16)],
        'LGBM': [dict(num_leaves=a, min_child_samples=b, spw=w) for a in (7, 15) for b in (20, 50) for w in ('1', 'sqrt')],   # r5.2
        'IF': [{}]}
GRID['M6'] = GRID['LGBM']                                                   # section 4: M6 grid as M4
def grid(cfg, m): return (cfg.get('grid') or {}).get(m, GRID[m])            # r6: a config may carry its own grid
def fbase(fset): return 'core' if fset == 'core_a8' else fset                # r6: core_a8 = CORE features ...
def frare(cfg, fset): return 'masked' if fset == 'core_a8' else cfg['rare']  # ... with A8 masked rarity
MODELS = ['LR', 'RF', 'LGBM', 'IF']; SIMPLE = ['LR', 'RF', 'LGBM']           # r1: M1 removed
RARE = {'pt': ['F_rare_image_max', 'F_rare_template_max', 'F_n_novel_templates'], 'ls': ['F_novelty'], 'fb': ['F_novelty']}
ABL = {'pt': {'A1': r'^F_share_(il|acct)_', 'A2': r'^F_(log_duration|procs_per_min)$',
              'A3': r'^F_(log_nprocs|depth|max_children|n_images)$', 'A4': r'^F_rootparent$', 'A5': r'^F_share_path_',
              'A6': r'^F_(rare_|n_novel_)'},
       'ls': {'A1': r'^F_(acct|elevated|has_4672)$', 'A3': r'^F_(log_n4624|n_procs)$', 'A6': r'^F_novelty$'},
       'fb': {'A1': r'^F_acct$', 'A2': r'^F_log_duration$', 'A3': r'^F_log_nfail$', 'A6': r'^F_novelty$'}}
SPLITS = {'logo': ['A', 'B', 'C', 'D'], 'lovo': [f'v{v}' for v in (2, 4, 5, 6, 7, 8, 9, 10)], 'g3': ['A', 'B', 'CD']}

# ---------------------------------------------------------------- data
_ST = {}
def state(art=False):
    if art in _ST: return _ST[art]
    _ST.clear(); t = time.time()
    D = v9data.load(KIND, keep_artefacts=art)
    s = {'art': art, 'n': len(D), 'label': D.label.astype(str).values, 'y': D.y.values.astype(np.int8),
         'variant': D.variant.values.astype(int), 'host': D.host.astype(str).values, 'fam': D.fam.astype(str).values,
         't0': pd.to_datetime(D.start, utc=True, format='ISO8601').dt.tz_localize(None).values, 'size': None}
    s['t1'] = s['t0'].copy(); exposure_keys(s, D)
    if KIND == 'pt':
        ps = pd.concat([pd.read_csv(f, usecols=['variant', 'part', 'host', 'sid', 'n_procs', 'end'], dtype={'sid': str})
                        for f in sorted(glob.glob(os.path.join(H, '..', '04_labels', 'out', 'v*', 'pt_sessions.csv.gz')))])
        m = D[['variant', 'part', 'host', 'sid']].astype({'sid': str}).merge(ps, how='left', on=['variant', 'part', 'host', 'sid'])
        assert len(m) == len(D) and m.end.notna().all(), 'pt_sessions join failed'
        s['t1'] = pd.to_datetime(m.end, utc=True, format='ISO8601').dt.tz_localize(None).values; s['size'] = m.n_procs.values
    g = D.grp.astype(str)
    s['groups'] = {'logo': g.values, 'lovo': ('v' + D.variant.astype(str)).values, 'g3': g.replace({'C': 'CD', 'D': 'CD'}).values}
    s['ytr'] = {'evidence': np.where(s['label'] == 'malicious', 1, np.where(s['label'] == 'benign', 0, -1)).astype(np.int8)}
    if KIND == 'pt': s['ytr']['supplied'] = ((D.part == 'attack') & (D.supplied_any == 1)).astype(np.int8).values
    F = v9data.features(KIND, D, 'full'); s['F'] = F; s['cats'] = [c for c in F if D[c].dtype == object]
    s['X'] = pd.DataFrame({c: (D[c].astype(str) if c in s['cats'] else pd.to_numeric(D[c], errors='coerce').astype(np.float32)) for c in F})
    s['rar'] = {}; s['ev'] = None
    if KIND == 'pt': s['keys'] = D[['variant', 'part', 'host', 'sid']].astype({'sid': str}).reset_index(drop=True)
    del D
    _ST[art] = s; log(f'state {KIND} art={art}: {s["n"]} sessions ({time.time()-t:.0f}s)'); return s

def windows():
    W = pd.read_csv(os.path.join(v9data.CACHE, 'exposure_windows.csv')); out = {}
    T = lambda x: pd.Timestamp(x).tz_convert('UTC').tz_localize(None)
    for r in W.itertuples():
        cut = T(r.cut); g = lambda part, e: T(getattr(r, f'{part}_{WINDOW_SOURCE}_{e}'))
        out[r.variant] = dict(cut=cut, spans={'benign_days': (g('benign', 'start'), g('benign', 'end')),
                                              'pre_attack': (g('attack', 'start'), cut), 'BL': (cut, g('attack', 'end'))})
    return out

def exposure_keys(s, D):
    """r2.1: each session gets the exposure class of its part; key (variant, host, class) contributes that class window once."""
    W = windows(); part = D.part.astype(str).values; lab = s['label']; cut = np.array([W[v]['cut'] for v in s['variant']], dtype='datetime64[ns]')
    xc = np.where(part == 'benign', 'benign_days', np.where(lab == 'BL', 'BL', np.where(lab == 'benign', 'pre_attack',
                  np.where(s['t0'] < cut, 'pre_attack', 'BL'))))          # last branch: only rows outside benign/BL (S7 negatives)
    bad = ((part == 'attack') & (lab == 'benign') & (s['t0'] >= cut)).sum() + ((lab == 'BL') & (s['t0'] < cut)).sum()
    if bad: log(f'note: {bad} sessions start on the other side of the cut than their class (BL sessions straddling it); exposure uses the class')
    key = pd.Series(s['variant'].astype(str)) + '|' + s['host'] + '|' + xc
    codes, uniq = pd.factorize(key); s['xk'] = codes.astype(np.int32); s['xclass'] = xc
    s['xdk'] = np.array([(lambda a, b: (b - a).total_seconds() / 86400)(*W[int(u.split('|')[0])]['spans'][u.split('|')[2]]) for u in uniq])

def families():
    p = os.path.join(RUN, 'families.json')
    if not os.path.exists(p):
        s = state(False); f = pd.Series(s['fam'][s['y'] == 1]).value_counts()
        json.dump({k: int(v) for k, v in f[f >= 10].items()}, open(p, 'w'), indent=1)
    return json.load(open(p))
def slug(x): return re.sub(r'[^A-Za-z0-9]+', '_', x)

def configs():
    base = dict(split='logo', fsets=['full'], art=False, labels='evidence', drop=None, lofo=None, demo=False, rare='main', all_sel=False,
                all_outer=False, grid=None, refit_gate=False)
    C = [dict(base, name='main', fsets=['full', 'core'], models=MODELS + (['M6'] if KIND == 'pt' else []), demo=True)]
    for a in ['A1', 'A2', 'A3', 'A4', 'A5', 'A6']:
        if a in ABL[KIND]: C.append(dict(base, name=f'abl_{a}', models=['LGBM', 'SEL'], drop=a))
    if KIND == 'pt': C.append(dict(base, name='abl_A8', models=['LGBM', 'SEL'], fsets=['full', 'core'], rare='masked', all_sel=True))   # r4.1
    for f in families(): C.append(dict(base, name=f'lofo_{slug(f)}', models=['SEL'], lofo=f))
    if KIND == 'pt': C.append(dict(base, name='s7_supplied', models=['LGBM'], labels='supplied'))
    C.append(dict(base, name='abl_A7', models=['LGBM', 'SEL'], art=True))
    C.append(dict(base, name='run2', models=['LR'], fsets=['full', 'core'] + (['core_a8'] if KIND == 'pt' else []), all_outer=True,
                  grid={'LR': [dict(C=c) for c in (0.01, 0.03, 0.1, 0.3, 1.0)]}, refit_gate=True))      # r6
    C.append(dict(base, name='sec_lovo', split='lovo', fsets=['full', 'core'], models=MODELS))
    C.append(dict(base, name='sec_3fold', split='g3', fsets=['full', 'core'], models=MODELS))
    return C
CFG = {}
def cfgs():
    if not CFG:
        for c in configs(): CFG[c['name']] = c
    return CFG

def cols(cfg, fset):
    rare, fset = frare(cfg, fset), fbase(fset)
    s = state(cfg['art']); c = [x for x in s['F'] if not (fset == 'core' and x in v9data.CORE_DROP[KIND])] + RARE[KIND]
    if cfg['drop']: rx = re.compile(ABL[KIND][cfg['drop']]); c = [x for x in c if not rx.search(x)]
    if rare == 'masked': c = [x for x in c if x != 'F_rare_image_max']          # r4.1
    if fset == 'core':                                     # r3.1: no CORE feature may be derived from a banned feature
        bad = [x for x in c if set(v9data.sources(KIND, x, 'core')) & set(v9data.CORE_DROP[KIND])]
        assert not bad, f'CORE features derived from {v9data.CORE_DROP[KIND]}: {bad}'
    return c

def rarity(s, split, fit_g, fset='full', rare='main'):
    fset = 'full' if KIND == 'pt' else fset                 # r3.1: PT rarity has no source class; LS/FB key depends on fset
    key = (split, tuple(sorted(fit_g)), fset, rare)
    if key not in s['rar']:
        if len(s['rar']) >= 12: s['rar'].pop(next(iter(s['rar'])))
        tb = np.isin(s['groups'][split], list(fit_g)) & (s['label'] == 'benign')
        s['rar'][key] = v9data.rarity(KIND, range(s['n']), tb, art=s['art'], fset=fset, rare=rare).astype(np.float32)
    return s['rar'][key]

def frame(s, C, idx, R):
    X = s['X'].iloc[idx][[c for c in C if c in s['X'].columns]].reset_index(drop=True)
    for c in C:
        if c in R.columns: X[c] = R[c].values[idx]
    return X[C]

def make(model, p, npos, nneg):
    if model == 'LR': return LogisticRegression(C=p['C'], penalty='l2', class_weight='balanced', max_iter=2000)
    if model == 'RF': return RandomForestClassifier(n_estimators=NT, max_features='sqrt', class_weight='balanced_subsample',
                                                    random_state=SEED, n_jobs=-1, **p)
    if model == 'LGBM':
        p = dict(p); w = p.pop('spw'); spw = 1.0 if w == '1' else float(np.sqrt(nneg / max(npos, 1)))   # r5.2
        return lgb.LGBMClassifier(n_estimators=NT, learning_rate=0.05, colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                                  scale_pos_weight=spw, random_state=SEED, n_jobs=2, verbose=-1, **p)
    return IsolationForest(n_estimators=NT, max_samples=256, random_state=SEED, n_jobs=-1)

def cap(idx, var):
    if len(idx) <= CAP: return idx
    rng = np.random.default_rng(SEED); v = var[idx]; vs, cnt = np.unique(v, return_counts=True)
    q = cnt / cnt.sum() * CAP; k = np.floor(q).astype(int); k[np.argsort(-(q - k))[:CAP - k.sum()]] += 1
    return np.sort(np.concatenate([rng.choice(idx[v == u], size=kk, replace=False) for u, kk in zip(vs, k)]))

def score(M, model, Z):
    """r5.1: float64, unbounded scale (no probability rounding to exactly 1.0)."""
    if model == 'IF': return -M.score_samples(Z).astype(np.float64)
    if model == 'LR': return M.decision_function(Z).astype(np.float64)
    if model in ('LGBM', 'M6'): return M.predict(Z, raw_score=True).astype(np.float64)
    return M.predict_proba(Z)[:, 1].astype(np.float64)

def fsets_for(cfg, m): return ['full'] if m == 'M6' else cfg['fsets']

def events(s):
    """Per-event table mapped to this state's session rows; events of sessions outside the state (U, artefacts) dropped."""
    if s['ev'] is None:
        E = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(os.path.join(v9data.CACHE, 'pt_events_v*.pkl')))], ignore_index=True)
        assert len(E) == 1181290, f'expected 1,181,290 session processes, got {len(E)}'
        K = s['keys'].assign(sess=np.arange(s['n'], dtype=np.int32))
        E = E.astype({'sid': str}).merge(K, on=['variant', 'part', 'host', 'sid'], how='inner')
        ye = np.where(E.tier.isin(['D', 'S']), 1, np.where(E.tier == 'B', 0, -1)).astype(np.int8)
        lab = s['label'][E.sess.values]
        log(f'M6 events: {len(E)} in {len(np.unique(E.sess))} sessions; train 1/0 = {(ye == 1).sum()}/{(ye == 0).sum()}; '
            f'B-tier events in BL sessions (train as 0, r2.3a) = {((ye == 0) & (lab == "BL")).sum()}; '
            f'in malicious sessions = {((ye == 0) & (lab == "malicious")).sum()}; D/S events outside malicious sessions = {((ye == 1) & (lab != "malicious")).sum()}')
        assert len(np.unique(E.sess)) == s['n'], 'every session must have >= 1 event'
        ec = [c for c in E.columns if c.startswith('E_')]
        s['ev'] = dict(sess=E.sess.values, y=ye, variant=E.variant.values.astype(int), cols=ec,
                       cats=[c for c in ec if E[c].dtype == object], X=E[ec].reset_index(drop=True))
    return s['ev']

def fit_unit_m6(cfg, p, fit_g, pred_g):
    s = state(cfg['art']); ev = events(s); G = s['groups'][cfg['split']][ev['sess']]
    fitm = np.isin(G, list(fit_g)); pos = np.where(fitm & (ev['y'] == 1))[0]; neg = cap(np.where(fitm & (ev['y'] == 0))[0], ev['variant'])
    fi = np.concatenate([pos, neg]); Xf = ev['X'].iloc[fi].reset_index(drop=True); enc = Enc(Xf, ev['cats'], 'LGBM')
    M = make('LGBM', p, len(pos), len(neg)); M.fit(enc.tf(Xf), np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)); del Xf
    pe = np.where(np.isin(G, list(pred_g)))[0]; smax = np.full(s['n'], -np.inf)
    for a in range(0, len(pe), 200_000):
        b = pe[a:a + 200_000]; np.maximum.at(smax, ev['sess'][b], score(M, 'M6', enc.tf(ev['X'].iloc[b].reset_index(drop=True))))
    pi = np.where(np.isin(s['groups'][cfg['split']], list(pred_g)))[0]
    assert np.isfinite(smax[pi]).all(); return pi.astype(np.int32), smax[pi]

def fit_unit(cfg, fset, model, p, fit_g, pred_g, keep=False):
    if model == 'M6': return fit_unit_m6(cfg, p, fit_g, pred_g)
    s = state(cfg['art']); G = s['groups'][cfg['split']]; yt = s['ytr'][cfg['labels']]
    fitm = np.isin(G, list(fit_g)); ok = yt >= 0
    if cfg['lofo']: ok &= ~((s['y'] == 1) & (s['fam'] == cfg['lofo']))
    pos = np.where(fitm & ok & (yt == 1))[0]; neg = cap(np.where(fitm & ok & (yt == 0))[0], s['variant'])
    R = rarity(s, cfg['split'], fit_g, fbase(fset), frare(cfg, fset)); C = cols(cfg, fset)
    fi = neg if model == 'IF' else np.concatenate([pos, neg])
    Xf = frame(s, C, fi, R); enc = Enc(Xf, s['cats'], model); Zf = enc.tf(Xf); M = make(model, p, len(pos), len(neg))
    if model == 'IF': M.fit(Zf)
    else: M.fit(Zf, np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int))
    bg = None
    if keep and model == 'LR': bg = Zf[np.random.default_rng(SEED).choice(len(Zf), min(1000, len(Zf)), replace=False)]
    del Xf, Zf
    pi = np.where(np.isin(G, list(pred_g)))[0]; sc = np.empty(len(pi), np.float64)
    for a in range(0, len(pi), 100_000): sc[a:a + 100_000] = score(M, model, enc.tf(frame(s, C, pi[a:a + 100_000], R)))
    return (pi.astype(np.int32), sc, (M, enc, C, bg, R)) if keep else (pi.astype(np.int32), sc)

# ---------------------------------------------------------------- units, thresholds, selection
def upath(cfg, fset, model, outer, stage, si): return os.path.join(RUN, cfg['name'], f'{fset}__{model}__{outer}__{stage}__s{si}.npz')
def save(p, rows, sc, **meta):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = p[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, rows=rows, score=sc, meta=json.dumps(meta)); os.replace(tmp, p)
def loadu(p):
    if A.stage == 'inner' and '__in' not in os.path.basename(p): raise RuntimeError(f'--stage inner must not open {p}')   # r6.5b
    z = np.load(p); return z['rows'], z['score']
def inner_groups(cfg, outer): return [g for g in SPLITS[cfg['split']] if g != outer]
def outers(cfg): return SPLITS[cfg['split']] + (['ALL'] if cfg['demo'] or cfg['all_sel'] or cfg['all_outer'] else [])

def expo(s, idx): return float(s['xdk'][np.unique(s['xk'][idx])].sum()) if len(idx) else 0.0   # r2.1 exposure, host-days
def div(a, b): return a / b if b > 0 else np.nan
def thr(neg_scores, hd, budget):
    k = int(np.floor(budget * hd)); ss = np.sort(neg_scores)[::-1]
    return -np.inf if k >= len(ss) else float(ss[k])
def posneg(s, cfg, rows, test=False):
    if test or cfg['labels'] == 'evidence':
        lab = s['label'][rows]; pos = lab == 'malicious'; neg = lab == 'benign'
        if cfg['lofo'] and not test: pos &= s['fam'][rows] != cfg['lofo']
    else:
        yt = s['ytr'][cfg['labels']][rows]; pos = yt == 1; neg = yt == 0
    return pos, neg
def ap_(y, x): return float(average_precision_score(y, x)) if 0 < y.sum() < len(y) else np.nan
def auc_(y, x): return float(roc_auc_score(y, x)) if 0 < y.sum() < len(y) else np.nan

def oof(cfg, fset, model, outer, si):
    R, S = [], []
    for h in inner_groups(cfg, outer):
        p = upath(cfg, fset, model, outer, f'in{h}', si)
        if not os.path.exists(p): return None
        r, sc = loadu(p); R.append(r); S.append(sc)
    return np.concatenate(R), np.concatenate(S)

_STATS = {}
def istats(cfg, fset, model, outer, si):
    key = (cfg['name'], fset, model, outer, si)
    if key in _STATS: return _STATS[key]
    o = oof(cfg, fset, model, outer, si)
    if o is None: return None
    rows, sc = o; s = state(cfg['art']); pos, neg = posneg(s, cfg, rows)
    hd = expo(s, rows[neg]); t, ts = thr(sc[neg], hd, MAIN), thr(sc[neg], hd, STRICT)
    bl = s['label'][rows] == 'BL'; blhd = expo(s, rows[bl]); m = pos | neg
    r = dict(setting=si, params=grid(cfg, model)[si], n_pos=int(pos.sum()), n_neg=int(neg.sum()), exposure_hostdays=hd, thr_main=t,
             thr_strict=ts, recall_main=float((sc[pos] > t).mean()) if pos.any() else np.nan,
             recall_strict=float((sc[pos] > ts).mean()) if pos.any() else np.nan,
             fa_bl_per_hd=div(float((sc[bl] > t).sum()), blhd), pr_auc=ap_(pos[m], sc[m]))
    _STATS[key] = r; return r

def best(cfg, fset, model, outer):
    st = [istats(cfg, fset, model, outer, si) for si in range(len(grid(cfg, model)))]
    if any(x is None for x in st): return None
    key = lambda x: (np.nan_to_num(x['recall_main'], nan=-1), np.nan_to_num(x['pr_auc'], nan=-1), -x['setting'])
    return max(st, key=key)

_SEL = {}
def select(outer):
    """Section 8 rule on inner pooled OOF of the main configuration. Returns None while incomplete."""
    if outer in _SEL: return _SEL[outer]
    cfg = cfgs()['main']; rows = []
    for m in MODELS:
        bf, bc = best(cfg, 'full', m, outer), best(cfg, 'core', m, outer)
        if bf is None or bc is None: return None
        rF, rC = bf['recall_main'], bc['recall_main']
        e1 = bool(rC >= 0.7 * rF); e2 = bool(bf['fa_bl_per_hd'] <= 2 * MAIN)
        rows.append(dict(outer=outer, model=m, setting_full=bf['setting'], setting_core=bc['setting'], recall_full=rF,
                         recall_core=rC, core_ratio=rC / rF if rF else np.nan, fa_bl_per_hd=bf['fa_bl_per_hd'],
                         eligible_core=e1, eligible_bl=e2, eligible=e1 and e2))
    T = pd.DataFrame(rows); sup = T[T.model.isin(SIMPLE) & T.eligible]; iff = T[(T.model == 'IF') & T.eligible]
    bs = sup.recall_full.max() if len(sup) else -1.0; flag = ''
    if len(iff) and iff.recall_full.iloc[0] > bs: ch = 'IF'; flag = 'M5 best eligible' + ('; no supervised model eligible' if not len(sup) else '')
    elif len(sup): ch = next(m for m in SIMPLE if m in set(sup.model) and sup.set_index('model').recall_full[m] >= bs - 0.03)
    else: ch = None; flag = 'no model eligible'
    T['chosen'] = T.model == ch; T['flag'] = flag; _SEL[outer] = (ch, T); return _SEL[outer]

def calibrator(cfg, rows, sc):
    s = state(cfg['art']); pos, neg = posneg(s, cfg, rows, test=True); x = np.r_[sc[pos], sc[neg]]; y = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]
    if pos.sum() >= 30: return ('isotonic', IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(x, y))
    return ('platt', LogisticRegression(C=1e6, max_iter=1000).fit(x[:, None], y))
def calibrate(cal, sc): return cal[1].predict(sc) if cal[0] == 'isotonic' else cal[1].predict_proba(np.asarray(sc)[:, None])[:, 1]

# ---------------------------------------------------------------- stage: fit
def units():
    for cfg in cfgs().values():
        if ONLY and cfg['name'] not in ONLY: continue
        for outer in outers(cfg):
            if outer == 'ALL' and cfg['all_sel'] and not cfg['demo']:   # r4.2: an all_sel config runs only the selected model at ALL
                r = select('ALL')
                if r is None: yield ('blocked', cfg['name'], outer, 'SEL'); continue
                ms = [r[0]] if r[0] else []
            else:
                ms = []
                for m in cfg['models']:
                    if m == 'SEL':
                        r = select(outer)
                        if r is None: yield ('blocked', cfg['name'], outer, 'SEL'); continue
                        if r[0] is None or r[0] in cfg['models']: continue
                        m = r[0]
                    ms.append(m)
            for m in ms:
                for fset in fsets_for(cfg, m):
                    for h in inner_groups(cfg, outer):
                        for si in range(len(grid(cfg, m))): yield ('in', cfg, fset, m, outer, h, si)
                    if outer != 'ALL' and (A.refit or not cfg['refit_gate']): yield ('refit', cfg, fset, m, outer, None, None)

def run_fit():
    n = dict(done=0, fitted=0, todo=0, blocked=0)
    for o in SPLITS['logo'] + ['ALL']: select(o)   # resolve 'SEL' on the main data before any artefact-kept units
    for u in units():
        if u[0] == 'blocked': n['blocked'] += 1; continue
        st, cfg, fset, m, outer, h, si = u
        if st == 'refit':
            b = best(cfg, fset, m, outer)
            if b is None: n['blocked'] += 1; continue
            si = b['setting']; p = upath(cfg, fset, m, outer, 'refit', si); fg, pg = inner_groups(cfg, outer), [outer]
        else:
            p = upath(cfg, fset, m, outer, f'in{h}', si); fg, pg = [g for g in inner_groups(cfg, outer) if g != h], [h]
            twin = upath(cfg, fset, m, h, 'refit', si)
            if outer == 'ALL' and os.path.exists(twin) and not os.path.exists(p):
                r, sc = loadu(twin); save(p, r, sc, reused=twin)
        if os.path.exists(p): n['done'] += 1; continue
        if left() <= 0: n['todo'] += 1; continue
        t = time.time(); rows, sc = fit_unit(cfg, fset, m, grid(cfg, m)[si], fg, pg)
        save(p, rows, sc, cfg=cfg['name'], fset=fset, model=m, outer=outer, stage=st, setting=grid(cfg, m)[si], fit=fg, pred=pg,
             cap=CAP, trees=NT, secs=round(time.time() - t, 1))
        n['done'] += 1; n['fitted'] += 1; log(f'{cfg["name"]} {fset} {m} outer={outer} {st} {pg} s{si} ({time.time()-t:.0f}s)')
    log('FIT', json.dumps(n), 'ALL FIT UNITS DONE' if n['todo'] == 0 and n['blocked'] == 0 else 'rerun to continue')
    return n

# ---------------------------------------------------------------- stage: shap (S8 + S1 monitoring)
def shap_rows(s, rows, sc, t):
    pos = np.where(s['label'][rows] == 'malicious')[0]; al = np.setdiff1d(np.where(sc > t)[0], pos)
    if len(al) > SHAP_ALERTS: al = np.sort(np.random.default_rng(SEED).choice(al, SHAP_ALERTS, replace=False))
    return np.r_[pos, al]

def run_shap():
    import shap
    cfg = cfgs()['main']; todo = 0
    for outer in SPLITS['logo']:
        for fset in cfg['fsets']:
            for m in MODELS:
                b = best(cfg, fset, m, outer)
                p = upath(cfg, fset, m, outer, 'refit', b['setting']) if b else None
                if p is None or not os.path.exists(p): todo += 1; continue
                d = os.path.join(RUN, 'shap', f'{fset}__{m}__{outer}'); os.makedirs(d, exist_ok=True)
                rows, sc = loadu(p); s = state(False); sel = shap_rows(s, rows, sc, b['thr_main'])
                nb = int(np.ceil(len(sel) / SHAP_BATCH))
                if all(os.path.exists(os.path.join(d, f'b{i}.npz')) for i in range(nb)): continue
                if left() <= 0: todo += 1; continue
                mp = os.path.join(d, 'model.joblib')
                if os.path.exists(mp): M, enc, C, bg = joblib.load(mp)
                else:
                    t = time.time()
                    _, sc2, (M, enc, C, bg, _) = fit_unit(cfg, fset, m, grid(cfg, m)[b['setting']], inner_groups(cfg, outer), [outer], keep=True)
                    assert np.allclose(sc2, sc, atol=1e-5), 'refit not reproducible'
                    joblib.dump((M, enc, C, bg), mp, compress=3); log(f'shap refit {fset} {m} {outer} ({time.time()-t:.0f}s)')
                R = rarity(s, 'logo', inner_groups(cfg, outer), fset)
                for i in range(nb):
                    bp = os.path.join(d, f'b{i}.npz')
                    if os.path.exists(bp): continue
                    if left() <= 0: todo += 1; break
                    li = sel[i * SHAP_BATCH:(i + 1) * SHAP_BATCH]; Z = enc.tf(frame(s, C, rows[li], R))
                    if m == 'LGBM': V = M.booster_.predict(Z, pred_contrib=True)[:, :-1]
                    elif m == 'LR': V = shap.LinearExplainer(M, shap.maskers.Independent(bg)).shap_values(Z)
                    else:
                        V = shap.TreeExplainer(M).shap_values(Z, check_additivity=False)
                        if isinstance(V, list): V = V[1]
                        if np.ndim(V) == 3: V = V[:, :, 1]
                    np.savez_compressed(bp, rows=rows[li], alert=(sc[li] > b['thr_main']), shap=np.asarray(V, np.float32),
                                        names=np.array(enc.names()))
                    log(f'shap {fset} {m} {outer} batch {i+1}/{nb}')
    log('SHAP', 'ALL SHAP DONE' if todo == 0 else f'{todo} pending (finish fit, then rerun)')

# ---------------------------------------------------------------- stage: demo (section 8.4)
def demo_rule():
    """r4.2, inner validation only: CORE inner pooled-OOF recall at MAIN of the selected model, A8 vs main rarity, outer ALL."""
    r = select('ALL'); ch = r[0] if r else None
    if KIND != 'pt' or ch is None: return dict(selected=ch, decision='main', reason='A8 is PT only' if KIND != 'pt' else 'no selected model')
    bm, ba = best(cfgs()['main'], 'core', ch, 'ALL'), best(cfgs()['abl_A8'], 'core', ch, 'ALL')
    if bm is None or ba is None: return dict(selected=ch, decision='blocked')
    rm, ra = bm['recall_main'], ba['recall_main']
    return dict(selected=ch, recall_core_main_rarity=rm, recall_core_A8=ra, ratio=ra / rm if rm else np.nan,
                setting_main=bm['params'], setting_A8=ba['params'], decision='A8' if ra >= 0.9 * rm else 'main')

def run_demo():
    r = select('ALL')
    if r is None: log('DEMO blocked: inner folds of outer ALL incomplete'); return
    ch, T = r; d = os.path.join(RUN, 'demo'); os.makedirs(d, exist_ok=True); T.to_csv(os.path.join(d, 'selection_ALL.csv'), index=False)
    if ch is None: log('DEMO: no eligible model; nothing refitted (see selection_ALL.csv)'); return
    FS = 'core'                                          # r2.2: selection on FULL, demo = BEHAVIOUR-CORE version of the selected model
    rule = demo_rule(); json.dump(rule, open(os.path.join(d, 'demo_rule.json'), 'w'), indent=1, default=str)
    if rule['decision'] == 'blocked': log('DEMO blocked: A8 inner folds of outer ALL incomplete (r4.2 needs them)'); return
    cfg = cfgs()['abl_A8' if rule['decision'] == 'A8' else 'main']
    b = best(cfg, FS, ch, 'ALL'); rows, sc = oof(cfg, FS, ch, 'ALL', b['setting'])
    cal = calibrator(cfg, rows, sc); t = time.time()
    _, _, (M, enc, C, _, _) = fit_unit(cfg, FS, ch, grid(cfg, ch)[b['setting']], SPLITS['logo'], [], keep=True)
    assert not set(C) & set(v9data.CORE_DROP[KIND]), 'demo model must not use banned-adjacent features'
    s = state(False); tb = s['label'] == 'benign'                          # r3.2: all four groups' training benign
    import v9enc
    joblib.dump(dict(kind=KIND, model_name=ch, fset=FS, selected_on='full', setting=grid(cfg, ch)[b['setting']], model=M, encoder=enc, columns=C,
                     rarity=cfg['rare'], demo_rule=rule, ref_counts=v9data.benign_counts(KIND, tb, rare=cfg['rare']), ref_n_benign=int(tb.sum()),
                     novkey=v9data.NOVKEY['core'] if KIND != 'pt' else None, features_v9_sha256=v9enc.sha256(v9enc.FV9),
                     v9mask_sha256=v9enc.sha256(os.path.join(H, 'v9mask.py')) if cfg['rare'] == 'masked' else None,
                     mask_rules=__import__('v9mask').RULES if cfg['rare'] == 'masked' else None,
                     thr_main=b['thr_main'], thr_strict=b['thr_strict'], calibrator=cal, notes=NOTES,
                     versions=dict(lightgbm=lgb.__version__, numpy=np.__version__, pandas=pd.__version__)),
                os.path.join(d, f'demo_{KIND}.joblib'), compress=3)
    log(f'DEMO saved: {ch} BEHAVIOUR-CORE, rarity={cfg["rare"]} (r4.2: {rule["decision"]}) ({time.time()-t:.0f}s)')

# ---------------------------------------------------------------- stage: report
IP2H = {'192.168.4.12': 'media', '192.168.4.20': 'apps', '192.168.4.5': 'dc', '192.168.4.16': 'mail', '192.168.4.44': 'ca',
        '192.168.4.46': 'rootca', '192.168.3.9': 'mailrelay', **{f'192.168.3.{i}': f'hq{i-10:02d}' for i in range(11, 31)}}
def actions():
    p = os.path.join(ROOT, 'actions.pkl')
    if os.path.exists(p): return pd.read_pickle(p)
    zd = next(d for d in [os.environ.get('AINCEPTION_DIR', ''), os.path.join(H, '..', '..', 'AInception'),
                          r'D:\Asia Pasific\Y3S2\AInception'] if d and os.path.isdir(d))
    out = []; sh = pd.Timedelta(minutes=60)
    for v in (2, 4, 5, 6, 7, 8, 9, 10):
        for a in json.loads(zipfile.ZipFile(os.path.join(zd, f'SL300_variant_{v}.zip')).read(f'variant{v}/attack_log/sl300_{v}.json'))['actions']:
            if a.get('action_outcome') != 'SUCCESSFUL': continue
            c = a.get('c2_info') or {}; tg = (a.get('action_info') or {}).get('target'); tg = tg.get('host') if isinstance(tg, dict) else tg
            h = IP2H.get(c.get('session_host')) or IP2H.get(str(tg))
            if h: out.append(dict(variant=v, host=h, action=a.get('action_uid') or a.get('action_category'),
                                  w0=(pd.Timestamp(a['time_start'], tz='UTC') - sh - pd.Timedelta(minutes=1)).tz_localize(None),
                                  w1=(pd.Timestamp(a['time_end'], tz='UTC') - sh + pd.Timedelta(minutes=15)).tz_localize(None)))
    df = pd.DataFrame(out); df.to_pickle(p); return df

def attack_steps(s, rows, am):
    AC = actions(); AC = AC[AC.variant.isin(np.unique(s['variant'][rows]))]; pm = s['label'][rows] == 'malicious'
    P = rows[pm]; al = am[pm]; v, h, t0, t1 = s['variant'][P], s['host'][P], s['t0'][P], s['t1'][P]; mp = dt = 0
    for a in AC.itertuples():
        m = (v == a.variant) & (h == a.host) & (t0 <= np.datetime64(a.w1)) & (t1 >= np.datetime64(a.w0))
        if m.any(): mp += 1; dt += int((m & al).any())
    return dict(n_actions=len(AC), mapped=mp, detected=dt, attack_step_recall=dt / mp if mp else np.nan)

CONF = [f'{t}_{k}' for t in ('main', 'strict') for k in ('TP', 'FP_benign', 'FP_BL', 'FN')]
def conf(lab, am, ast):
    """Confusion counts, precision = TP/(TP + FP benign) and F1 at MAIN and STRICT - same definitions as
    <config>_inner_detail.csv. Reporting only; nothing here feeds selection or thresholds."""
    pos, ben, bl = lab == 'malicious', lab == 'benign', lab == 'BL'; r = {}
    for tag, al in (('main', am), ('strict', ast)):
        tp, fn, fpb, fpl = int(al[pos].sum()), int((~al[pos]).sum()), int(al[ben].sum()), int(al[bl].sum())
        pr = tp / (tp + fpb) if tp + fpb else np.nan; rc = tp / (tp + fn) if tp + fn else np.nan
        r.update({f'{tag}_TP': tp, f'{tag}_FP_benign': fpb, f'{tag}_FP_BL': fpl, f'{tag}_FN': fn, f'{tag}_precision': pr,
                  f'{tag}_F1': 2 * pr * rc / (pr + rc) if pr + rc else np.nan})
    return r

def metrics(s, rows, sc, prob, t, ts, pooled=False):
    lab = s['label'][rows]; pos, ben, bl = lab == 'malicious', lab == 'benign', lab == 'BL'; m = pos | ben
    hb, hbl = expo(s, rows[ben]), expo(s, rows[bl]); am = sc > t; ast = sc > ts; x = prob if pooled else sc
    return dict(n_pos=int(pos.sum()), n_benign=int(ben.sum()), n_bl=int(bl.sum()), benign_exposure_hostdays=hb, bl_exposure_hostdays=hbl,
                recall_main=float(am[pos].mean()) if pos.any() else np.nan, recall_strict=float(ast[pos].mean()) if pos.any() else np.nan,
                fa_per_hd_main=div(am[ben].sum(), hb), fa_per_hd_strict=div(ast[ben].sum(), hb),
                fa_bl_per_hd_main=div(am[bl].sum(), hbl), pr_auc=ap_(pos[m], x[m]), roc_auc=auc_(pos[m], x[m]),
                brier=float(np.mean((prob[m] - pos[m]) ** 2)) if m.any() else np.nan, **conf(lab, am, ast))

def test_frame(cfg, fset, m, outer):
    b = best(cfg, fset, m, outer)
    if b is None: return None
    p = upath(cfg, fset, m, outer, 'refit', b['setting'])
    if not os.path.exists(p): return None
    rows, sc = loadu(p); o = oof(cfg, fset, m, outer, b['setting']); cal = calibrator(cfg, *o)
    return dict(rows=rows, sc=sc, prob=calibrate(cal, sc).astype(np.float64), t=b['thr_main'], ts=b['thr_strict'],
                outer=np.full(len(rows), outer), setting=b['setting'], cal=cal[0], inner=b)

def pool(frames):
    F = {k: np.concatenate([f[k] for f in frames]) for k in ('rows', 'sc', 'prob', 'outer')}
    F['am'] = np.concatenate([f['sc'] > f['t'] for f in frames]); F['ast'] = np.concatenate([f['sc'] > f['ts'] for f in frames]); return F

def pooled_metrics(s, F):
    r = metrics(s, F['rows'], F['am'].astype(float), F['prob'], 0.5, 0.5, pooled=True)   # alerts already thresholded per fold
    r['recall_strict'] = float(F['ast'][s['label'][F['rows']] == 'malicious'].mean()) if r['n_pos'] else np.nan
    ben = s['label'][F['rows']] == 'benign'; r['fa_per_hd_strict'] = div(F['ast'][ben].sum(), r['benign_exposure_hostdays'])
    r.update(conf(s['label'][F['rows']], F['am'], F['ast']))      # pooled counts = sums of the per-fold counts (per-fold thresholds)
    return r

def boot(s, F, key):
    p = os.path.join(RUN, 'report', 'boot', slug(key) + '.json')
    if os.path.exists(p): return json.load(open(p))
    if left() <= 0: return None
    rows = F['rows']; lab = s['label'][rows]; pos, ben, bl = lab == 'malicious', lab == 'benign', lab == 'BL'
    pc = pd.factorize(pd.Series(s['variant'][rows]).astype(str) + '|' + pd.Series(s['fam'][rows]))[0]
    nc = pd.factorize(pd.Series(s['variant'][rows]).astype(str) + '|' + pd.Series(s['host'][rows]))[0]
    pi = np.unique(pc[pos]); ni = np.unique(nc[ben | bl]); pmap = {c: i for i, c in enumerate(pi)}; nmap = {c: i for i, c in enumerate(ni)}
    def agg(mask, cl, mp, v): return np.bincount([mp[c] for c in cl[mask]], weights=v[mask], minlength=len(mp))
    one = np.ones(len(rows)); am, ast = F['am'].astype(float), F['ast'].astype(float)
    P_n, P_m, P_s = agg(pos, pc, pmap, one), agg(pos, pc, pmap, am), agg(pos, pc, pmap, ast)
    B_m, B_s, L_m = agg(ben, nc, nmap, am), agg(ben, nc, nmap, ast), agg(bl, nc, nmap, am)
    xk = pd.DataFrame({'c': nc, 'k': s['xk'][rows]})          # r2.1 exposure per negative cluster
    def ex(mk): e = xk[mk].drop_duplicates(); return e.assign(d=s['xdk'][e.k.values]).groupby(e.c.map(nmap)).d.sum().reindex(range(len(ni)), fill_value=0).values
    B_h, L_h = ex(ben), ex(bl)
    m = pos | ben; o = np.argsort(-F['prob'][m], kind='stable'); yy = pos[m][o]
    ci = np.where(yy, [pmap.get(c, 0) for c in pc[m][o]], [nmap.get(c, 0) for c in nc[m][o]])
    rng = np.random.default_rng(BSEED); R = []
    for _ in range(NBOOT):
        wp = np.bincount(rng.integers(0, len(pi), len(pi)), minlength=len(pi)); wn = np.bincount(rng.integers(0, len(ni), len(ni)), minlength=len(ni))
        w = np.empty(len(yy)); w[yy] = wp[ci[yy]]; w[~yy] = wn[ci[~yy]]; tp = np.cumsum(w * yy); fp = np.cumsum(w * ~yy)
        R.append(dict(recall_main=(wp @ P_m) / max(wp @ P_n, 1), recall_strict=(wp @ P_s) / max(wp @ P_n, 1),
                      fa_per_hd_main=div(wn @ B_m, wn @ B_h), fa_per_hd_strict=div(wn @ B_s, wn @ B_h),
                      fa_bl_per_hd_main=div(wn @ L_m, wn @ L_h),
                      pr_auc=float(np.sum(w * yy * tp / np.maximum(tp + fp, 1e-12)) / max(np.sum(w * yy), 1e-12))))
    R = pd.DataFrame(R); out = {f'{c}_lo': float(R[c].quantile(0.025)) for c in R} | {f'{c}_hi': float(R[c].quantile(0.975)) for c in R}
    out['n_boot'] = NBOOT; os.makedirs(os.path.dirname(p), exist_ok=True); json.dump(out, open(p, 'w'), indent=1); return out

def s2_diag(s):
    from scipy import sparse
    idx = np.where(np.isin(s['label'], ['malicious', 'benign']))[0]; y = s['y'][idx]; G = s['groups']['logo'][idx]
    hr = pd.DatetimeIndex(s['t0'][idx]).hour.values; ho = s['host'][idx]; o = np.zeros(len(idx)); per = {}
    for g in SPLITS['logo']:
        te = G == g; hv = {h: i for i, h in enumerate(sorted(set(ho[~te])))}
        def X(mk):
            r = np.arange(mk.sum()); hc = np.array([hv.get(h, -1) for h in ho[mk]]); k = hc >= 0
            return sparse.csr_matrix((np.ones(len(r) + k.sum()), (np.r_[r, r[k]], np.r_[hr[mk], 24 + hc[k]])), shape=(len(r), 24 + len(hv)))
        M = LogisticRegression(class_weight='balanced', max_iter=2000).fit(X(~te), y[~te]); o[te] = M.predict_proba(X(te))[:, 1]
        per[g] = auc_(y[te] == 1, o[te])
    return dict(roc_auc_pooled=auc_(y == 1, o), per_group=per, n=len(idx))

def shap_summary(sel_by_outer):
    rows = []; ban = v9data.CORE_DROP[KIND]
    for d in sorted(glob.glob(os.path.join(RUN, 'shap', '*__*__*'))):
        fset, m, outer = os.path.basename(d).split('__'); bs = sorted(glob.glob(os.path.join(d, 'b*.npz')))
        if not bs: continue
        Z = [np.load(b, allow_pickle=True) for b in bs]; V = np.abs(np.concatenate([z['shap'] for z in Z]))
        al = np.concatenate([z['alert'] for z in Z]); rw = np.concatenate([z['rows'] for z in Z])
        base = pd.Series([n.split('=')[0] for n in Z[0]['names']]); s = state(False); fam = s['fam'][rw]; mal = s['label'][rw] == 'malicious'
        def mass(mk):
            if not mk.any(): return pd.Series(dtype=float)
            v = pd.Series(V[mk].sum(0), index=base).groupby(level=0).sum(); return v / v.sum()
        allm, det = mass(np.ones(len(rw), bool)), mass(al)
        r = dict(fset=fset, model=m, outer=outer, selected=(fset == 'full' and sel_by_outer.get(outer) == m), n_explained=len(rw),
                 n_alerts=int(al.sum()), dns_mass_on_alerts=float(det[[c for c in det.index if c.startswith('F_act_dns')]].sum()) if len(det) else np.nan,
                 banned_adjacent_mass=float(allm[[c for c in allm.index if c in ban]].sum()),
                 top_overall=json.dumps(allm.sort_values(ascending=False).head(10).round(4).to_dict()))
        for f in sorted(set(fam[mal])): r[f'top_{f}'] = json.dumps(mass(mal & (fam == f)).sort_values(ascending=False).head(5).round(4).to_dict())
        rows.append(r)
    return pd.DataFrame(rows)

def run_report():
    out = os.path.join(RUN, 'report'); os.makedirs(out, exist_ok=True); s = state(False); C = cfgs(); W = {}
    sel = {o: select(o) for o in SPLITS['logo'] + ['ALL']}; selm = {o: (r[0] if r else None) for o, r in sel.items()}
    pd.concat([r[1] for r in sel.values() if r] or [pd.DataFrame()]).to_csv(os.path.join(out, 'selection_main.csv'), index=False)
    inner, test, frames = [], [], {}
    for cfg in C.values():
        if cfg['art'] and not os.path.isdir(os.path.join(RUN, cfg['name'])): continue
        s = state(cfg['art'])
        for outer in SPLITS[cfg['split']]:
            for mm in cfg['models']:
                m = selm.get(outer) if mm == 'SEL' else mm
                if m is None or (mm == 'SEL' and m in cfg['models']): continue
                for fset in fsets_for(cfg, m):
                    for si in range(len(grid(cfg, m))):
                        st = istats(cfg, fset, m, outer, si)
                        if st: inner.append(dict(config=cfg['name'], fset=fset, model=m, outer=outer, **{k: v for k, v in st.items() if k != 'params'}, params=json.dumps(st['params'])))
                    f = test_frame(cfg, fset, m, outer)
                    if f is None: continue
                    r = metrics(s, f['rows'], f['sc'], f['prob'], f['t'], f['ts'])
                    if cfg['lofo']:
                        pm = (s['label'][f['rows']] == 'malicious') & (s['fam'][f['rows']] == cfg['lofo'])
                        r.update(lofo_family=cfg['lofo'], lofo_n=int(pm.sum()), lofo_recall_main=float((f['sc'][pm] > f['t']).mean()) if pm.any() else np.nan)
                    test.append(dict(config=cfg['name'], fset=fset, model=m, outer=outer, scope='fold', setting=f['setting'], calibration=f['cal'],
                                     thr_main=f['t'], **r)); frames.setdefault((cfg['name'], fset, m), []).append(f)
        for (cn, fset, m), fl in list(frames.items()):
            if cn != cfg['name'] or len(fl) < len(SPLITS[cfg['split']]): continue
            F = pool(fl); r = pooled_metrics(s, F)
            if cfg['lofo']:
                pm = (s['label'][F['rows']] == 'malicious') & (s['fam'][F['rows']] == cfg['lofo'])
                r.update(lofo_family=cfg['lofo'], lofo_n=int(pm.sum()), lofo_recall_main=float(F['am'][pm].mean()) if pm.any() else np.nan)
            test.append(dict(config=cn, fset=fset, model=m, outer='pooled', scope='pooled', **r))
            if cn == 'main' or cn.startswith('abl_A7') or cn == 's7_supplied': W[(cn, fset, m)] = F
            if cfg['lofo']: W[(cn, fset, m)] = F
        frames = {k: v for k, v in frames.items() if k[0] == 'main'}
        if cfg['name'] == 'main':
            fs = [f for o in SPLITS['logo'] for f in frames.get(('main', 'full', selm.get(o)), []) if f['outer'][0] == o]
            for f in fs: test.append(dict(config='main', fset='full', model='SELECTED', outer=f['outer'][0], scope='fold',
                                           **metrics(s, f['rows'], f['sc'], f['prob'], f['t'], f['ts'])))
            if len(fs) == 4: W[('main', 'full', 'SELECTED')] = pool(fs); test.append(dict(config='main', fset='full', model='SELECTED', outer='pooled', scope='pooled', **pooled_metrics(s, W[('main', 'full', 'SELECTED')])))
    pd.DataFrame(inner).to_csv(os.path.join(out, 'inner_oof.csv'), index=False)
    T = pd.DataFrame(test)
    for r in T[T.scope == 'pooled'].itertuples():                   # pooled confusion counts must equal the sum over folds
        f = T[(T.scope == 'fold') & (T.config == r.config) & (T.fset == r.fset) & (T.model == r.model)]
        assert (f[CONF].sum().values == np.array([getattr(r, c) for c in CONF])).all(), f'pooled counts != fold sums: {r.config} {r.fset} {r.model}'
    T.to_csv(os.path.join(out, 'test_metrics.csv'), index=False)
    s = state(False); extra = {}
    # S3 FULL vs CORE (test, pooled)
    if len(T):
        mp = T[(T.config == 'main') & (T.scope == 'pooled') & (T.model != 'SELECTED')]
        if len(mp): mp.pivot_table(index='model', columns='fset', values=['recall_main', 'recall_strict', 'pr_auc', 'fa_bl_per_hd_main']).to_csv(os.path.join(out, 's3_full_vs_core.csv'))
    # per-family recall, attack steps, calibration, bootstrap, S5 (main)
    fam, steps, calib, boots, s5 = [], [], [], [], []
    for (cn, fset, m), F in W.items():
        if cn != 'main': continue
        lab = s['label'][F['rows']]; pm = lab == 'malicious'
        for f, g in pd.DataFrame({'fam': s['fam'][F['rows']][pm], 'd': F['am'][pm]}).groupby('fam'):
            fam.append(dict(fset=fset, model=m, family=f, n=len(g), recall_main=g.d.mean()))
        for o in ['pooled'] + SPLITS['logo']:
            k = np.ones(len(F['rows']), bool) if o == 'pooled' else F['outer'] == o
            steps.append(dict(fset=fset, model=m, outer=o, **attack_steps(s, F['rows'][k], F['am'][k])))
            Fk = {x: F[x][k] for x in F}; b = boot(s, Fk, f'main_{fset}_{m}_{o}')
            if b: boots.append(dict(fset=fset, model=m, outer=o, **b))
        try:
            mk = (lab == 'malicious') | (lab == 'benign'); pt, pp = calibration_curve(pm[mk], F['prob'][mk], n_bins=10, strategy='quantile')
            calib += [dict(fset=fset, model=m, bin=i, mean_pred=b, frac_pos=a) for i, (a, b) in enumerate(zip(pt, pp))]
        except Exception as e: calib.append(dict(fset=fset, model=m, error=str(e)))
        if KIND == 'pt':
            band = pd.cut(s['size'][F['rows']], [0, 1, 4, np.inf], labels=['1', '2-4', '5+']); hb = expo(s, F['rows'][lab == 'benign'])
            for bd in ['1', '2-4', '5+']:
                bk = np.asarray(band == bd)
                s5.append(dict(fset=fset, model=m, band=bd, n_pos=int((pm & bk).sum()), recall_main=float(F['am'][pm & bk].mean()) if (pm & bk).any() else np.nan,
                               n_benign=int(((lab == 'benign') & bk).sum()), fa_per_benign_hd_main=div(F['am'][(lab == 'benign') & bk].sum(), hb),
                               n_bl=int(((lab == 'BL') & bk).sum()), bl_alert_rate=float(F['am'][(lab == 'BL') & bk].mean()) if ((lab == 'BL') & bk).any() else np.nan))
    for nm, d in [('family_recall_main.csv', fam), ('attack_steps_main.csv', steps), ('calibration_main.csv', calib),
                  ('bootstrap_ci_main.csv', boots), ('s5_size_bands.csv', s5)]:
        if d: pd.DataFrame(d).to_csv(os.path.join(out, nm), index=False)
    # S2
    p2 = os.path.join(out, 's2_hour_host.json')
    if not os.path.exists(p2): json.dump(s2_diag(s), open(p2, 'w'), indent=1)
    # S7 2x2
    s7 = []
    for key, tag in [(('s7_supplied', 'full', 'LGBM'), 'trained on supplied labels'), (('main', 'full', 'LGBM'), 'trained on evidence labels')]:
        if key in W:
            F = W[key]; lab = s['label'][F['rows']]
            for L in ['malicious', 'BL']: s7.append(dict(model=tag, evaluated_on=L, n=int((lab == L).sum()), alerted=int(F['am'][lab == L].sum()), alert_rate=float(F['am'][lab == L].mean())))
    if s7: pd.DataFrame(s7).to_csv(os.path.join(out, 's7_supplied_2x2.csv'), index=False)
    # S4 ablations (pooled test vs main FULL of the same model)
    if len(T):
        P = T[T.scope == 'pooled']; ref = P[P.config == 'main'].set_index(['model', 'fset'])
        ab = P[P.config.str.startswith('abl_')].copy()
        if len(ab):
            k = list(zip(ab.model, ab.fset)); ab['delta_recall_main'] = ab.recall_main.values - ref.recall_main.reindex(k).values
            ab['delta_pr_auc'] = ab.pr_auc.values - ref.pr_auc.reindex(k).values   # vs main, same model and feature set
            ab.to_csv(os.path.join(out, 's4_ablations.csv'), index=False)
        lf = P[P.config.str.startswith('lofo_')]
        if len(lf): lf.to_csv(os.path.join(out, 's6_lofo.csv'), index=False)
    # S8
    sh = shap_summary(selm)
    if len(sh): sh.to_csv(os.path.join(out, 's8_shap.csv'), index=False)
    rule = demo_rule(); json.dump(rule, open(os.path.join(out, 'demo_rule.json'), 'w'), indent=1, default=str)
    json.dump(dict(plan='P3_PLAN.md r5', demo_rule=rule, notes=NOTES, selected_by_outer=selm, cap=CAP, trees=NT, n_boot=NBOOT,
                   boot_complete=len(boots) == 5 * sum(1 for k in W if k[0] == 'main'), smoke=A.smoke),
              open(os.path.join(out, 'report_meta.json'), 'w'), indent=1, default=str)
    with open(os.path.join(out, 'SHA256.txt'), 'w') as fh:
        for f in sorted(glob.glob(os.path.join(out, '*.*'))):
            if not f.endswith('SHA256.txt'): fh.write(f'{hashlib.sha256(open(f, "rb").read()).hexdigest()}  {os.path.basename(f)}\n')
    log('REPORT written:', ', '.join(sorted(os.listdir(out))), '| bootstrap', 'complete' if len(boots) == 5 * sum(1 for k in W if k[0] == 'main') else 'INCOMPLETE - rerun report')

# ---------------------------------------------------------------- stage: inner (r6.5b, validation only)
def run_inner():
    """Inner pooled-OOF summary per outer fold from inner-fold files only (loadu refuses any other file in this stage)."""
    names = sorted(ONLY) if ONLY else ['run2']; out = []
    for n in names:
        cfg = cfgs()[n]
        for m in cfg['models']:
            for outer in outers(cfg):
                r = dict(config=n, model=m, outer=outer)
                for fset in fsets_for(cfg, m):
                    b = best(cfg, fset, m, outer)
                    if b is None: r[f'{fset}_status'] = 'incomplete'; continue
                    r.update({f'{fset}_{k}': b[k] for k in ('recall_main', 'recall_strict', 'fa_bl_per_hd', 'pr_auc')})
                    r[f'{fset}_chosen'] = json.dumps(b['params'])
                f, c, a = (r.get(f'{x}_recall_main') for x in ('full', 'core', 'core_a8'))
                r['core_over_full'] = c / f if f and c is not None else np.nan          # section 8 (i): >= 0.7
                r['a8_over_core'] = a / c if c and a is not None else np.nan            # r4.2: >= 0.9
                r['eligible_core'] = bool(c is not None and f is not None and c >= 0.7 * f)
                r['eligible_bl'] = bool(r.get('full_fa_bl_per_hd', np.inf) <= 2 * MAIN)
                out.append(r)
    T = pd.DataFrame(out); d = os.path.join(RUN, 'inner_summary'); os.makedirs(d, exist_ok=True)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 50)
    # ---- detail: confusion counts, precision/F1 at MAIN and STRICT, benign FA per host-day, ROC-AUC (inner OOF only)
    DT = []
    for n in names:
        cfg = cfgs()[n]
        for m in cfg['models']:
            for outer in outers(cfg):
                for fset in fsets_for(cfg, m):
                    b = best(cfg, fset, m, outer)
                    if b is None: continue
                    rows, sc = oof(cfg, fset, m, outer, b['setting']); s = state(cfg['art'])
                    pos, neg = posneg(s, cfg, rows); bl = s['label'][rows] == 'BL'; hd = expo(s, rows[neg]); mk = pos | neg
                    r = dict(config=n, model=m, outer=outer, fset=fset, chosen=json.dumps(b['params']), n_pos=int(pos.sum()),
                             n_benign=int(neg.sum()), n_bl=int(bl.sum()), benign_exposure_hostdays=hd, bl_exposure_hostdays=expo(s, rows[bl]))
                    for tag, t in (('main', b['thr_main']), ('strict', b['thr_strict'])):
                        al = sc > t; tp, fn = int(al[pos].sum()), int((~al[pos]).sum()); fpb, fpl = int(al[neg].sum()), int(al[bl].sum())
                        pr = tp / (tp + fpb) if tp + fpb else np.nan; rc = tp / (tp + fn) if tp + fn else np.nan
                        r.update({f'{tag}_TP': tp, f'{tag}_FP_benign': fpb, f'{tag}_FP_BL': fpl, f'{tag}_FN': fn, f'{tag}_recall': rc,
                                  f'{tag}_precision': pr, f'{tag}_F1': 2 * pr * rc / (pr + rc) if pr + rc else np.nan,
                                  f'{tag}_fa_benign_per_hd': div(fpb, hd), f'{tag}_fa_bl_per_hd': div(fpl, r['bl_exposure_hostdays'])})
                    r.update(pr_auc=b['pr_auc'], roc_auc=auc_(pos[mk], sc[mk]))
                    assert abs(r['main_recall'] - b['recall_main']) < 1e-12 and abs(r['strict_recall'] - b['recall_strict']) < 1e-12
                    assert np.isclose(r['main_fa_bl_per_hd'], b['fa_bl_per_hd'], equal_nan=True)
                    DT.append(r)
    DT = pd.DataFrame(DT)
    # ---- cross-check against the summary file written by the previous inner run (read before it is rewritten)
    prev = os.path.join(d, f'{"_".join(names)}_inner.csv')
    if os.path.exists(prev):
        P = pd.read_csv(prev); bad = []
        for r in DT.itertuples():
            c = P[(P.config == r.config) & (P.model == r.model) & (P.outer == r.outer)]
            v = c[f'{r.fset}_recall_main'].iloc[0] if len(c) and f'{r.fset}_recall_main' in c else np.nan
            if not np.isclose(v, r.main_recall, rtol=0, atol=1e-12): bad.append((r.outer, r.fset, v, r.main_recall))
        log(f'cross-check vs existing {os.path.basename(prev)}: {len(DT) - len(bad)}/{len(DT)} recall values equal' + (f'; MISMATCH {bad}' if bad else ''))
        assert not bad, 'inner recall differs from the existing summary'
    else: log(f'cross-check skipped: {os.path.basename(prev)} not found')
    T.to_csv(prev, index=False); DT.to_csv(os.path.join(d, f'{"_".join(names)}_inner_detail.csv'), index=False)
    print(T.round(4).to_string(index=False)); print()
    show = ['outer', 'fset', 'chosen', 'n_pos'] + [f'{t}_{k}' for t in ('main', 'strict') for k in ('TP', 'FP_benign', 'FP_BL', 'FN', 'precision', 'F1', 'fa_benign_per_hd', 'fa_bl_per_hd')] + ['pr_auc', 'roc_auc']
    print(DT[show].round(4).to_string(index=False)); log('INNER summary + detail written (validation only; no refit/test file opened)')

if __name__ == '__main__':
    if A.stage in ('fit', 'status'):
        if A.stage == 'status': A.budget = -1
        run_fit()
    elif A.stage == 'shap': run_shap()
    elif A.stage == 'demo': run_demo()
    elif A.stage == 'inner': run_inner()
    else: run_report()
