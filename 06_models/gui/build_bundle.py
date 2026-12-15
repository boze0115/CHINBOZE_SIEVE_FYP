"""P3 D2.2 - demo model bundle (demonstration only, Reporting decision 3a / D2; no model, feature, setting, threshold or calibrator
changes). Builds ONE frozen outer-fold model pair for the GUI, which only loads the bundle (no fitting there).
  python3 gui/build_bundle.py                          full build -> gui/bundle/demo_bundle_<fold>.joblib + bundle_manifest.json
  python3 gui/build_bundle.py --smoke-outer C           code test: fits fold C instead of the D1.3 choice (the choice is still
                                                        computed and logged); bundle written to ~/v9_smoke/gui_bundle/ (never gui/bundle)
D1.3 / D2.2 fold choice, from counts only (no score is read): the outer fold whose fit groups contain the most LABELLED training
sessions (malicious + benign with a training label, engine ytr['evidence'] >= 0); ties -> first fold in SPLITS order. Logged.
Refit with the frozen paths exactly as review/r26b_shap.py / review/r27b_pointing.py (not edited, not run): B =
train_r13.fit_algo(GRID['RF'][bset(o)], other 3 groups, [o], algo='RF'); M6-RF-default = train_r15.fit_events({}, other 3 groups,
[o], default=True). The chain's SEED (train_v9.py, RF random_state) is asserted to be 42 before any fit; every module-level name
defined here starts with GUI_ / gui_ (r26.7). Gate: the refits reproduce that fold's T1 held-out scores in review/t1/t1_sessions.csv
(B|score, M6-RF-default MAX|score) to <= 1e-12 with rows equal, else STOP (nothing is written). From review/t1 only that file is read.
Bundle: both models + encoders + column lists; that fold's frozen W080 thresholds and isotonic / Platt calibrators exactly as stored
in runs/pt/t1/frozen_thresholds.json; the fold's training-benign token counts (v9data.benign_counts, the novelty base, D1.4);
fold choice and counts; gate result; package versions; SHA-256 of every input file. Every file opened -> <out>/files_opened.txt."""
import os, sys, json, time, hashlib, argparse, platform, numpy as np, pandas as pd
GUI_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, GUI_DIR)
gui_ap = argparse.ArgumentParser(); gui_ap.add_argument('--smoke-outer', default=None); GUI_ARGS = gui_ap.parse_args()
R23 = argparse.Namespace(mode='status', budget=1, smoke=False); R23_IMPORT = True                                # real-size models (the gate needs T1's scores)
gui_argv = sys.argv; sys.argv = ['train_r23.py', 'status']; __file__ = os.path.join(GUI_DIR, 'train_r23.py'); exec(open(os.path.join(GUI_DIR, 'train_r23.py')).read()); sys.argv = gui_argv
assert SEED == 42, 'r26.7 / D2.2: the frozen chain SEED (RF random_state) must be 42 before any fit'
import joblib, sklearn, scipy, shap, matplotlib
GUI_SMOKE = GUI_ARGS.smoke_outer is not None
GUI_OUT = os.path.join(os.path.expanduser('~'), 'v9_smoke', 'gui_bundle') if GUI_SMOKE else os.path.join(GUI_DIR, 'gui', 'bundle'); os.makedirs(GUI_OUT, exist_ok=True)
def gui_sha(p): return hashlib.sha256(_o(p, 'rb').read()).hexdigest()
GUI_FZP = os.path.join(RUN, 't1', 'frozen_thresholds.json'); GUI_T1P = os.path.join(GUI_DIR, 'review', 't1', 't1_sessions.csv')
GUI_FZ = json.load(open(GUI_FZP)); GUI_T1S = pd.read_csv(GUI_T1P, usecols=['outer', 'row', 'B|score', 'M6-RF-default MAX|score'])          # logged opens
GUI_S = state(False); GUI_L = GUI_S['label']; GUI_G = GUI_S['groups']['logo']; GUI_YT = GUI_S['ytr']['evidence']; GUI_B50 = cols(RUN3, 'c1')
# ---- D1.3: fold choice from counts only
GUI_COUNTS = {o_: dict(fit_groups=[g for g in SPLITS['logo'] if g != o_], labelled_training_sessions=int((np.isin(GUI_G, [g for g in SPLITS['logo'] if g != o_]) & (GUI_YT >= 0)).sum()),
                       malicious=int((np.isin(GUI_G, [g for g in SPLITS['logo'] if g != o_]) & (GUI_YT == 1)).sum()), benign=int((np.isin(GUI_G, [g for g in SPLITS['logo'] if g != o_]) & (GUI_YT == 0)).sum()))
              for o_ in SPLITS['logo']}
GUI_CHOICE = max(SPLITS['logo'], key=lambda o_: (GUI_COUNTS[o_]['labelled_training_sessions'], -list(SPLITS['logo']).index(o_)))
log(f'D1.3 counts (labelled training sessions in the fit groups): {json.dumps({k: v["labelled_training_sessions"] for k, v in GUI_COUNTS.items()})} -> chosen outer fold {GUI_CHOICE}')
GUI_FOLD = GUI_ARGS.smoke_outer if GUI_SMOKE else GUI_CHOICE
if GUI_SMOKE: log(f'SMOKE: fitting fold {GUI_FOLD} instead of the D1.3 choice {GUI_CHOICE} (code test only)')
# ---- refit (frozen paths) and gate
assert SEED == 42, 'r26.7 / D2.2: the frozen chain SEED must be untouched before the fit'
GUI_FG = [g for g in SPLITS['logo'] if g != GUI_FOLD]; GUI_SB = bset(GUI_FOLD); assert GUI_SB == GUI_FZ['outer'][GUI_FOLD]['B_setting_index'], 'B setting must equal the frozen one'
gui_t = time.time()
GUI_RB, GUI_SBS, (GUI_MB, GUI_ENCB, GUI_CB, GUI_RARB) = fit_algo(GRID['RF'][GUI_SB], GUI_FG, [GUI_FOLD], algo='RF', keep=True); assert list(GUI_CB) == GUI_B50
GUI_RM, GUI_SMS, (GUI_MM, GUI_ENCM) = fit_events({}, GUI_FG, [GUI_FOLD], default=True, keep=True)
gui_t1 = GUI_T1S[GUI_T1S.outer == GUI_FOLD]
GUI_GATE = {k: dict(rows_equal=bool(len(gui_t1) == len(r_) and (gui_t1.row.values == r_).all()), max_abs_diff=float(np.abs(s_ - gui_t1[c_].values).max()) if len(gui_t1) == len(r_) else float('inf'))
            for k, r_, s_, c_ in (('B', GUI_RB, GUI_SBS, 'B|score'), ('M6', GUI_RM, GUI_SMS, 'M6-RF-default MAX|score'))}
GUI_GATE['passed'] = all(v['rows_equal'] and v['max_abs_diff'] <= 1e-12 for v in (GUI_GATE['B'], GUI_GATE['M6'])); GUI_GATE['held_out_sessions'] = int(len(GUI_RB))
log(f'fold {GUI_FOLD}: refits ({time.time()-gui_t:.0f}s); gate {GUI_GATE}')
if not GUI_GATE['passed']: print(f'STOP: fold {GUI_FOLD} refit does not reproduce the T1 held-out scores: {GUI_GATE} (nothing written)'); sys.exit(1)
# ---- training-benign token counts of the fit groups (novelty base; v9data.benign_counts as in v9data.rarity / r27b)
GUI_TB = np.isin(GUI_G, GUI_FG) & (GUI_L == 'benign'); GUI_TOKCOUNTS = v9data.benign_counts('pt', GUI_TB)
assert set(GUI_TOKCOUNTS) >= {'TOK_images', 'TOK_templates'}, 'B novelty base must hold the image and template counts'
GUI_FZO = GUI_FZ['outer'][GUI_FOLD]
GUI_INPUTS = {p_: gui_sha(os.path.join(GUI_DIR, p_)) for p_ in ('train_v9.py', 'v9data.py', 'v9enc.py', 'train_r13.py', 'train_r15.py', 'train_r23.py', 'review/t1/t1_sessions.csv', 'runs/pt/t1/frozen_thresholds.json', 'P3_PLAN.md')}
GUI_BUNDLE = dict(
    kind='P3 D2.2 demo bundle (demonstration only)', fold=GUI_FOLD, fit_groups=GUI_FG, held_out_group=GUI_FOLD, smoke=GUI_SMOKE,
    d13_choice=dict(rule='outer fold whose fit groups hold the most labelled training sessions (counts only); ties -> first in SPLITS order', counts=GUI_COUNTS, chosen=GUI_CHOICE),
    B=dict(model=GUI_MB, encoder=GUI_ENCB, columns=list(GUI_CB), setting=GRID['RF'][GUI_SB], setting_index=GUI_SB, fit_path='train_r13.fit_algo(algo=RF)',
           W080=float(GUI_FZO['B']['W080']), calibrator=GUI_FZO['B']['calibrator']),
    M6=dict(model=GUI_MM, encoder=GUI_ENCM, columns=list(M6COLS), cats=list(events(GUI_S)['cats']), fit_path='train_r15.fit_events(default=True)', session_score='MAX over the session\'s processes',
            W080=float(GUI_FZO['M6RFD_MAX']['W080']), calibrator=GUI_FZO['M6RFD_MAX']['calibrator']),
    novelty_base=dict(source='v9data.benign_counts(pt, training-benign sessions of the fit groups)', n_training_benign_sessions=int(GUI_TB.sum()),
                      token_counts={k: dict(v) for k, v in GUI_TOKCOUNTS.items()}),
    gate=GUI_GATE, chain=dict(SEED=SEED, NT=NT), input_sha256=GUI_INPUTS,
    versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, shap=shap.__version__,
                  matplotlib=matplotlib.__version__, joblib=joblib.__version__), built=time.strftime('%Y-%m-%d %H:%M:%S'))
GUI_BP = os.path.join(GUI_OUT, f'demo_bundle_{GUI_FOLD}.joblib'); gui_tmp = GUI_BP + '.tmp'; joblib.dump(GUI_BUNDLE, gui_tmp, compress=3)
gui_chk = joblib.load(gui_tmp)                                                                              # reload check BEFORE the bundle is put in place
gui_db = float(np.abs(gui_chk['B']['model'].predict_proba(gui_chk['B']['encoder'].tf(frame(GUI_S, gui_chk['B']['columns'], GUI_RB, GUI_RARB)))[:, 1] - GUI_SBS).max())
gui_ev = events(GUI_S); gui_pe = np.where(np.isin(GUI_G[gui_ev['sess']], [GUI_FOLD]))[0]
gui_es = np.concatenate([gui_chk['M6']['model'].predict_proba(gui_chk['M6']['encoder'].tf(gui_ev['X'].iloc[gui_pe[k:k + 200_000]].reset_index(drop=True)))[:, 1] for k in range(0, len(gui_pe), 200_000)])
gui_dm = float(np.abs(pd.Series(gui_es).groupby(gui_ev['sess'][gui_pe]).max().reindex(GUI_RM).values - GUI_SMS).max())
GUI_RELOAD = dict(B_max_abs_diff=gui_db, M6_max_abs_diff=gui_dm, passed=bool(gui_db <= 1e-12 and gui_dm <= 1e-12))
if not GUI_RELOAD['passed']: os.remove(gui_tmp) if os.path.exists(gui_tmp) else None; print(f'STOP: the reloaded bundle does not reproduce the gated scores: {GUI_RELOAD} (no bundle written)'); sys.exit(1)
os.replace(gui_tmp, GUI_BP); GUI_BSHA = gui_sha(GUI_BP)
gui_paths = sorted(set(OPENED)); gui_t1d = os.path.join(GUI_DIR, 'review', 't1') + os.sep; gui_rt1 = os.path.join(RUN, 't1') + os.sep
gui_bad = [p for p in gui_paths if any(k in p.replace(GUI_DIR, '') for k in ('__refit__', os.sep + 'report' + os.sep, 'test.npz'))
           or (p.startswith(gui_t1d) and os.path.basename(p) != 't1_sessions.csv') or (p.startswith(gui_rt1) and os.path.basename(p) != 'frozen_thresholds.json')]
GUI_MANIFEST = {k: v for k, v in GUI_BUNDLE.items() if k not in ('B', 'M6', 'novelty_base')}
GUI_MANIFEST.update(bundle_file=os.path.basename(GUI_BP), bundle_sha256=GUI_BSHA, B={k: v for k, v in GUI_BUNDLE['B'].items() if k not in ('model', 'encoder')},
                    M6={k: v for k, v in GUI_BUNDLE['M6'].items() if k not in ('model', 'encoder')}, novelty_base={k: v for k, v in GUI_BUNDLE['novelty_base'].items() if k != 'token_counts'},
                    novelty_tokens={k: len(v) for k, v in GUI_TOKCOUNTS.items()}, reload_check=GUI_RELOAD, files_opened=len(gui_paths), forbidden=gui_bad)
_o(os.path.join(GUI_OUT, 'bundle_manifest.json'), 'w').write(json.dumps(GUI_MANIFEST, indent=1, default=str)); _o(os.path.join(GUI_OUT, 'files_opened.txt'), 'w').write('\n'.join(gui_paths) + '\n')
if gui_bad: print('STOP: forbidden file opened:', gui_bad); sys.exit(1)
print(f'BUNDLE {GUI_BP}\nSHA-256 {GUI_BSHA}'); log('D2.2 bundle written')
