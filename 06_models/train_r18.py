"""P3 r18 RAW EVENT-LEVEL classifier, stage 1 (config 'run12', PT, Sysmon process-creation events only; INNER folds of
outer A-D only; never refits or tests; a comparison model that cannot replace B). Reuses train_r15 / ... / v9 (frozen).
  python3 train_r18.py build <variant>          new cache cache/pt_events_curdir_v<v>.pkl: E_curdir_pclass = pclass(CurrentDirectory),
                                                aligned to cache/pt_events_v<v>.pkl exactly as events_v9.py aligns its events (asserted)
  python3 train_r18.py fit    [--budget 150] [--smoke]   12 inner units -> runs/pt/run12/RAW__RF__<outer>__in<h>__s0.npz (event scores)
  python3 train_r18.py check  [--smoke]                  r18.5
  python3 train_r18.py status [--smoke]
Units / labels (r18.1): the labelled events of train_v9.events() (tier D/S = 1, B = 0; U / BL / NA excluded from training and
main metrics; BL-tier events scored for the separate same-time test). Session membership only defines the event set.
Features (r18.2, 16, fixed): 15 non-activity M6 columns + E_curdir_pclass. Model (r18.3): RandomForestClassifier with
scikit-learn defaults (random_state=SEED, n_jobs=-1), one setting, all training-benign events of the fit groups (no cap)."""
import os, sys, glob, time, json, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
F16 = ['E_pclass', 'E_il', 'E_acct', 'E_unsigned', 'E_cmd_len', 'E_cmd_entropy', 'E_n_ip_literals', 'E_n_portspec', 'E_flag_enc', 'E_flag_download',
       'E_flag_hidden', 'E_flag_adminshare', 'E_flag_regsave', 'E_flag_firewall', 'E_flag_archive', 'E_curdir_pclass']               # r18.2 (fixed)
M6_NONACT = ['E_pclass', 'E_il', 'E_acct', 'E_unsigned', 'E_cmd_len', 'E_cmd_entropy', 'E_n_ip_literals', 'E_n_portspec', 'E_flag_enc', 'E_flag_download',
             'E_flag_hidden', 'E_flag_adminshare', 'E_flag_regsave', 'E_flag_firewall', 'E_flag_archive']          # M6's columns without the 13 E_act_*
BANNED = {'host', 'user', 'image', 'pimage', 'cmd', 'pcmd', 'guid', 'pguid', 'pid', 'ppid', 'logonid', 'ts', 't', 'variant', 'part', 'sid', 'sess', 'tier',
          'ofn', 'company', 'descr', 'curdir', 'tok_elev', 'mal', 'label', 'fam', 'F_depth', 'F_rootparent', 'F_rare_image_max', 'F_rare_template_max',
          'F_n_novel_templates', 'F_rare_kind_max', 'F_n_novel_kinds'}                                    # identifiers, raw fields, parent, session, tree, rarity, novelty
assert F16 == M6_NONACT + ['E_curdir_pclass'] and len(set(F16)) == 16, 'r18.2: exactly the 15 non-activity M6 columns + E_curdir_pclass'
assert not [c for c in F16 if c.startswith('E_act_') or c in BANNED], 'r18.2: banned column present'
if len(sys.argv) > 1 and sys.argv[1] == 'build':                                                      # standalone: no engine needed
    import v9enc; v = int(sys.argv[2]); TAB = os.path.join(HERE, '..', '03_tables'); LAB = os.path.join(HERE, '..', '04_labels', 'out')
    pclass = v9enc.fv9_objects(expected_sha=[l.split()[0] for l in open(os.path.join(HERE, 'P3_SHA256.txt')) if l.strip().endswith('../05_features/features_v9.py')][-1])['pclass']
    rd = lambda part, n: pd.read_csv(os.path.join(TAB, f'v{v}', part, n), dtype=str, keep_default_na=False)
    pt = pd.read_csv(f'{LAB}/v{v}/pt_sessions.csv.gz', dtype=str, keep_default_na=False); procs = []
    for part in ('benign', 'attack'):                                                                   # events_v9.py, line for line
        p = rd(part, 'proc.csv.gz'); p = p[p.src == 'S1'].drop_duplicates(['host', 'ts', 'guid', 'image', 'cmd']); p['part'] = part; procs.append(p)
    P = pd.concat(procs)
    m = pt[['part', 'host', 'sid', 'guids']].assign(guid=pt.guids.str.split(' ')).explode('guid').drop(columns='guids')
    P = P.merge(m, on=['part', 'host', 'guid'], how='inner').drop_duplicates(['part', 'host', 'guid'])
    tl = pd.read_csv(f'{LAB}/v{v}/proc_labels.csv.gz', dtype=str, keep_default_na=False)[['host', 'guid', 'tier']].drop_duplicates(['host', 'guid'])
    P = P.merge(tl, on=['host', 'guid'], how='left'); P['tier'] = P.tier.fillna('NA')
    C = pd.DataFrame({'variant': v, 'part': P.part.values, 'host': P.host.values, 'sid': P.sid.values, 'tier': P.tier.values, 'E_curdir_pclass': P.curdir.map(pclass).values})
    E = pd.read_pickle(os.path.join(HERE, 'cache', f'pt_events_v{v}.pkl'))                              # alignment proof against the frozen cache
    assert len(E) == len(C) and all((E[k].astype(str).values == C[k].astype(str).values).all() for k in ('variant', 'part', 'host', 'sid', 'tier'))
    assert (E.E_pclass.values == P.image.map(pclass).values).all() and (E.E_cmd_len.values == P.cmd.str.len().values).all(), 'row alignment with pt_events_v<v>.pkl'
    C.to_pickle(os.path.join(HERE, 'cache', f'pt_events_curdir_v{v}.pkl'))
    print(v, len(C), 'aligned to pt_events_v%d.pkl (keys, tier, E_pclass, E_cmd_len equal row by row)' % v, C.E_curdir_pclass.value_counts().to_dict(), flush=True); sys.exit(0)
a18 = argparse.ArgumentParser(); a18.add_argument('mode', choices=['fit', 'check', 'status']); a18.add_argument('--budget', type=float, default=150); a18.add_argument('--smoke', action='store_true')
R18 = globals().get('R18') or a18.parse_args()
R15 = argparse.Namespace(mode='status', budget=R18.budget, smoke=R18.smoke); R15_IMPORT = True
__file__ = os.path.join(HERE, 'train_r15.py'); exec(open(os.path.join(HERE, 'train_r15.py')).read())    # frozen chain; inner-only guard
RUN12 = dict(RUN3, name='run12', fsets=['RAW'], grid={'RF': [{}]})
def ev18(s):
    """train_v9.events() step by step, keeping the tier and adding E_curdir_pclass; asserted identical to the frozen events()."""
    if s.get('ev18') is None:
        fe = sorted(glob.glob(os.path.join(v9data.CACHE, 'pt_events_v*.pkl'))); fc = [f.replace('pt_events_v', 'pt_events_curdir_v') for f in fe]
        assert all(os.path.exists(f) for f in fc), 'run: python3 train_r18.py build <variant> for all 8 variants'
        E = pd.concat([pd.read_pickle(f) for f in fe], ignore_index=True); Cc = pd.concat([pd.read_pickle(f) for f in fc], ignore_index=True)
        assert len(E) == 1181290 and all((E[k].astype(str).values == Cc[k].astype(str).values).all() for k in ('variant', 'part', 'host', 'sid', 'tier'))
        E['E_curdir_pclass'] = Cc.E_curdir_pclass.values
        K = s['keys'].assign(sess=np.arange(s['n'], dtype=np.int32)); E = E.astype({'sid': str}).merge(K, on=['variant', 'part', 'host', 'sid'], how='inner')
        ye = np.where(E.tier.isin(['D', 'S']), 1, np.where(E.tier == 'B', 0, -1)).astype(np.int8); fz = events(s)
        assert np.array_equal(E.sess.values, fz['sess']) and np.array_equal(ye, fz['y']), 'r18 event rows must equal train_v9.events()'
        assert all(np.array_equal(E[c].values, fz['X'][c].values) for c in F16 if c != 'E_curdir_pclass'), '15 shared columns must equal M6 columns'
        X = E[F16].reset_index(drop=True); assert list(X.columns) == F16
        s['ev18'] = dict(sess=E.sess.values, y=ye, tier=E.tier.values, X=X, cats=[c for c in F16 if X[c].dtype == object])
    return s['ev18']
def fit_raw(fit_g, pred_g, keep=False):
    s = state(False); e = ev18(s); Ge = s['groups']['logo'][e['sess']]; fitm = np.isin(Ge, list(fit_g))
    pos = np.where(fitm & (e['y'] == 1))[0]; neg = np.where(fitm & (e['y'] == 0))[0]; fi = np.concatenate([pos, neg]); assert np.isin(Ge[fi], list(fit_g)).all()
    Xf = e['X'].iloc[fi].reset_index(drop=True); enc = Enc(Xf, e['cats'], 'RF'); Zf = enc.tf(Xf)
    M = make_default(); M.fit(Zf, np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)); del Xf, Zf
    pe = np.where(np.isin(Ge, list(pred_g)))[0]                                                        # every event of the validation group (labelled + grey)
    sc = np.concatenate([score(M, 'RF', enc.tf(e['X'].iloc[pe[a:a + 200_000]].reset_index(drop=True))) for a in range(0, len(pe), 200_000)])
    return (pe.astype(np.int64), sc) + (((M, enc),) if keep else ())
def units18():
    for o in SPLITS['logo']:
        for h in inner_groups(RUN12, o): yield o, h
if globals().get('R18_IMPORT'): pass
elif R18.mode in ('fit', 'status'):
    n = dict(done=0, fitted=0, todo=0)
    for o, h in units18():
        p = upath(RUN12, 'RAW', 'RF', o, f'in{h}', 0)
        if os.path.exists(p): n['done'] += 1; continue
        if R18.mode == 'status' or left() <= 0: n['todo'] += 1; continue
        fg = [g for g in inner_groups(RUN12, o) if g != h]; assert o not in fg and h not in fg; t = time.time()
        r, sc = fit_raw(fg, [h])
        save(p, r, sc, cfg='run12', fset='RAW', model='RF', outer=o, stage='inner', unit='event (row index into train_v9.events())', setting='sklearn defaults',
             fit=fg, pred=[h], cols=F16, trees=10 if R18.smoke else 100, secs=round(time.time() - t, 1))
        n['done'] += 1; n['fitted'] += 1; log(f'run12 RAW outer={o} in{h} ({time.time()-t:.0f}s)')
    log('RUN12', json.dumps(n), 'ALL INNER UNITS DONE' if n['todo'] == 0 else 'rerun to continue')
elif R18.mode == 'check':
    s = state(False); e = ev18(s); Ge = s['groups']['logo'][e['sess']]; res = {}
    R16REF = os.path.join(os.path.expanduser('~'), 'v9_smoke', 'review_r16', 'refit') if R18.smoke else os.path.join(HERE, 'review', 'r16', 'refit')
    res['features'] = F16; res['n_features'] = len(F16); res['banned_present'] = [c for c in F16 if c.startswith('E_act_') or c in BANNED]
    res['events_main_data'] = int(len(e['sess'])); res['labelled_events'] = int((e['y'] >= 0).sum()); res['tier_counts'] = pd.Series(e['tier']).value_counts().to_dict()
    same, n, leak, uok = True, 0, 0, []
    for o, h in units18():
        fg = [g for g in inner_groups(RUN12, o) if g != h]; fitm = np.isin(Ge, fg) & (e['y'] >= 0); leak += int(np.isin(Ge[fitm], [o, h]).sum())
        z = np.load(os.path.join(R16REF, f'M6RFD__{o}__in{h}.npz')); r16lab = z['ev_idx'][e['y'][z['ev_idx']] >= 0]                  # r16c's labelled events of fold h
        u = upath(RUN12, 'RAW', 'RF', o, f'in{h}', 0)
        if os.path.exists(u):
            r, _ = loadu(u); mylab = r[e['y'][r] >= 0]; same &= bool(np.array_equal(np.sort(mylab), np.sort(r16lab))); n += 1
            mt = json.loads(str(np.load(u)['meta'])); uok.append(mt['cols'] == F16 and o not in mt['fit'] and h not in mt['fit'] and mt['pred'] == [h])
    res['labelled_event_rows_identical_to_r16c'] = f'{n} units, all equal: {same}'; res['validation_or_test_events_in_fits'] = leak; res['stored_units_ok'] = f'{sum(uok)}/{len(uok)}'
    for k_, v in res.items(): print(k_, ':', v)
    os.makedirs(os.path.join(RUN, 'run12'), exist_ok=True); json.dump(res, open(os.path.join(RUN, 'run12', 'run12_check.json'), 'w'), indent=1, default=str)
    assert not res['banned_present'] and same and n == 12 and leak == 0 and all(uok) and len(uok) == 12, 'r18 check FAILED'
    log('RUN12 CHECK PASSED')
