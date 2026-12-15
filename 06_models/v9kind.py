"""P3 r7.1 + r7.1a generalised rarity: kind key per PT process = pclass(image) | family | parent token, where family is
the features_v9.FAM key containing the image basename (else 'other') and the parent token (r7.1a) is rclass(parent) ONLY
if the parent process is inside the same session, else the fixed token '<root>' (always the case for the root process,
so F_rootparent / the root's parent image cannot enter the kind key). pclass, rclass, base and FAM are taken from
05_features/features_v9.py after its SHA-256 is checked against P3_SHA256.txt (only those definitions are compiled,
because importing features_v9.py runs the Phase 2 pipeline). Kind rarity is computed exactly like the existing rarity:
v9data._lso_max (fold-wise, leave-self-out, counts from TRAINING-BENIGN rows only) -> F_rare_kind_max, F_n_novel_kinds.
  python3 v9kind.py build <variant>   -> cache/pt_kindproc_v<v>.pkl (one row per session process: part, host, sid, pclass, family, rclass)
  python3 v9kind.py check             -> alignment with Phase 2 (F_rootparent, family counts)"""
import os, sys, re, ast, glob, json, hashlib, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import v9data
FV9 = os.path.join(H, '..', '05_features', 'features_v9.py'); CACHE = v9data.CACHE; KCOLS = ['F_rare_kind_max', 'F_n_novel_kinds']
KIND_RULES = 'r7.1a'; ROOT_TOKEN = '<root>'
def frozen_sha(name='../05_features/features_v9.py'):
    for l in open(os.path.join(H, 'P3_SHA256.txt')):
        p = l.split()
        if len(p) == 2 and p[1] == name: return p[0]
    raise RuntimeError(f'{name} not in P3_SHA256.txt')
def fv9():
    h = hashlib.sha256(open(FV9, 'rb').read()).hexdigest()
    if h != frozen_sha(): raise RuntimeError(f'features_v9.py SHA-256 {h} != frozen {frozen_sha()}')
    want = {'base', 'pclass', 'rclass', 'FAM', 'SVCHOST', 'OFFICE'}; keep = []
    for n in ast.parse(open(FV9).read()).body:
        if isinstance(n, ast.FunctionDef) and n.name in want: keep.append(n)
        elif isinstance(n, ast.Assign):
            names = {t.id for t in n.targets if isinstance(t, ast.Name)}
            if names & want: keep.append(n)
    ns = {'re': re}; eval(compile(ast.Module(body=keep, type_ignores=[]), FV9, 'exec'), ns)
    assert want <= set(ns), f'features_v9.py layout changed: missing {want - set(ns)}'
    return ns
def family(img, FAM):
    for k, s in FAM.items():
        if img in s: return k
    return 'other'
def build(v):
    F = fv9(); TAB = os.path.join(H, '..', '03_tables'); LAB = os.path.join(H, '..', '04_labels', 'out')
    rd = lambda p, n: pd.read_csv(os.path.join(TAB, f'v{v}', p, n), dtype=str, keep_default_na=False)
    pt = pd.read_csv(f'{LAB}/v{v}/pt_sessions.csv.gz', dtype=str, keep_default_na=False)
    P = pd.concat([rd(x, 'proc.csv.gz').query("src == 'S1'").drop_duplicates(['host', 'ts', 'guid', 'image', 'cmd']).assign(part=x) for x in ('benign', 'attack')])
    m = pt[['part', 'host', 'sid', 'guids']].assign(guid=pt.guids.str.split(' ')).explode('guid').drop(columns='guids')
    P = P.merge(m, on=['part', 'host', 'guid'], how='inner').drop_duplicates(['part', 'host', 'guid'])          # as features_v9
    allg = set(P.guid); P['t'] = pd.to_datetime(P.ts, utc=True, format='ISO8601'); P = P.sort_values('t')
    sess = set(zip(P.part, P.host, P.sid, P.guid)); pin = np.array([(a, b, c, g) in sess for a, b, c, g in zip(P.part, P.host, P.sid, P.pguid)])
    raw = np.array([F['rclass'](p, o) for p, o in zip(P.pimage, P.pguid.isin(allg))], dtype=object)
    K = pd.DataFrame({'variant': v, 'part': P.part.values, 'host': P.host.values, 'sid': P.sid.values, 't': P.t.values,
                      'pclass': P.image.map(F['pclass']).values, 'family': P.image.map(F['base']).map(lambda b: family(b, F['FAM'])).values,
                      'rclass_raw': raw, 'pin_session': pin, 'rclass': np.where(pin, raw, ROOT_TOKEN), 'rules': KIND_RULES})
    K.to_pickle(os.path.join(CACHE, f'pt_kindproc_v{v}.pkl'))
    print(v, 'processes', len(K), '| parent outside session', int((~pin).sum()), '| distinct kinds', (K.pclass + '|' + K.family + '|' + K.rclass).nunique(), flush=True)
def proc_table(art=False):
    """Process table aligned to load('pt') rows: row, pclass, family, rclass (sessions outside the data version dropped)."""
    fs = sorted(glob.glob(os.path.join(CACHE, 'pt_kindproc_v*.pkl'))); assert len(fs) == 8, 'run v9kind.py build for all 8 variants'
    K = pd.concat([pd.read_pickle(f) for f in fs], ignore_index=True).astype({'sid': str})
    assert 'rules' in K and (K.rules == KIND_RULES).all(), f'kind caches not built with {KIND_RULES}: rerun v9kind.py build'
    D = v9data.load('pt', art); Kd = D[['variant', 'part', 'host', 'sid']].astype({'sid': str}).reset_index(drop=True).assign(row=np.arange(len(D)))
    K = K.merge(Kd, on=['variant', 'part', 'host', 'sid'], how='inner'); assert K.row.nunique() == len(D), 'every session must have processes'
    return K[['row', 't', 'pclass', 'family', 'rclass', 'rclass_raw', 'pin_session']]      # rclass = amended parent token (r7.1a)
def kind_tokens(K):
    """(row, tid) token table and vocabulary from a process table; the parent part is the amended token (r7.1a)."""
    key = K.pclass + '|' + K.family + '|' + K.rclass; codes, uniq = pd.factorize(key)
    return pd.DataFrame({'row': K.row.values, 'tid': codes}).drop_duplicates().sort_values(['row', 'tid']).reset_index(drop=True), np.asarray(uniq, dtype=object)
def ensure_kind(art=False):
    sfx = '_art' if art else ''; p = os.path.join(CACHE, f'pt{sfx}_TOK_kinds.pkl'); mp = p[:-4] + '_meta.json'
    if os.path.exists(p) and os.path.exists(p[:-4] + '_vocab.pkl') and os.path.exists(mp) and json.load(open(mp)).get('rules') == KIND_RULES: return
    K = proc_table(art); ex, uniq = kind_tokens(K); ex.to_pickle(p); pd.Series(uniq).to_pickle(p[:-4] + '_vocab.pkl')
    json.dump({'rules': KIND_RULES, 'distinct_kinds': len(uniq), 'token_rows': len(ex)}, open(mp, 'w'))
def load_kind(art=False):
    ensure_kind(art); sfx = '_art' if art else ''
    return pd.read_pickle(os.path.join(CACHE, f'pt{sfx}_TOK_kinds.pkl')), pd.read_pickle(os.path.join(CACHE, f'pt{sfx}_TOK_kinds_vocab.pkl')).values
def kind_rarity(n, train_benign, art=False, ex=None):
    """F_rare_kind_max, F_n_novel_kinds - same computation as v9data rarity (v9data._lso_max, leave-self-out)."""
    ex = load_kind(art)[0] if ex is None else ex
    r, nov = v9data._lso_max(ex, np.asarray(train_benign, bool), n)
    return pd.DataFrame({'F_rare_kind_max': r, 'F_n_novel_kinds': nov})
def check():
    """Alignment: root process rclass must reproduce Phase 2 F_rootparent; per-session family counts F_n_<family>."""
    D = v9data.load('pt'); K = proc_table(False).sort_values(['row', 't'], kind='stable')
    root = K.groupby('row').rclass_raw.first().reindex(range(len(D))).values       # raw parent class of the root process
    ok_root = (root == D.F_rootparent.astype(str).values).mean()
    out = {'rootparent_match_raw': float(ok_root), 'root_parent_inside_session': int(K.groupby('row').pin_session.first().sum()),
           'kind_key_uses_root_parent': bool((K.groupby('row').rclass.first() != ROOT_TOKEN).any())}
    for f in ('shell', 'discovery', 'syschange', 'proxyexec'):
        c = f'F_n_{f}'
        if c in D: out[c] = float((K[K.family == f].groupby('row').size().reindex(range(len(D)), fill_value=0).values == D[c].values).mean())
    print('alignment with Phase 2 (share of sessions equal):', out); return out
if __name__ == '__main__':
    if sys.argv[1] == 'build': build(int(sys.argv[2]))
    elif sys.argv[1] == 'check': check()
