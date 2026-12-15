"""Shared data layer for Phase 3 (P3_PLAN.md r0-r3). Loads one session type, removes artefacts (main analysis), keeps
malicious / benign / BL, builds meta, and computes fold-wise LEAVE-SELF-OUT rarity/novelty from training benign only.
r3.1: LS/FB novelty has two keys - FULL (acct|src|role|ltype|authpkg, r0) and CORE (acct|role|ltype|authpkg, no source).
r3.2: token vocabularies are kept so training-benign count tables can be exported by string for the demo bundle.
r4.1/r4a: PT masked-template tokens (A8) from masked_v9.py, aligned to the session rows (rare='masked'); caches carry the
v9mask.RULES tag so tokens built under older masking rules are never used."""
import os, glob, numpy as np, pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); FEAT=os.path.join(H,'..','05_features','out'); CACHE=os.path.join(H,'cache')
G={2:'A',4:'B',5:'B',6:'B',7:'C',8:'C',9:'C',10:'D'}
CORE_DROP={'pt':['F_rootparent'],'ls':['F_src'],'fb':['F_src']}
NOVKEY={'full':['F_acct','F_src','role','F_ltype','F_authpkg'],'core':['F_acct','role','F_ltype','F_authpkg']}   # r3.1
TOKCOLS=(('TOK_images',' '),('TOK_templates','\t'))
import sys as _s; _s.path.insert(0,H); from v9mask import RULES as MASK_RULES
# what each fold-wise feature is computed from (used by the r3.1 CORE assertion)
DERIVED={'pt':{'F_rare_image_max':['TOK_images'],'F_rare_template_max':['TOK_templates'],'F_n_novel_templates':['TOK_templates']},
         'ls':{'F_novelty':None},'fb':{'F_novelty':None}}
assert not set(NOVKEY['core']) & {c for v in CORE_DROP.values() for c in v}, 'r3.1: CORE novelty key must not use F_src'
def sources(kind, col, fset):
    if col in DERIVED[kind]: return NOVKEY[fset] if DERIVED[kind][col] is None else DERIVED[kind][col]
    return [col]
def _read(kind, keep_artefacts):
    fs=sorted(glob.glob(os.path.join(FEAT,'v*',f'{kind}.csv.gz')))
    D=pd.concat([pd.read_csv(f,low_memory=False).drop(columns=['TOK_cmd_concat'],errors='ignore').assign(_v=int(os.path.basename(os.path.dirname(f))[1:])) for f in fs],ignore_index=True)
    if 'variant' not in D: D['variant']=D._v      # fb.csv.gz has no variant column (fix 1 Nov 2026)
    D=D.drop(columns=['_v'])
    if 'is_artefact' in D and not keep_artefacts: D=D[D.is_artefact!=1]
    D=D[D.label.isin(['malicious','benign','BL'])].copy()
    D['grp']=D.variant.map(G); D['y']=(D.label=='malicious').astype(np.int8)
    D['date']=pd.to_datetime(D.start,utc=True,format='ISO8601').dt.date.astype(str)
    return D.sort_values(['variant','part','host','start']).reset_index(drop=True)
def _sfx(a): return '_art' if a else ''
def _write_tokens(kind, D, sfx):
    for col,sep in TOKCOLS:
        e=D[col].fillna('').str.split(sep).explode(); codes,uniq=pd.factorize(e)
        ex=pd.DataFrame({'row':e.index.values,'tid':codes}).drop_duplicates()
        p=os.path.join(CACHE,f'{kind}{sfx}_{col}.pkl')
        if os.path.exists(p):                       # vocabulary added later (r3.2): codes must equal the cached ones
            old=pd.read_pickle(p); assert len(old)==len(ex) and (old.row.values==ex.row.values).all() and (old.tid.values==ex.tid.values).all(), f'{p} does not reproduce'
        else: ex.to_pickle(p)
        pd.Series(np.asarray(uniq,dtype=object)).to_pickle(os.path.join(CACHE,f'{kind}{sfx}_{col}_vocab.pkl'))
def _write_novkeys(kind, D, sfx):
    for fset in ('full','core'):
        key=D[NOVKEY[fset]].astype(str).agg('|'.join,axis=1); codes,uniq=pd.factorize(key)
        nm=f'{kind}{sfx}_novkey{"" if fset=="full" else "_core"}'
        p=os.path.join(CACHE,nm+'.pkl'); ex=pd.DataFrame({'row':np.arange(len(D)),'tid':codes})
        if os.path.exists(p): old=pd.read_pickle(p); assert (old.tid.values==ex.tid.values).all(), f'{p} does not reproduce'
        else: ex.to_pickle(p)
        pd.Series(np.asarray(uniq,dtype=object)).to_pickle(os.path.join(CACHE,nm+'_vocab.pkl'))
def ensure(kind, keep_artefacts=False):
    """Create any missing token/key caches (vocabularies, CORE novelty key) without changing existing ones."""
    sfx=_sfx(keep_artefacts)
    need=[f'{kind}{sfx}_{c}_vocab.pkl' for c,_ in TOKCOLS] if kind=='pt' else [f'{kind}{sfx}_novkey_core.pkl',f'{kind}{sfx}_novkey_vocab.pkl',f'{kind}{sfx}_novkey_core_vocab.pkl']
    if all(os.path.exists(os.path.join(CACHE,n)) for n in need): return
    D=load(kind, keep_artefacts)
    if kind=='pt':
        R=_read(kind, keep_artefacts); assert len(R)==len(D) and (R.sid.astype(str).values==D.sid.astype(str).values).all() and (R.host.values==D.host.values).all(), 'row order changed'
        _write_tokens(kind, R, sfx)
    else: _write_novkeys(kind, D, sfx)
def ensure_masked(keep_artefacts=False):
    """r4.1/r4a: cache/pt{sfx}_TOK_mtemplates_<RULES>(.pkl, _vocab.pkl) from cache/pt_mtok_<RULES>_v*.pkl (masked_v9.py), row-aligned to load('pt')."""
    sfx=_sfx(keep_artefacts); p=os.path.join(CACHE,f'pt{sfx}_TOK_mtemplates_{MASK_RULES}.pkl')
    if os.path.exists(p) and os.path.exists(p[:-4]+'_vocab.pkl'): return
    fs=sorted(glob.glob(os.path.join(CACHE,f'pt_mtok_{MASK_RULES}_v*.pkl'))); assert len(fs)==8, 'run masked_v9.py for all 8 variants first'
    M=pd.concat([pd.read_pickle(f) for f in fs],ignore_index=True).astype({'sid':str})
    D=load('pt',keep_artefacts); K=D[['variant','part','host','sid']].astype({'sid':str})
    T=K.merge(M,on=['variant','part','host','sid'],how='left'); assert len(T)==len(D) and T.TOK_mtemplates.notna().all(), 'masked tokens missing for some sessions'
    e=T.TOK_mtemplates.str.split('\t').explode(); codes,uniq=pd.factorize(e)
    pd.DataFrame({'row':e.index.values,'tid':codes}).drop_duplicates().to_pickle(p)
    pd.Series(np.asarray(uniq,dtype=object)).to_pickle(p[:-4]+'_vocab.pkl')
def load(kind, keep_artefacts=False):
    cp=os.path.join(CACHE,f'{kind}{_sfx(keep_artefacts)}.pkl')
    if os.path.exists(cp): return pd.read_pickle(cp)
    D=_read(kind, keep_artefacts); sfx=_sfx(keep_artefacts)
    if kind=='pt': _write_tokens(kind, D, sfx); D=D.drop(columns=['TOK_images','TOK_templates'])
    else: _write_novkeys(kind, D, sfx)
    D.to_pickle(cp); return D
def _lso_max(ex, train_benign, n):
    """max over a row's tokens of -log1p(count of OTHER training-benign rows containing the token); plus novel count."""
    tb=train_benign[ex.row.values]
    cnt=np.bincount(ex.tid.values[tb], minlength=ex.tid.max()+1)
    c=cnt[ex.tid.values]-tb.astype(int)              # leave-self-out
    r=pd.DataFrame({'row':ex.row.values,'rar':-np.log1p(c),'nov':(c==0).astype(int)})
    g=r.groupby('row').agg(rar=('rar','max'),nov=('nov','sum'))
    out_r=np.zeros(n); out_n=np.zeros(n); out_r[g.index]=g.rar.values; out_n[g.index]=g.nov.values
    return out_r, out_n
def _nk(kind, sfx, fset): return os.path.join(CACHE,f'{kind}{sfx}_novkey{"" if fset=="full" else "_core"}')
def rarity(kind, D, train_benign, art=False, fset='full', rare='main'):
    """Fold-wise features from training benign only (boolean mask over D rows). LS/FB: fset picks the r3.1 key.
    rare='masked' (PT, r4.1): template features from the masked templates; no image rarity."""
    n=len(D); R={}; sfx=_sfx(art)   # token caches are per data version (fix 1 Nov 2026)
    if kind=='pt' and rare=='masked':
        ensure_masked(art); et=pd.read_pickle(os.path.join(CACHE,f'pt{sfx}_TOK_mtemplates_{MASK_RULES}.pkl'))
        R['F_rare_template_max'],R['F_n_novel_templates']=_lso_max(et,train_benign,n)
    elif kind=='pt':
        ei=pd.read_pickle(os.path.join(CACHE,f'pt{sfx}_TOK_images.pkl')); et=pd.read_pickle(os.path.join(CACHE,f'pt{sfx}_TOK_templates.pkl'))
        R['F_rare_image_max'],_=_lso_max(ei,train_benign,n); R['F_rare_template_max'],R['F_n_novel_templates']=_lso_max(et,train_benign,n)
    else:
        ensure(kind, art); ek=pd.read_pickle(_nk(kind,sfx,fset)+'.pkl'); R['F_novelty'],_=_lso_max(ek,train_benign,n)
    return pd.DataFrame(R)
def benign_counts(kind, train_benign, art=False, rare='main'):
    """r3.2: training-benign count tables by token string (count of training-benign sessions containing the token).
    PT: images and templates; LS/FB: CORE novelty key."""
    ensure(kind, art); sfx=_sfx(art); out={}
    if kind=='pt' and rare=='masked': ensure_masked(art); items=[('TOK_mtemplates',os.path.join(CACHE,f'pt{sfx}_TOK_mtemplates_{MASK_RULES}'))]
    elif kind=='pt': items=[(c,os.path.join(CACHE,f'pt{sfx}_{c}')) for c,_ in TOKCOLS]
    else: items=[('novkey_core',_nk(kind,sfx,'core'))]
    for name,base in items:
        ex=pd.read_pickle(base+'.pkl'); voc=pd.read_pickle(base+'_vocab.pkl').values
        cnt=np.bincount(ex.tid.values[train_benign[ex.row.values]], minlength=len(voc))
        out[name]={str(voc[i]):int(cnt[i]) for i in np.nonzero(cnt)[0]}
    return out
def features(kind, D, fset):
    F=[c for c in D.columns if c.startswith('F_')]
    if fset=='core': F=[c for c in F if c not in CORE_DROP[kind]]
    return F
