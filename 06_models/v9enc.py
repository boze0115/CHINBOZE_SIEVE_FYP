"""Fit-rows-only feature encoder shared by train_v9.py and the demo bundle (importable so joblib files load)."""
import numpy as np, pandas as pd

class Enc:
    """Fit-rows-only preprocessing: one-hot vocabulary (LR, RF, IF) or LightGBM categories; LR standardises numerics."""
    def __init__(self, Xf, cats, model):
        self.model = model; self.cats = [c for c in Xf.columns if c in cats]; self.num = [c for c in Xf.columns if c not in cats]
        self.voc = {c: sorted(Xf[c].unique()) for c in self.cats}
        if model == 'LR':
            N = Xf[self.num].fillna(0).to_numpy(np.float64); self.mu = N.mean(0); self.sd = N.std(0); self.sd[self.sd == 0] = 1
    def names(self): return self.num + self.cats if self.model == 'LGBM' else self.num + [f'{c}={v}' for c in self.cats for v in self.voc[c]]
    def tf(self, X):
        if self.model == 'LGBM':
            X = X.copy()
            for c in self.cats: X[c] = pd.Categorical(X[c], categories=self.voc[c])
            return X
        N = X[self.num].fillna(0).to_numpy(np.float32)
        if self.model == 'LR': N = ((N - self.mu) / self.sd).astype(np.float32)
        O = [(X[c].values[:, None] == np.array(self.voc[c], dtype=object)[None, :]).astype(np.float32) for c in self.cats]
        return np.hstack([N] + O)

# ---- r3.2 / r4.3b scoring from a demo bundle alone (the bundle carries no code) ----
import os, re, ast, math, hashlib, importlib
HERE = os.path.dirname(os.path.abspath(__file__)); FV9 = os.path.join(HERE, '..', '05_features', 'features_v9.py')
def sha256(path): return hashlib.sha256(open(path, 'rb').read()).hexdigest()

def fv9_objects(path=FV9, expected_sha=None):
    """template, pclass and FAM from features_v9.py on disk. features_v9.py has no main guard (importing it runs the
    Phase 2 pipeline), so only these definitions (and the IPV4 pattern template uses) are compiled from the file, after
    its SHA-256 is checked against expected_sha. Nothing is taken from the bundle."""
    h = sha256(path)
    if expected_sha is not None and h != expected_sha:
        raise RuntimeError(f'features_v9.py SHA-256 {h} != bundle {expected_sha}: refusing to score')
    tree = ast.parse(open(path).read()); keep = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in ('template', 'pclass'): keep.append(n)
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ('IPV4', 'FAM') for t in n.targets): keep.append(n)
    names = sorted(getattr(n, 'name', None) or n.targets[0].id for n in keep)
    assert names == ['FAM', 'IPV4', 'pclass', 'template'], f'features_v9.py layout changed: {names}'
    ns = {'re': re}; eval(compile(ast.Module(body=keep, type_ignores=[]), path, 'exec'), ns)
    return dict(template=ns['template'], pclass=ns['pclass'], FAM=ns['FAM'])

def fv9_functions(path=FV9, expected_sha=None):
    o = fv9_objects(path, expected_sha); return o['template'], o['pclass']

def check_bundle(bundle, fv_path=FV9):
    """Refuse to score unless every code file the bundle depends on has the hash stored in it."""
    o = fv9_objects(fv_path, bundle['features_v9_sha256'])
    if bundle.get('rarity') == 'masked':
        mp = os.path.join(HERE, 'v9mask.py')
        if sha256(mp) != bundle['v9mask_sha256']: raise RuntimeError('v9mask.py SHA-256 differs from bundle: refusing to score')
        vm = importlib.import_module('v9mask')
        if vm.RULES != bundle.get('mask_rules'): raise RuntimeError(f'v9mask rules {vm.RULES} != bundle {bundle.get("mask_rules")}')
        return lambda c: vm.mask_template(c, o['template'], o['pclass'], o['FAM'])
    return o['template']

def _rar(tokens, counts):
    t = set(tokens); c = [counts.get(x, 0) for x in t]
    return (max(-math.log1p(v) for v in c) if c else 0.0), sum(v == 0 for v in c)

def rarity_features(bundle, images=None, commands=None, row=None, fv_path=FV9):
    """PT: image basenames + raw command lines; LS/FB: a mapping with the CORE novelty-key fields."""
    rc = bundle['ref_counts']
    if bundle['kind'] == 'pt':
        tfun = check_bundle(bundle, fv_path); templates = [tfun(c) for c in commands]
        if bundle.get('rarity') == 'masked':                          # r4.1: image rarity removed
            rt, nn = _rar(templates, rc['TOK_mtemplates']); return {'F_rare_template_max': rt, 'F_n_novel_templates': nn}
        ri, _ = _rar(images, rc['TOK_images']); rt, nn = _rar(templates, rc['TOK_templates'])
        return {'F_rare_image_max': ri, 'F_rare_template_max': rt, 'F_n_novel_templates': nn}
    key = '|'.join(str(row[k]) for k in bundle['novkey'])
    return {'F_novelty': _rar([key], rc['novkey_core'])[0]}

def score_bundle(bundle, X):
    """X: DataFrame with the bundle's columns (session features + rarity features). Returns raw score, probability, alerts."""
    X = X[bundle['columns']]; Z = bundle['encoder'].tf(X); M = bundle['model']
    m = bundle['model_name']                               # r5.1: same unbounded float64 scale as training
    sc = (-M.score_samples(Z) if m == 'IF' else M.decision_function(Z) if m == 'LR' else
          M.predict(Z, raw_score=True) if m in ('LGBM', 'M6') else M.predict_proba(Z)[:, 1]).astype(np.float64)
    cal = bundle['calibrator']; prob = cal[1].predict(sc) if cal[0] == 'isotonic' else cal[1].predict_proba(np.asarray(sc)[:, None])[:, 1]
    return sc, prob, sc > bundle['thr_main'], sc > bundle['thr_strict']
