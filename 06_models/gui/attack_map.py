"""P3 Stage 3b-r12 - versioned MITRE ATT&CK mapping layer (display only).
The frozen indicator rules (gui/explain.py tactics()) emit INTERNAL labels and never change. This module translates them to the
ATT&CK release named in gui/indicator_ref.json ("attack_version", currently Enterprise v20.1) for display: the pre-v19 label
"Defense Evasion" becomes Stealth (TA0005) or Defense Impairment (TA0112) by the matched rule branch (indicator_map); every other
label maps to itself. Severity, tier, priority and queue order are untouched: both successors take explain.SEVERITY['Defense Evasion']
(High) through indicator_ref "display_severity", so the maximum display severity equals explain.severity (equivalence gate).
indicator_ref.json is loaded HERE with the same P3_SHA256.txt check as app_card.ref() (refused unless its SHA-256 equals the registered
entry); this module does not import app_card (app_card imports it). explain is reached through app_lib (the single import point of the
frozen library), lazily, so app_lib can import this module."""
import os, json, hashlib
GUI = os.path.dirname(os.path.abspath(__file__)); M6D = os.path.dirname(GUI)
REF_PATH = os.path.join(GUI, 'indicator_ref.json'); P3SHA = os.path.join(M6D, 'P3_SHA256.txt')
_R = {}
STATS = {'unattributed': 0}                                              # explain returned Defense Evasion with no de_* branch (expected never)
def _sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()      # = importer._sha
def _frozen(rel):                                                         # = importer._frozen
    want = [l.split()[0] for l in open(P3SHA) if l.strip().endswith(rel)]
    if not want: raise RuntimeError(f'{rel} has no entry in P3_SHA256.txt')
    return want[-1]
def ref():
    """gui/indicator_ref.json, refused unless its SHA-256 equals the P3_SHA256.txt entry"""
    if 'ref' not in _R:
        h = _sha(REF_PATH)
        if h != _frozen('gui/indicator_ref.json'): raise RuntimeError('gui/indicator_ref.json SHA-256 differs from P3_SHA256.txt: refusing to map tactics')
        R = json.load(open(REF_PATH, encoding='utf-8'))
        _R.update(ref=R, sha=h, branch={b: t for t, e in R['tactics'].items() for b in e['activities']},
                  order=list(R['tactic_ids']))                           # tactic_ids lists the 15 v20.1 Enterprise tactics in matrix order
    return _R['ref']
def attack_version(): return ref()['attack_version']
def tactic_ids(): return dict(ref()['tactic_ids'])
def matrix_order(): ref(); return list(_R['order'])
def _xp():
    import app_lib                                                        # lazy: app_lib imports this module at load time
    return app_lib.xp
def branch_tactic(branch):
    """the v20.1 tactic of a matcher branch = the indicator_ref "tactics" entry whose "activities" contain it (None if no entry)"""
    ref(); return _R['branch'].get(branch)
def unattributed_label(label='Defense Evasion'):
    return ref()['indicator_map'].get(label, {}).get('_unattributed', label)
def map_tactics(explain_labels, branches, count=True):
    """ordered [(attack_tactic, attack_id)] for explain's internal labels: a label listed in indicator_map becomes the tactic(s) of its matched
    branches (matrix order when several), placed where the label was; a listed label without a matching branch -> its "_unattributed"
    entry (counted in STATS); every other label maps to itself. No duplicates."""
    R = ref(); im = R['indicator_map']; ids = R['tactic_ids']; out = []; bs = list(branches or [])
    for lab in explain_labels:
        m = im.get(lab) if lab != '_note' else None
        if isinstance(m, dict):
            got = {m[b] for b in bs if b in m and not b.startswith('_')}
            new = [t for t in _R['order'] if t in got] + sorted(t for t in got if t not in _R['order'])
            if not new:
                new = [m.get('_unattributed', lab)]
                if count: STATS['unattributed'] += 1
        else: new = [lab]
        for t in new:
            if t not in [x for x, _ in out]: out.append((t, ids.get(t, '')))
    return out
def tactic_id(t): return ref()['tactic_ids'].get(t, '')
def display_severity(t):
    """display_severity[t] if listed; else explain.SEVERITY[t]; the "_unattributed" label -> explain.SEVERITY['Defense Evasion'] (High);
    "Unclassified" and anything unknown -> 'Unclassified'. Never raises KeyError."""
    ds = ref()['display_severity']
    if t in ds and t != '_note': return ds[t]
    S = _xp().SEVERITY
    if t in S: return S[t]
    for lab, m in ref()['indicator_map'].items():
        if isinstance(m, dict) and m.get('_unattributed') == t: return S.get(lab, 'Unclassified')
    return 'Unclassified'
def max_severity(tactics):
    """highest display severity of the given (mapped) tactic names; 'Unclassified' for an empty list"""
    rk = _xp().SEV_RANK; return max((display_severity(t) for t in tactics), key=lambda s: rk.get(s, 0), default='Unclassified')
def lane_order(tactics):
    """ATT&CK v20.1 Enterprise matrix order for the tactics present, any other label after them, 'Unclassified' last"""
    ts = list(dict.fromkeys(tactics)); o = matrix_order()
    return [t for t in o if t in ts] + [t for t in ts if t not in o and t != 'Unclassified'] + (['Unclassified'] if 'Unclassified' in ts else [])
