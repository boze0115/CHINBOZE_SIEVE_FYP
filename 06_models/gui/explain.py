"""P3 Stage 3a explanation library for the demo GUI (D2.4b, D2.6-D2.10, D2a.3, D2a.4; demonstration only - no model, feature,
setting, threshold or calibrator changes; severity and priority only ORDER alerts). Runs in .venv9gui; uses the frozen
gui/importer.py as a library and the frozen bundle (SHA-256 checked by importer.load_bundle). No language model anywhere.
  (a) merge_logs / import_logs  D2.4b: group files by winlog.computer_name, merge per machine, drop duplicates keyed by
                                (computer name, channel, record_id); report files / events / duplicates; then importer.run_live
  (b) Explainer                 D2.6: shap.TreeExplainer(model, feature_perturbation='tree_path_dependent') on each bundle model's
                                positive-class probability; B on the session row, M6 on the session's highest-scoring process
                                (all processes tied at the top listed); additivity <= 1e-6 else an explicit error for that alert;
                                views top 5 / top 10 / all with "other features (net)"; baseline + shown + others = score
  (c) plain language            D2.7: glossary names + fixed templates; a part is shown only if its SHAP > 0 AND the session's
                                own value supports it
  (d) tactics / severity / priority  D2.9, D2.10, D2a.3 exactly; B's calibrated probability (bundle isotonic) orders within a priority
  (e) evidence                  D2.8 / D2a.4: process tree with command lines, B's rarest program and command with benign counts,
                                M6's explained process, both models marked fired / not fired"""
import os, sys, re, json, glob, math, time, collections, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importer as imp
import shap
# ------------------------------------------------------------------ (a) D2.4b merge
def _natkey(p): return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', os.path.basename(p))]
def merge_logs(files, workdir):
    """files of Winlogbeat NDJSON (any names, any rotation) -> one <host>.ndjson per machine in workdir.
    Machine = winlog.computer_name; host = its first label, lower case (AInception's naming), full name if two machines share it.
    Duplicates (same computer name, channel and record_id) are dropped, first occurrence kept; files are read in natural name order."""
    os.makedirs(workdir, exist_ok=True); seen = set(); per = collections.OrderedDict(); rep = dict(files=len(files), events=0, duplicates=0, unparsed=0, no_record_id=0, machines={})
    for f in sorted(files, key=_natkey):
        with open(f, 'rb') as fh:
            for line in fh:
                if not line.strip(): continue
                rep['events'] += 1
                try: r = json.loads(line); w = r.get('winlog') if isinstance(r.get('winlog'), dict) else {}
                except Exception: rep['unparsed'] += 1; continue                                           # unparseable lines are 'bad' in extract_v9 too
                cn = str(w.get('computer_name') or (r.get('host') or {}).get('name') or 'unknown'); rid = w.get('record_id')
                if rid is None: rep['no_record_id'] += 1
                else:
                    k = (cn, w.get('channel') or '', str(rid))
                    if k in seen: rep['duplicates'] += 1; continue
                    seen.add(k)
                per.setdefault(cn, []).append(line if line.endswith(b'\n') else line + b'\n')
    short = collections.Counter(c.split('.')[0].lower() for c in per)
    for cn, lines in per.items():
        h = cn.split('.')[0].lower() if short[cn.split('.')[0].lower()] == 1 else cn.lower()
        with open(os.path.join(workdir, f'{h}.ndjson'), 'wb') as fo: fo.writelines(lines)
        rep['machines'][cn] = dict(host=h, events=len(lines))
    rep['folder'] = workdir; return rep
def import_logs(files, warmup_end, workdir, bundle=None):
    m = merge_logs(files, workdir); res = imp.run_live(workdir, warmup_end, bundle); res['merge'] = m; return res
# ------------------------------------------------------------------ (b) D2.6 live SHAP
def _base(n): return n.split('=', 1)[0]
class Explainer:
    def __init__(self, bundle, glossary):
        self.b = bundle; self.gl = glossary
        self.ex = {m: shap.TreeExplainer(bundle[m]['model'], feature_perturbation='tree_path_dependent') for m in ('B', 'M6')}
    def _run(self, m, Z):
        """SHAP of the positive class, aggregated one-hot -> original feature exactly as review/r26b_shap.py (groupby base, sort=False)."""
        V = self.ex[m].shap_values(Z, check_additivity=False); V = V[:, :, 1] if np.ndim(V) == 3 else (V[1] if isinstance(V, list) else V)
        e0 = float(np.atleast_1d(self.ex[m].expected_value)[-1]); pr = self.b[m]['model'].predict_proba(Z)[:, 1]; add = np.abs(e0 + V.sum(axis=1) - pr)
        A = pd.DataFrame(V, columns=self.b[m]['encoder'].names()).T.groupby(_base, sort=False).sum().T
        return A, e0, pr, add
    def b_frame(self, res, rows):
        D = res['features'].iloc[rows].reset_index(drop=True); cB = self.b['B']['columns']; X = imp.b_matrix(D, [c for c in cB if c not in imp.B_RARITY])
        S = res['sessions'].iloc[rows].reset_index(drop=True)
        for c in imp.B_RARITY: X[c] = S[c].values
        return X[cB]
    def m6_process(self, res, row):
        """the session's highest-scoring process (first in event order among ties, as review/r26b_shap.py) and every process tied at the top"""
        s = res['sessions'].iloc[row]; E = res['events']; k = (E.part.values == s.part) & (E.host.values == s.host) & (E.sid.astype(str).values == str(s.sid))
        idx = np.where(k)[0]; sc = E.M6_event_score.values[idx]; top = idx[sc == sc.max()]
        return int(top[0]), [int(i) for i in top]
    def explain(self, res, rows):
        """SHAP for B (session rows) and M6 (explained process of each session); returns per-model dicts with per-row additivity flags."""
        rows = list(rows); XB = self.b_frame(res, rows); out = {}
        AB, e0B, prB, addB = self._run('B', self.b['B']['encoder'].tf(XB)); out['B'] = dict(shap=AB, e0=e0B, pred=prB, add=addB, values=XB, rows=rows)
        mp = [self.m6_process(res, r) for r in rows]; ei = [p[0] for p in mp]; XM = res['events'].iloc[ei][self.b['M6']['columns']].reset_index(drop=True)
        AM, e0M, prM, addM = self._run('M6', self.b['M6']['encoder'].tf(XM)); out['M6'] = dict(shap=AM, e0=e0M, pred=prM, add=addM, values=XM, rows=rows, event=ei, ties=[p[1] for p in mp])
        return out
    def view(self, ex, m, i, k=5):
        """top-k view of row i: baseline + shown + 'other features (net)' = score (checked); k=None -> all features"""
        if ex[m]['add'][i] > 1e-6: return dict(error=f'SHAP additivity check failed for this alert ({ex[m]["add"][i]:.2e} > 1e-6): no explanation shown')
        v = ex[m]['shap'].iloc[i]; v = v.reindex(v.abs().sort_values(ascending=False).index); shown = v if k is None else v[:k]; other = float(v.sum() - shown.sum())
        vals = ex[m]['values'].iloc[i]
        rows_ = [dict(feature=f, name=self.gl.get(f, f), value=vals[f] if f in vals.index else None, shap=float(x)) for f, x in shown.items()]
        total = ex[m]['e0'] + float(shown.sum()) + other; ok = abs(total - ex[m]['pred'][i]) <= 1e-6
        return dict(baseline=ex[m]['e0'], shown=rows_, other_net=other, score=float(ex[m]['pred'][i]), sum_check=ok, n_features=len(v))
# ------------------------------------------------------------------ (c) D2.7 plain language
def load_glossary(path, bundle):
    """FEATURE_GLOSSARY.md (markdown table: `feature` | plain name | ...) or a CSV with columns feature, plain_language; every B and M6 feature required."""
    if path.lower().endswith('.csv'): g = dict(pd.read_csv(path)[['feature', 'plain_language']].values)
    else:
        g = {}
        for line in open(path, encoding='utf-8'):
            cells = [c.strip().strip('`').strip() for c in line.strip().strip('|').split('|')]
            if len(cells) >= 2 and re.fullmatch(r'[FE]_[A-Za-z0-9_]+', cells[0]): g[cells[0]] = cells[1]
    need = set(bundle['B']['columns']) | set(bundle['M6']['columns']); miss = sorted(need - set(g))
    if miss: raise RuntimeError(f'glossary {path} lacks {len(miss)} features (e.g. {miss[:3]}): refusing to label explanations')
    return g
_ACT = {'net': 'network connections', 'net_ext': 'connections to external addresses', 'dport': 'distinct destination ports', 'file': 'file creations',
        'file_exe': 'executable-file creations', 'file_temp': 'file creations in temp folders', 'reg': 'registry changes', 'reg_persist': 'registry changes in autostart (persistence) keys',
        'dns': 'DNS queries', 'dns_distinct': 'distinct DNS names queried', 'access_lsass': 'accesses to LSASS (credential store)', 'remthread': 'remote threads in other processes', 'pipe': 'named pipes'}
_FLAG = {'enc': 'an encoded command', 'download': 'a download command', 'hidden': 'a hidden-window option', 'adminshare': 'an admin share (C$ / ADMIN$)',
         'regsave': 'a registry-hive save', 'firewall': 'a firewall change', 'archive': 'an archive operation'}
_PATH = {'sys32': 'System32', 'winother': 'elsewhere under Windows', 'progfiles': 'Program Files', 'writable': 'a user-writable folder', 'other': 'another folder'}
_IL = {'system': 'System', 'high': 'High', 'medium': 'Medium'}; _AC = {'system': 'the SYSTEM account', 'service': 'a service account', 'user': 'a user account'}
def _n(v): return int(round(float(v)))
def _template(f, v):
    """(supported, sentence) for feature f with the session's (B) or process's (M6) own value v - fixed rules, one per feature"""
    if f == 'F_log_nprocs': n = _n(math.expm1(v)); return n >= 1, f'the session started {n} process{"es" if n != 1 else ""}'
    if f == 'F_depth': return _n(v) >= 1, f'its process tree is {_n(v)} level{"s" if _n(v) != 1 else ""} deep'
    if f == 'F_max_children': return _n(v) >= 2, f'one of its processes started {_n(v)} child processes'
    if f == 'F_n_images': return _n(v) >= 1, f'{_n(v)} different program{"s" if _n(v) != 1 else ""} ran'
    if f == 'F_log_duration': return True, f'it lasted {math.expm1(v):.0f} seconds'
    if f == 'F_procs_per_min': return v > 0, f'{v:.1f} processes started per minute'
    if f in ('F_cmd_len_mean', 'F_cmd_len_max', 'E_cmd_len'): return True, {'F_cmd_len_mean': 'its command lines average', 'F_cmd_len_max': 'its longest command line has', 'E_cmd_len': 'its command line has'}[f] + f' {v:.0f} characters'
    if f in ('F_cmd_entropy_max', 'E_cmd_entropy'): return True, ('its most random-looking command line has' if f[0] == 'F' else 'its command line has') + f' {v:.2f} bits of randomness per character'
    if f in ('F_n_ip_literals', 'E_n_ip_literals'): return _n(v) >= 1, f'{"its command lines contain" if f[0] == "F" else "its command line contains"} {_n(v)} IP address{"es" if _n(v) != 1 else ""}'
    if f in ('F_n_portspec', 'E_n_portspec'): return _n(v) >= 1, f'{"its command lines specify" if f[0] == "F" else "its command line specifies"} ports ({_n(v)}x)'
    if f == 'F_share_unsigned': return v > 0, f'{v:.0%} of its programs have no vendor information'
    if f.startswith('F_share_il_'): return v > 0, f'{v:.0%} of its processes ran at {_IL[f[11:]]} integrity'
    if f.startswith('F_share_acct_'): return v > 0, f'{v:.0%} of its processes ran under {_AC[f[13:]]}'
    if f.startswith('F_share_path_'): return v > 0, f'{v:.0%} of its programs ran from {_PATH[f[13:]]}'
    if f in ('F_n_shell', 'F_n_discovery', 'F_n_syschange', 'F_n_proxyexec'):
        return _n(v) >= 1, f'it started {_n(v)} ' + {'F_n_shell': 'shell / script interpreter', 'F_n_discovery': 'discovery tool', 'F_n_syschange': 'system-change tool', 'F_n_proxyexec': 'proxy-execution tool'}[f] + ('s' if _n(v) != 1 else '')
    if f.startswith('F_any_'): return _n(v) >= 1, f'a command line contains {_FLAG[f[6:]]}'
    if f.startswith('E_flag_'): return _n(v) >= 1, f'its command line contains {_FLAG[f[7:]]}'
    if f.startswith('F_act_'): return _n(v) >= 1, f'its processes made {_n(v)} {_ACT[f[6:]]}'
    if f.startswith('E_act_'): return _n(v) >= 1, f'it made {_n(v)} {_ACT[f[6:]]}'
    if f in ('F_rare_image_max', 'F_rare_template_max'):
        c = _n(math.expm1(-v)); what = 'program' if 'image' in f else 'command line'
        return True, f'it ran a {what} never seen in normal activity' if c == 0 else f'its rarest {what} has been seen {c} time{"s" if c != 1 else ""} in normal activity'
    if f == 'F_n_novel_templates': return _n(v) >= 1, f'{_n(v)} of its command lines have never been seen in normal activity'
    if f == 'E_pclass': return True, f'the program runs from {_PATH.get(str(v), str(v))}'
    if f == 'E_il': return str(v) in _IL, f'it runs at {_IL.get(str(v), str(v))} integrity'
    if f == 'E_acct': return True, f'it runs under {_AC.get(str(v), str(v))}'
    if f == 'E_unsigned': return _n(v) == 1, 'the program has no vendor information'
    raise KeyError(f'no plain-language template for {f}')
def plain_words(view, k=5):
    """D2.7: a sentence part only for features in the top k with SHAP > 0 whose own value supports it"""
    if 'error' in view: return []
    out = []
    for r in view['shown'][:k]:
        if r['shap'] <= 0: continue
        ok, s = _template(r['feature'], r['value'])
        if ok: out.append(s)
    return out
# ------------------------------------------------------------------ (d) D2.9 tactics, D2.10 severity, D2a.3 priority
_WRIT = re.compile(r'\\(temp|appdata|programdata|users|test|vmtools)\\', re.I)                                   # features_v9.pclass 'writable'
_URL_IP = re.compile(r'(https?://|\b\d{1,3}(?:\.\d{1,3}){3}\b)', re.I); _SCRIPT = re.compile(r'\.(js|vbs|sct|hta|ps1)\b', re.I)
_PROXY = {'rundll32.exe', 'regsvr32.exe', 'certutil.exe', 'bitsadmin.exe', 'msiexec.exe', 'installutil.exe', 'regasm.exe'}
_IMPACT = re.compile(r'(vssadmin\b.*\bdelete\s+shadows|wbadmin\b.*\bdelete|bcdedit\b.*recoveryenabled\s+no)', re.I)
_DUMP = re.compile(r'(mimikatz|procdump.*lsass|lsass.*procdump|comsvcs(\.dll)?.*minidump)', re.I)
_ARCH = re.compile(r'(compress-archive|\b(7z|7za|rar)(\.exe)?\s+a\b|\btar(\.exe)?\s+-[a-z]*c)', re.I)
TACTICS = {'TA0040': 'Impact', 'TA0006': 'Credential Access', 'TA0008': 'Lateral Movement', 'TA0003': 'Persistence', 'TA0004': 'Privilege Escalation',
           'TA0005': 'Defense Evasion', 'TA0011': 'Command and Control', 'TA0009': 'Collection', 'TA0002': 'Execution', 'TA0007': 'Discovery'}
SEVERITY = {'Impact': 'Critical', 'Exfiltration': 'Critical', 'Credential Access': 'Critical', 'Initial Access': 'High', 'Execution': 'High', 'Persistence': 'High',
            'Privilege Escalation': 'High', 'Defense Evasion': 'High', 'Lateral Movement': 'High', 'Command and Control': 'High', 'Collection': 'High',
            'Discovery': 'Medium', 'Reconnaissance': 'Low', 'Resource Development': 'Low'}                         # D2.10
SEV_RANK = {'Critical': 4, 'High': 3, 'Medium': 2, 'Low': 1, 'Unclassified': 0}
PRIORITY = {('HIGH', 'Critical'): 'P1', ('HIGH', 'High'): 'P1', ('HIGH', 'Medium'): 'P2', ('HIGH', 'Low'): 'P2', ('HIGH', 'Unclassified'): 'P2',
            ('MEDIUM', 'Critical'): 'P2', ('MEDIUM', 'High'): 'P3', ('MEDIUM', 'Medium'): 'P3', ('MEDIUM', 'Low'): 'P4', ('MEDIUM', 'Unclassified'): 'P4',
            ('LOW', 'Critical'): 'P3', ('LOW', 'High'): 'P3', ('LOW', 'Medium'): 'P4', ('LOW', 'Low'): 'P4', ('LOW', 'Unclassified'): 'P4'}   # D2a.3 (replaces D2.11)
def session_procs(res, row):
    """the session's process rows (Sysmon 1), with each process's M6 score and per-process features, in start order"""
    s = res['sessions'].iloc[row]; g = res['pt'][(res['pt'].part == s.part) & (res['pt'].host == s.host) & (res['pt'].sid.astype(str) == str(s.sid))].guids.iloc[0].split(' ')
    P = res['procs']; P = P[(P.src == 'S1') & (P.host == s.host) & P.guid.isin(g)].drop_duplicates(['host', 'ts', 'guid', 'image', 'cmd'])
    E = res['events']; E = E[(E.part == s.part) & (E.host == s.host) & (E.sid.astype(str) == str(s.sid))]
    return P.merge(E.drop(columns=['variant', 'part', 'host', 'sid']), on='guid', how='left').sort_values('ts', kind='stable').reset_index(drop=True)
def tactics(res, row, procs=None):
    """D2.9 indicators (deterministic, label-free); returns [(tactic, evidence)]; several may match"""
    D = res['features'].iloc[row]; P = session_procs(res, row) if procs is None else procs; cmds = P.cmd.fillna('').tolist(); imgs = P.image.map(imp.base).tolist(); out = []
    def hit(t, why): out.append((t, why))
    if any(_IMPACT.search(c) for c in cmds) or any(('ransom' in i or 'wiper' in i) for i in imgs): hit('Impact', 'shadow-copy / backup / recovery deletion command or ransom / wiper program')
    if D.F_any_regsave > 0 or any(_DUMP.search(c) for c in cmds) or D.F_act_access_lsass > 0: hit('Credential Access', 'registry hive save, known dumping tool or LSASS access')
    if D.F_any_adminshare > 0: hit('Lateral Movement', 'admin share in a command')
    if D.F_act_reg_persist > 0 or any(re.search(r'schtasks(\.exe)?\b.*\s/create\b', c, re.I) for c in cmds) or any(re.search(r'\bsc(\.exe)?\s+create\b', c, re.I) for c in cmds):
        hit('Persistence', 'persistence registry write, schtasks /create or sc create')
    if D.F_act_remthread > 0: hit('Defense Evasion', 'remote thread in another process'); hit('Privilege Escalation', 'remote thread in another process')
    if D.F_any_firewall > 0 or D.F_any_enc > 0 or D.F_any_hidden > 0: hit('Defense Evasion', 'firewall change, encoded or hidden PowerShell')
    if any(i in _PROXY and (_URL_IP.search(c) or _WRIT.search(c) or _SCRIPT.search(c)) for i, c in zip(imgs, cmds)):
        hit('Defense Evasion', 'proxy-execution tool with a URL / IP, user-writable path or script file')
    if D.F_any_download > 0: hit('Command and Control', 'download in a command')
    if any(_ARCH.search(c) for c in cmds): hit('Collection', 'archiving command')
    if any((p == 'writable' and u == 1) for p, u in zip(P.E_pclass, P.E_unsigned)) or \
       any(i in imp.FAM['shell'] and (fe == 1 or fh == 1 or fd == 1) for i, fe, fh, fd in zip(imgs, P.E_flag_enc, P.E_flag_hidden, P.E_flag_download)):
        hit('Execution', 'program run from a user-writable folder with no vendor information, or a shell with encoded / hidden / download flags')
    if D.F_n_discovery > 0: hit('Discovery', 'discovery tool started')
    seen = set(); return [(t, w) for t, w in out if not (t in seen or seen.add(t))]
def severity(tacts): return max((SEVERITY[t] for t, _ in tacts), key=lambda x: SEV_RANK[x], default='Unclassified')
def calibrated(bundle, x):
    c = bundle['B']['calibrator']
    if c['kind'] == 'isotonic': return np.interp(np.clip(x, c['X'][0], c['X'][-1]), c['X'], c['Y'])
    return 1.0 / (1.0 + np.exp(-(c['coef'] * np.asarray(x) + c['intercept'])))
def alert_queue(res, bundle):
    """every alert (tier HIGH / MEDIUM / LOW) with tactics, severity, priority; order: priority, severity, B calibrated probability, start time"""
    S = res['sessions']; idx = np.where(S.tier.fillna('').astype(str).values != '')[0]; rows = []
    for r in idx:
        t = tactics(res, r); sv = severity(t); tier = S.tier.iloc[r]
        rows.append(dict(row=int(r), host=S.host.iloc[r], sid=S.sid.iloc[r], start=S.start.iloc[r], tier=tier, tactics=', '.join(x for x, _ in t), severity=sv,
                         priority=PRIORITY[(tier, sv)], B_score=float(S.B_score.iloc[r]), B_calibrated=float(calibrated(bundle, S.B_score.iloc[r])), M6_score=float(S.M6_score.iloc[r])))
    Q = pd.DataFrame(rows, columns=['row', 'host', 'sid', 'start', 'tier', 'tactics', 'severity', 'priority', 'B_score', 'B_calibrated', 'M6_score'])
    if len(Q): Q = Q.assign(_s=Q.severity.map(SEV_RANK)).sort_values(['priority', '_s', 'B_calibrated', 'start'], ascending=[True, False, False, True], kind='stable').drop(columns='_s')
    return Q.reset_index(drop=True)
# ------------------------------------------------------------------ (e) D2.8 / D2a.4 evidence
def _counts(res, bundle):
    if '_tokcounts' not in res:
        D = res['features']; warm = res['sessions'].warmup.values; wc = {}
        for col, sep, _, _ in imp.TOKSEP: wc[col] = collections.Counter(t for i, ts in enumerate(D[col].fillna('').str.split(sep)) if warm[i] for t in set(ts))
        res['_tokcounts'] = wc
    return res['_tokcounts']
def evidence(res, bundle, X, ex, i, k=5):
    """the card for explained row i of X.explain(...) = ex (X: the Explainer); both model panels always shown, marked fired / not fired (D2a.4)"""
    row = ex['B']['rows'][i]; S = res['sessions'].iloc[row]; D = res['features'].iloc[row]; P = session_procs(res, row); wc = _counts(res, bundle); card = {}
    for col, sep, _, _ in imp.TOKSEP:
        toks = set(str(D[col]).split(sep)) if isinstance(D[col], str) else {''}; bc = bundle['novelty_base']['token_counts'][col]
        c = {t: bc.get(t, 0) + wc[col].get(t, 0) - (1 if S.warmup else 0) for t in toks}; m = min(c.values())
        card['rarest_program' if col == 'TOK_images' else 'rarest_command'] = dict(tokens=sorted(t for t, n in c.items() if n == m), benign_count=int(m))
    e = res['events'].iloc[ex['M6']['event'][i]]; pr = res['procs']; pr = pr[(pr.src == 'S1') & (pr.host == S.host) & (pr.guid == e.guid)].iloc[0]
    t = tactics(res, row, P); sv = severity(t); tier = S.tier if isinstance(S.tier, str) else ''
    card.update(host=S.host, sid=S.sid, start=S.start, tier=tier, fired=dict(B=bool(S.B_alert), M6=bool(S.M6_alert)),
                decision=dict(B=dict(score=float(S.B_score), threshold=bundle['B']['W080']), M6=dict(score=float(S.M6_score), threshold=bundle['M6']['W080'])),
                B_calibrated=float(calibrated(bundle, S.B_score)), tactics=t, severity=sv, priority=PRIORITY.get((tier, sv), ''),
                process_tree=P[['ts', 'guid', 'pguid', 'image', 'cmd', 'user', 'integrity', 'M6_event_score']].rename(columns={'M6_event_score': 'M6_score'}),
                M6_explained=dict(name=imp.base(pr.image), path=pr.image, command=pr.cmd, account=pr.user, integrity=pr.integrity, score=float(e.M6_event_score),
                                  tied_at_top=[res['events'].guid.iloc[j] for j in ex['M6']['ties'][i]]),
                B_view=X.view(ex, 'B', i, k), M6_view=X.view(ex, 'M6', i, k))
    card['B_plain'], card['M6_plain'] = plain_words(card['B_view']), plain_words(card['M6_view'])
    return card
