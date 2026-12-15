"""P3 D2.4 + D2a.6 live import pipeline (demonstration only; no model, feature, setting, threshold or calibrator changes).
Winlogbeat 8.10.3 ECS NDJSON (one event per line) -> the frozen pipeline's tables, sessions, features and scores. Uses NO labels:
the 'malicious' field of AInception's attack logs is never read (mal / mal_any are always empty / 0), and Phase 1 label tiers
(D / S / B / BL / U) are never read; the only 'tier' produced is the display alert tier HIGH / MEDIUM / LOW (D2a.3).
  1 extract  - the process rows (Sysmon 1 + Security 4688) and per-process Sysmon activity aggregates exactly as 02_extract/extract_v9.py
               (same field mapping, truncation, parsing; rows passed through the same csv writer and read back with dtype=str)
  2 sessions - 04_labels/label_v9.pt_sessions (label-free: process guid, parent guid, start time, image) per host; for live data one
               part 'live' over the whole import (D2a.6)
  3 features - B's session features exactly as 05_features/features_v9.py's PT block, then the engine's read (CSV round trip,
               v9data._read type inference) and float32 casting; M6's 28 per-process features exactly as events_v9.py
  4 rarity   - v9data._lso_max semantics: counts = the bundle's training-benign token counts + the warm-up sessions' tokens;
               warm-up sessions use leave-self-out, as training did
  5 scores   - the bundle's B and M6-RF-default (session MAX); bundle SHA-256 checked against P3_SHA256.txt
features_v9.py is never imported (it runs the Phase 2 pipeline on import): template / pclass / FAM come from v9enc.fv9_objects with
its SHA-256 check; base / entropy / FLAGS / IPV4 / PORTS are compiled from the same file by the same hash-checked AST method.
CLI (live):  python gui/importer.py --logs <folder of <host>.json / .ndjson / .ecslogs> --warmup-end <ISO time> --out <folder>"""
import os, sys, io, re, csv, ast, json, math, glob, hashlib, argparse, collections, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); M6D = os.path.dirname(HERE); sys.path.insert(0, M6D)
import v9enc
def _sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def _frozen(rel):
    want = [l.split()[0] for l in open(os.path.join(M6D, 'P3_SHA256.txt')) if l.strip().endswith(rel)]
    if not want: raise RuntimeError(f'{rel} has no entry in P3_SHA256.txt')
    return want[-1]
FV9_SHA = _frozen('../05_features/features_v9.py')
_fo = v9enc.fv9_objects(v9enc.FV9, FV9_SHA); template, pclass, FAM = _fo['template'], _fo['pclass'], _fo['FAM']
def _fv9_helpers(names):
    """the same hash-checked AST method as v9enc.fv9_objects / v9kind.fv9: compile ONLY the named definitions of features_v9.py"""
    if _sha(v9enc.FV9) != FV9_SHA: raise RuntimeError('features_v9.py SHA-256 differs from its frozen value: refusing to run')
    keep = [n for n in ast.parse(open(v9enc.FV9).read()).body
            if (isinstance(n, ast.FunctionDef) and n.name in names) or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))]
    ns = {'re': re, 'math': math, 'collections': collections}; eval(compile(ast.Module(body=keep, type_ignores=[]), v9enc.FV9, 'exec'), ns)
    assert set(names) <= set(ns), f'features_v9.py layout changed: missing {set(names) - set(ns)}'
    return ns
_h = _fv9_helpers({'base', 'entropy', 'FLAGS', 'IPV4', 'PORTS'}); base, entropy, FLAGS, IPV4, PORTS = _h['base'], _h['entropy'], _h['FLAGS'], _h['IPV4'], _h['PORTS']
# ------------------------------------------------------------------ 1 extract (extract_v9.py, process + activity part)
P_COLS = ['host','ts','src','guid','pguid','pid','ppid','image','pimage','cmd','pcmd','user','integrity','logonid','ofn','company','descr','curdir','tok_elev','mal']
A_COLS = ['host','guid','first','last','n_net','n_net_ext','n_dport','n_file','n_file_exe','n_file_temp','n_reg','n_reg_persist','n_dns','n_dns_distinct','n_access','n_access_lsass','n_remthread','n_pipe','n_other','mal_any']
INT = re.compile(r'^(10\.|127\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|::1|fe80|0:0:0|::ffff:192\.168\.)')
EXE = ('.exe','.dll','.ps1','.bat','.vbs','.js','.hta','.scr','.sys','.cmd')
def hx(x):
    try: return int(x,16) if isinstance(x,str) and x.lower().startswith('0x') else int(x)
    except: return ''
def extract(host_lines):
    """host_lines: iterable of (host, iterable of NDJSON lines). Returns (proc, act) as extract_v9 writes them, read back with dtype=str."""
    sp, sa = io.StringIO(), io.StringIO(); wp, wa = csv.writer(sp), csv.writer(sa); wp.writerow(P_COLS); wa.writerow(A_COLS); stats = {}
    for h, lines in host_lines:
        act = {}; n = bad = 0
        for line in lines:
            n += 1
            try: r = json.loads(line)
            except Exception: bad += 1; continue
            w = r.get('winlog'); ev = r.get('event')
            if not isinstance(w, dict) or not isinstance(ev, dict): bad += 1; continue
            ed = w.get('event_data') if isinstance(w.get('event_data'), dict) else {}
            ch = w.get('channel') or ''; c = str(ev.get('code')); ts = r.get('@timestamp') or ''
            mal = ''                                                                                # label-free: the 'malicious' field is never read
            sysm = ch.startswith('Microsoft-Windows-Sysmon')
            if sysm and c=='1':
                wp.writerow([h,ts,'S1',ed.get('ProcessGuid',''),ed.get('ParentProcessGuid',''),ed.get('ProcessId',''),ed.get('ParentProcessId',''),
                             ed.get('Image',''),ed.get('ParentImage',''),(ed.get('CommandLine') or '')[:600],(ed.get('ParentCommandLine') or '')[:300],
                             ed.get('User',''),ed.get('IntegrityLevel',''),ed.get('LogonId',''),ed.get('OriginalFileName',''),ed.get('Company',''),
                             ed.get('Description',''),ed.get('CurrentDirectory',''),'',mal])
            elif ch=='Security' and c=='4688':
                wp.writerow([h,ts,'4688','','',hx(ed.get('NewProcessId')),hx(ed.get('ProcessId')),ed.get('NewProcessName',''),ed.get('ParentProcessName',''),
                             (ed.get('CommandLine') or '')[:600],'',ed.get('SubjectUserName',''),ed.get('MandatoryLabel',''),ed.get('SubjectLogonId',''),
                             '','','','',ed.get('TokenElevationType',''),mal])
            elif sysm and c in ('3','11','13','12','14','22','10','8','17','18','23','26'):
                g = ed.get('SourceProcessGuid') if c in ('8','10') else ed.get('ProcessGuid')
                if not g: continue
                a = act.get(g)
                if a is None: a = act[g] = dict(first=ts,last=ts,net=0,net_ext=0,dports=set(),file=0,file_exe=0,file_temp=0,reg=0,reg_p=0,dns=0,dnsq=set(),acc=0,acc_lsass=0,rt=0,pipe=0,other=0,mal=0)
                a['last'] = max(a['last'], ts); a['first'] = min(a['first'], ts)
                if c=='3':
                    a['net'] += 1; ip = ed.get('DestinationIp') or ''
                    if ip and not INT.match(ip): a['net_ext'] += 1
                    if ed.get('DestinationPort'): a['dports'].add(ed.get('DestinationPort'))
                elif c in ('11','23','26'):
                    a['file'] += 1; tf = (ed.get('TargetFilename') or '').lower()
                    if tf.endswith(EXE): a['file_exe'] += 1
                    if '\\temp\\' in tf or '\\appdata\\' in tf or '\\programdata\\' in tf: a['file_temp'] += 1
                elif c in ('12','13','14'):
                    a['reg'] += 1; to = (ed.get('TargetObject') or '').lower()
                    if '\\run' in to or '\\services\\' in to or 'winlogon' in to or 'image file execution' in to: a['reg_p'] += 1
                elif c=='22':
                    a['dns'] += 1; a['dnsq'].add(ed.get('QueryName'))
                elif c=='10':
                    a['acc'] += 1
                    if 'lsass' in (ed.get('TargetImage') or '').lower(): a['acc_lsass'] += 1
                elif c=='8': a['rt'] += 1
                elif c in ('17','18'): a['pipe'] += 1
        for g, a in act.items():
            wa.writerow([h,g,a['first'],a['last'],a['net'],a['net_ext'],len(a['dports']),a['file'],a['file_exe'],a['file_temp'],a['reg'],a['reg_p'],
                         a['dns'],len(a['dnsq']),a['acc'],a['acc_lsass'],a['rt'],a['pipe'],a['other'],a['mal']])
        stats[h] = dict(lines=n, bad=bad)
    rd = lambda s: pd.read_csv(io.StringIO(s.getvalue()), dtype=str, keep_default_na=False)
    return rd(sp), rd(sa), stats
# ------------------------------------------------------------------ 2 sessions (label_v9.pt_sessions, label-free)
def T(s): return pd.to_datetime(s, utc=True, format='ISO8601')
def _pt_sessions(df):
    df = df.sort_values('t'); created = dict(zip(df.guid, df.t)); sess = {}; last_new = {}; sid = 0
    for g, pg, t, img in zip(df.guid, df.pguid, df.t, df.image.map(base)):
        if pg in created and (t - created[pg]).total_seconds() <= 60 and pg in sess:
            sess[g] = sess[pg]; continue
        ln = last_new.get(pg)
        if ln and ln[0] == img and (t - ln[1]).total_seconds() <= 30:
            sess[g] = ln[2]; last_new[pg] = (img, t, ln[2]); continue
        sid += 1; sess[g] = sid; last_new[pg] = (img, t, sid)
    return sess
def sessions(proc, part, variant):
    """label_v9's session block for one part (all S1 rows, per host); returns the label-free columns of pt_sessions.csv.gz."""
    s1 = proc[proc.src == 'S1'].copy(); s1['t'] = T(s1.ts); rows = []
    for h, dh in s1.groupby('host'):
        sm = _pt_sessions(dh); dh = dh.assign(sid=dh.guid.map(sm))
        for sid, g in dh.groupby('sid'):
            g0 = g.sort_values('t').iloc[0]
            rows.append(dict(variant=variant, part=part, host=h, sid=f'{part[0]}{h}-{sid}', n_procs=len(g), root_image=base(g0.image), root_parent=base(g0.pimage),
                             start=str(g.t.min()), end=str(g.t.max()), guids=' '.join(g.guid)))
    pt = pd.DataFrame(rows, columns=['variant','part','host','sid','n_procs','root_image','root_parent','start','end','guids'])
    return pd.read_csv(io.StringIO(pt.to_csv(index=False)), dtype=str, keep_default_na=False)          # as features_v9 reads pt_sessions
# ------------------------------------------------------------------ 3 features (features_v9.py PT block; events_v9.py)
ACT = ['n_net','n_net_ext','n_dport','n_file','n_file_exe','n_file_temp','n_reg','n_reg_persist','n_dns','n_dns_distinct','n_access_lsass','n_remthread','n_pipe']
B_RARITY = ['F_rare_image_max', 'F_rare_template_max', 'F_n_novel_templates']
def features(proc_by_part, act_by_part, pt, parts):
    """features_v9.py's PT block (label merges removed) -> (D = the engine's view of pt.csv.gz after its CSV read, E = events_v9's per-process table)."""
    procs = []
    for part in parts:
        p = proc_by_part[part]; p = p[p.src=='S1'].drop_duplicates(['host','ts','guid','image','cmd']); p['part'] = part; procs.append(p)
    P = pd.concat(procs); act = pd.concat([act_by_part[x].assign(part=x) for x in parts])
    for c in ACT: act[c] = pd.to_numeric(act[c])
    act = act.drop_duplicates(['part','host','guid']).set_index(['part','host','guid'])
    m = pt[['part','host','sid','guids']].assign(guid=pt.guids.str.split(' ')).explode('guid').drop(columns='guids')
    P = P.merge(m, on=['part','host','guid'], how='inner').drop_duplicates(['part','host','guid'])
    # ---- events_v9.py (built from this P, before any sorting); tier merge removed (label-free)
    il_ = P.integrity.str.lower(); ul_ = P.user.str.lower()
    E = pd.DataFrame({'variant': pt.variant.iloc[0] if len(pt) else '', 'part': P.part.values, 'host': P.host.values, 'sid': P.sid.values, 'guid': P.guid.values,
                      'E_pclass': P.image.map(pclass).values, 'E_il': np.where(il_.isin(['system','high','medium']), il_, 'other'),
                      'E_acct': np.where(ul_ == 'nt authority\\system', 'system', np.where(ul_.isin(['nt authority\\local service','nt authority\\network service']), 'service', 'user')),
                      'E_unsigned': ((P.company == '') & (P.descr == '')).astype(np.int8).values, 'E_cmd_len': P.cmd.str.len().values, 'E_cmd_entropy': P.cmd.map(entropy).values,
                      'E_n_ip_literals': P.cmd.map(lambda c: len(IPV4.findall(c))).values, 'E_n_portspec': P.cmd.str.count(PORTS).values})
    for k, rx in FLAGS.items(): E['E_flag_' + k] = P.cmd.str.contains(rx).astype(np.int8).values
    A_ = act.reindex(pd.MultiIndex.from_arrays([P.part, P.host, P.guid]))
    for c in ACT: E['E_act_' + c[2:]] = A_[c].fillna(0).values.astype(np.float32)
    # ---- features_v9.py PT block (session features)
    P['t'] = pd.to_datetime(P.ts, utc=True, format='ISO8601'); P['img'] = P.image.map(base); P['pc'] = P.image.map(pclass)
    for f, s in FAM.items(): P['fam_'+f] = P.img.isin(s).astype(int)
    P['clen'] = P.cmd.str.len(); P['cent'] = P.cmd.map(entropy)
    for k, rx in FLAGS.items(): P['fl_'+k] = P.cmd.str.contains(rx).astype(int)
    P['n_ip'] = P.cmd.map(lambda c: len(IPV4.findall(c))); P['n_portspec'] = P.cmd.str.count(PORTS)
    il = P.integrity.str.lower(); P['il_system'] = (il=='system').astype(int); P['il_high'] = (il=='high').astype(int); P['il_medium'] = (il=='medium').astype(int)
    ul = P.user.str.lower(); P['ac_system'] = (ul=='nt authority\\system').astype(int); P['ac_service'] = ul.isin(['nt authority\\local service','nt authority\\network service']).astype(int)
    P['ac_user'] = 1-P.ac_system-P.ac_service; P['unsigned'] = ((P.company=='')&(P.descr=='')).astype(int)
    A = act.reindex(pd.MultiIndex.from_arrays([P.part,P.host,P.guid]))
    for c in ACT: P['a_'+c[2:]] = A[c].fillna(0).values
    P['templ'] = P.cmd.map(template); P['art'] = P.cmd.str.contains('cratebot', case=False).astype(int)
    allg = set(P.guid); P['pobs'] = P.pguid.isin(allg)
    P = P.sort_values('t'); G = P.groupby(['part','host','sid'], sort=False)
    agg = G.agg(n=('guid','size'),t0=('t','min'),t1=('t','max'),n_images=('img','nunique'),clm=('clen','mean'),clx=('clen','max'),cex=('cent','max'),
                nip=('n_ip','sum'),nps=('n_portspec','sum'),uns=('unsigned','mean'),ils=('il_system','mean'),ilh=('il_high','mean'),ilm=('il_medium','mean'),
                acs=('ac_system','mean'),acv=('ac_service','mean'),acu=('ac_user','mean'),art=('art','max'),
                **{f'pc_{k}':('pc',lambda s,k=k:(s==k).mean()) for k in ('sys32','winother','progfiles','writable','other')},
                **{f'nf_{f}':('fam_'+f,'sum') for f in FAM}, **{f'fl_{k}':('fl_'+k,'max') for k in FLAGS},
                **{f'a_{c[2:]}':('a_'+c[2:],'sum') for c in ACT},
                r_pimage=('pimage','first'),r_pobs=('pobs','first'))
    tok = G.agg(TOK_images=('img',' '.join),TOK_templates=('templ','\t'.join))
    F = agg.join(tok).reset_index()
    par = dict(zip(zip(P.part,P.host,P.guid),P.pguid)); sidof = dict(zip(zip(P.part,P.host,P.guid),P.sid))
    ch = collections.Counter()
    for (pa,h,g),pg in par.items():
        if (pa,h,pg) in sidof and sidof[(pa,h,pg)]==sidof[(pa,h,g)]: ch[(pa,h,pg)] += 1
    def depth(key):
        d = 0; pa,h,g = key
        while d < 60:
            pg = par.get((pa,h,g))
            if (pa,h,pg) not in sidof or sidof[(pa,h,pg)] != sidof[(pa,h,g)]: break
            g = pg; d += 1
        return d
    P['dep'] = [depth(k) for k in zip(P.part,P.host,P.guid)]; P['nch'] = [ch.get(k,0) for k in zip(P.part,P.host,P.guid)]
    sh = P.groupby(['part','host','sid']).agg(dep=('dep','max'),mch=('nch','max')).reset_index(); F = F.merge(sh, on=['part','host','sid'])
    dur = (F.t1-F.t0).dt.total_seconds()
    O = pd.DataFrame({'part':F.part,'host':F.host,'sid':F.sid,'is_artefact':F.art,
       'F_log_nprocs':np.log1p(F.n),'F_depth':F.dep,'F_max_children':F.mch,'F_n_images':F.n_images,'F_log_duration':np.log1p(dur),'F_procs_per_min':F.n/(dur/60+1),
       'F_cmd_len_mean':F.clm,'F_cmd_len_max':F.clx,'F_cmd_entropy_max':F.cex,'F_n_ip_literals':F.nip,'F_n_portspec':F.nps,'F_share_unsigned':F.uns,
       'F_share_il_system':F.ils,'F_share_il_high':F.ilh,'F_share_il_medium':F.ilm,'F_share_acct_system':F.acs,'F_share_acct_service':F.acv,'F_share_acct_user':F.acu})
    for k in ('sys32','winother','progfiles','writable','other'): O['F_share_path_'+k] = F['pc_'+k]
    for f in FAM: O['F_n_'+f] = F['nf_'+f]
    for k in FLAGS: O['F_any_'+k] = F['fl_'+k]
    for c in ACT: O['F_act_'+c[2:]] = F['a_'+c[2:]]
    for c in ('TOK_images','TOK_templates'): O[c] = F[c]
    O = O.merge(pt[['part','host','sid','variant','start']], on=['part','host','sid'], how='left')
    D = pd.read_csv(io.StringIO(O.to_csv(index=False)), low_memory=False)                               # the engine reads pt.csv.gz this way (v9data._read)
    return D, E
def b_matrix(D, cols47):
    """the engine's state X for the 47 non-rarity columns: pd.to_numeric(...).astype(float32) (train_v9.state)"""
    return pd.DataFrame({c: pd.to_numeric(D[c], errors='coerce').astype(np.float32) for c in cols47})
# ------------------------------------------------------------------ 4 rarity (v9data._lso_max semantics; counts = bundle + warm-up)
TOKSEP = (('TOK_images', ' ', 'F_rare_image_max', None), ('TOK_templates', '\t', 'F_rare_template_max', 'F_n_novel_templates'))
def rarity(D, base_counts, warm=None):
    """per row: max over its tokens of -log1p(count), count = bundle training-benign count + warm-up sessions containing the token,
    minus 1 for the row's own tokens if the row is a warm-up session (leave-self-out); F_n_novel_templates = tokens with count 0."""
    warm = np.zeros(len(D), bool) if warm is None else np.asarray(warm, bool); out = {}
    for col, sep, rcol, ncol in TOKSEP:
        toks = [set(t) for t in D[col].fillna('').str.split(sep)]                                          # as v9data._write_tokens (one count per row and token)
        wc = collections.Counter(t for i, ts_ in enumerate(toks) if warm[i] for t in ts_); bc = base_counts[col]
        rr, nn = np.zeros(len(D)), np.zeros(len(D))
        for i, ts_ in enumerate(toks):
            c = np.array([bc.get(t, 0) + wc.get(t, 0) - (1 if warm[i] else 0) for t in ts_]); rr[i] = (-np.log1p(c)).max(); nn[i] = (c == 0).sum()
        out[rcol] = rr
        if ncol: out[ncol] = nn
    return pd.DataFrame(out).astype(np.float32)
# ------------------------------------------------------------------ 5 scores
def load_bundle(path=None):
    path = path or os.path.join(HERE, 'bundle', 'demo_bundle_D.joblib'); import joblib
    if _sha(path) != _frozen('gui/bundle/demo_bundle_D.joblib'): raise RuntimeError('bundle SHA-256 differs from P3_SHA256.txt: refusing to score')
    return joblib.load(path)
def score(bundle, D, R, E):
    """B on the session rows (columns in bundle order), M6 on every process, session MAX over its processes."""
    cB = bundle['B']['columns']; Xb = b_matrix(D, [c for c in cB if c not in B_RARITY])
    for c in B_RARITY: Xb[c] = R[c].values
    sB = bundle['B']['model'].predict_proba(bundle['B']['encoder'].tf(Xb[cB]))[:, 1]
    eM = bundle['M6']['model'].predict_proba(bundle['M6']['encoder'].tf(E[bundle['M6']['columns']].reset_index(drop=True)))[:, 1]
    key = list(zip(E.part, E.host, E.sid)); smax = pd.Series(eM).groupby(pd.Series(key)).max()
    sM = np.array([smax.get(k, np.nan) for k in zip(D.part, D.host, D.sid.astype(str))]); return sB, sM, eM
# ------------------------------------------------------------------ live pipeline (D2.4, D2a.6)
def host_files(folder):
    fs = sorted(f for e in ('*.json', '*.ndjson', '*.ecslogs') for f in glob.glob(os.path.join(folder, e)))
    if not fs: raise RuntimeError(f'no Winlogbeat NDJSON files (*.json / *.ndjson / *.ecslogs) in {folder}')
    return [(os.path.splitext(os.path.basename(f))[0].lower(), f) for f in fs]                         # host = file name (one file per host, as extract_v9)
def run_live(folder, warmup_end, bundle=None):
    """whole import as ONE part 'live'; sessions per host over the whole import; sessions starting before warmup_end are warm-up (D1.4)."""
    bundle = bundle or load_bundle(); hf = host_files(folder)
    proc, act, stats = extract((h, open(f, 'rb')) for h, f in hf)
    pt = sessions(proc, 'live', 0); D, E = features({'live': proc}, {'live': act}, pt, ['live'])
    wend = pd.Timestamp(warmup_end, tz='UTC') if pd.Timestamp(warmup_end).tzinfo is None else pd.Timestamp(warmup_end).tz_convert('UTC')
    warm = (pd.to_datetime(D.start, utc=True, format='ISO8601') < wend).values
    R = rarity(D, bundle['novelty_base']['token_counts'], warm); sB, sM, eM = score(bundle, D, R, E)
    aB, aM = sB > bundle['B']['W080'], sM > bundle['M6']['W080']
    out = D[['part', 'host', 'sid', 'start', 'is_artefact']].copy(); out['warmup'] = warm
    for c in B_RARITY: out[c] = R[c].values
    out['B_score'], out['M6_score'], out['B_alert'], out['M6_alert'] = sB, sM, aB, aM
    out['tier'] = np.where(aB & aM, 'HIGH', np.where(aB, 'MEDIUM', np.where(aM, 'LOW', '')))                # D2a.3 display tiers (each model at its own frozen W080)
    out.loc[out.warmup, 'tier'] = ''                                                                     # warm-up sessions are the novelty base, not alerts
    return dict(sessions=out, features=D, events=E.assign(M6_event_score=eM), procs=proc, act=act, pt=pt, stats=stats, warmup_end=str(wend))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--logs', required=True); ap.add_argument('--warmup-end', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); res = run_live(a.logs, a.warmup_end)
    for k in ('sessions', 'features', 'events', 'procs', 'act', 'pt'): res[k].to_csv(os.path.join(a.out, f'live_{k}.csv.gz'), index=False)
    json.dump(dict(stats=res['stats'], warmup_end=res['warmup_end'], n_sessions=len(res['sessions']), tiers=res['sessions'].tier.value_counts().to_dict()), open(os.path.join(a.out, 'live_summary.json'), 'w'), indent=1)
    print(res['sessions'].tier.value_counts().to_dict())
