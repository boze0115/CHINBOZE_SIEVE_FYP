"""V9 Phase 1: evidence labels + label-agnostic sessions, exactly as P1_PLAN.md (sha256 d26a6e85...).
Usage: python label_v9.py <variant>   -> 04_labels/out/v<v>/ (proc_labels, pt_sessions, ls_sessions, fb_sessions, qa.json)"""
import os, sys, json, zipfile, re, collections
import pandas as pd, numpy as np
DATA = os.environ.get('AINCEPTION_DIR', r'D:\Asia Pasific\Y3S2\AInception')
HERE = os.path.dirname(os.path.abspath(__file__)); TAB = os.path.join(HERE, '..', '03_tables')
v = int(sys.argv[1]); OUT = os.path.join(HERE, 'out', f'v{v}'); os.makedirs(OUT, exist_ok=True)
IP2H = {'192.168.4.12':'media','192.168.4.20':'apps','192.168.4.5':'dc','192.168.4.16':'mail','192.168.4.44':'ca',
        '192.168.4.46':'rootca','192.168.3.9':'mailrelay'}
for i in range(11,31): IP2H[f'192.168.3.{i}'] = f'hq{i-10:02d}'
H2IP = {h:i for i,h in IP2H.items()}
VEH = {'192.168.2.11','192.168.2.12','192.168.2.13'}
WRIT = re.compile(r'\\(temp|test|vmtools|appdata|programdata)\\', re.I)
SHIFT = pd.Timedelta(minutes=60)
def T(s): return pd.to_datetime(s, utc=True, format='ISO8601')
def base(p): return str(p).split('\\')[-1].lower()
def nip(ip): return str(ip).replace('::ffff:','')
def rd(part, name): return pd.read_csv(os.path.join(TAB, f'v{v}', part, name), dtype=str, keep_default_na=False)

# ---------- inputs ----------
A = json.loads(zipfile.ZipFile(f'{DATA}/SL300_variant_{v}.zip').read(f'variant{v}/attack_log/sl300_{v}.json'))['actions']
for a in A:
    a['t0'] = T(a['time_start']).tz_localize(None).tz_localize('UTC') - SHIFT if False else pd.Timestamp(a['time_start'], tz='UTC') - SHIFT
    a['t1'] = pd.Timestamp(a['time_end'], tz='UTC') - SHIFT
first_action = min(a['t0'] for a in A); cutoff = first_action - pd.Timedelta(minutes=30)
pa = rd('attack','proc.csv.gz'); pb = rd('benign','proc.csv.gz')
ua = rd('attack','auth.csv.gz'); ub = rd('benign','auth.csv.gz')
for d in (pa, pb, ua, ub): d['t'] = T(d['ts'])
s1a = pa[pa.src=='S1'].copy(); s1b = pb[pb.src=='S1'].copy()
s1a['pid_i'] = pd.to_numeric(s1a.pid, errors='coerce')
tier = {}; why = {}          # guid -> tier, reason   (attack day S1 only)
def setT(g, t, r):
    rank = {'D':3,'S':2}
    if rank.get(t,0) > rank.get(tier.get(g),0): tier[g] = t; why[g] = r
by_guid = s1a.set_index('guid', drop=False)
kids = collections.defaultdict(list)
for g, pg in zip(s1a.guid, s1a.pguid): kids[pg].append(g)

# ---------- D: control processes ----------
uses = collections.defaultdict(list)
for a in A:
    c = a.get('c2_info') or {}
    h = IP2H.get(c.get('session_host'))
    if h and c.get('pid') and c.get('name'): uses[(h, int(c['pid']), c['name'].lower())].append(a)
control = {}; qa = dict(variant=v, first_action_utc=str(first_action), control=[], unresolved_seeds=[])
for (h, pid, name), acts in uses.items():
    tfirst = min(a['t0'] for a in acts)
    cand = s1a[(s1a.host==h) & (s1a.pid_i==pid) & (s1a.image.map(base)==name) & (s1a.t >= cutoff)]   # r1
    if len(cand) == 1:
        g = cand.guid.iloc[0]; control[g] = h; setT(g, 'D', f'control {name}:{pid}')
        tc = cand.t.iloc[0]
        mig = [a for a in acts if any(k in str(a.get('action_uid')) for k in ('migrate','getsystem')) and a['t0']-pd.Timedelta(minutes=5) <= tc <= a['t1']+pd.Timedelta(minutes=5)]
        qa['control'].append(dict(host=h, pid=pid, name=name, created=str(tc), first_use_utc=str(tfirst),
                                  corroborated_by_migrate=bool(mig), parent=base(cand.pimage.iloc[0])))
    else: qa['unresolved_seeds'].append(dict(host=h, pid=pid, name=name, n_candidates=int(len(cand))))
# implant ancestors
for g in list(control):
    p = by_guid.pguid.get(g)
    while p in by_guid.index and (WRIT.search(by_guid.image[p]) or base(by_guid.image[p])=='notepad.exe'):
        control[p] = control[g]; setT(p, 'D', 'implant ancestor'); p = by_guid.pguid[p]

# ---------- D: malicious service installs + their process trees ----------
svc_b = set(zip(ub[ub.code=='7045'].svc, ub[ub.code=='7045'].svcpath))
RANDOM = re.compile(r'(\\\\\.\\pipe\\|%comspec%|powershell(\.exe)? -nop|-w hidden|%systemroot%\\[a-z]{8}\.exe)', re.I)
svc_d = ua[(ua.code=='7045') & (ua.t >= cutoff)]
svc_d = svc_d[[ (s,p) not in svc_b and bool(RANDOM.search(p)) for s,p in zip(svc_d.svc, svc_d.svcpath)]]
qa['malicious_services'] = svc_d[['host','ts','svc','svcpath']].to_dict('records')
for _, s in svc_d.iterrows():
    w = s1a[(s1a.host==s.host) & (s1a.pimage.map(base)=='services.exe') & ((s1a.t - s.t).abs() <= pd.Timedelta(minutes=5))]
    pth = s.svcpath.lower()
    for _, r in w.iterrows():
        img = base(r.image)
        if (img and img in pth) or (img=='cmd.exe' and ('pipe' in pth or '%comspec%' in pth)):
            control[r.guid] = s.host; setT(r.guid, 'D', f'service {s.svc}')
# direct children D, deeper descendants S
for g in list(control):
    st = [(k,1) for k in kids.get(g, [])]
    while st:
        k, d = st.pop()
        if k in control: continue
        setT(k, 'D' if d==1 else 'S', 'C2 command' if d==1 else 'C2 descendant')
        st += [(x, d+1) for x in kids.get(k, [])]

# ---------- D: logons and failures ----------
comp_time = {'192.168.2.11': first_action, '192.168.2.12': first_action, '192.168.2.13': first_action}
for g, h in control.items():
    t = by_guid.t[g]
    if h in H2IP: comp_time[H2IP[h]] = min(comp_time.get(H2IP[h], t), t)
trip_b = set(zip(ub[ub.code=='4624'].host, ub[ub.code=='4624'].tuser.str.lower(), ub[ub.code=='4624'].ip.map(nip)))
def attacker_ip(ip, t): ip = nip(ip); return ip in comp_time and t >= comp_time[ip]
ua['ipn'] = ua.ip.map(nip)
L = ua[(ua.code=='4624') & (ua.ltype.isin(['3','10']))].copy()
L['D'] = [attacker_ip(ip, t) and (h, u.lower(), ip) not in trip_b for h, u, ip, t in zip(L.host, L.tuser, L.ipn, L.t)]
F = ua[ua.code=='4625'].copy()
F['D'] = [attacker_ip(ip, t) for ip, t in zip(F.ipn, F.t)]
dlogon = set(zip(L[L.D].host, L[L.D].tlogonid.str.lower()))
s1a['lid'] = s1a.logonid.str.lower()
for g, h, lid in zip(s1a.guid, s1a.host, s1a.lid):
    if (h, lid) in dlogon: setT(g, 'S', 'in attacker logon session')

# ---------- tiers for every attack-day process ----------
dhosts = {by_guid.host[g] for g in tier}   # r2: process-level evidence only
inbound = ({h for h,_ in dlogon} | set(F[F.D].host)) - dhosts
def rec_tier(g, h, t):
    if g in tier: return tier[g]
    if t < cutoff: return 'B'
    return 'BL' if h not in dhosts else 'U'
s1a['tier'] = [rec_tier(g,h,t) for g,h,t in zip(s1a.guid, s1a.host, s1a.t)]
s1a['why'] = s1a.guid.map(why).fillna('')
s1b['tier'] = 'B'; s1b['why'] = ''

# ---------- label-agnostic PT sessions ----------
def pt_sessions(df):
    df = df.sort_values('t'); created = dict(zip(df.guid, df.t)); sess = {}; last_new = {}; sid = 0; root = {}
    for g, pg, t, img in zip(df.guid, df.pguid, df.t, df.image.map(base)):
        if pg in created and (t - created[pg]).total_seconds() <= 60 and pg in sess:
            sess[g] = sess[pg]; continue
        ln = last_new.get(pg)
        if ln and ln[0] == img and (t - ln[1]).total_seconds() <= 30:
            sess[g] = ln[2]; last_new[pg] = (img, t, ln[2]); continue
        sid += 1; sess[g] = sid; root[sid] = (img, base(df.pimage[df.guid==g].iloc[0]) if False else None); last_new[pg] = (img, t, sid)
    return sess
rows = []
for part, df in (('attack', s1a), ('benign', s1b)):
    for h, dh in df.groupby('host'):
        sm = pt_sessions(dh)
        dh = dh.assign(sid=dh.guid.map(sm))
        for sid, g in dh.groupby('sid'):
            tiers = set(g.tier)
            lab = 'malicious' if tiers & {'D','S'} else 'U' if 'U' in tiers else 'BL' if 'BL' in tiers else 'benign'
            g0 = g.sort_values('t').iloc[0]
            rows.append(dict(variant=v, part=part, host=h, sid=f'{part[0]}{h}-{sid}', label=lab, n_procs=len(g),
                             n_D=int((g.tier=='D').sum()), n_S=int((g.tier=='S').sum()), root_image=base(g0.image),
                             root_parent=base(g0.pimage), start=str(g.t.min()), end=str(g.t.max()),
                             supplied_any=int((g.mal=='1').any()) if part=='attack' else 0, inbound_only=int(h in inbound) if part=='attack' else 0,
                             guids=' '.join(g.guid)))
pt = pd.DataFrame(rows)
pt.to_csv(os.path.join(OUT, 'pt_sessions.csv.gz'), index=False)
pd.concat([s1a, s1b])[['host','ts','guid','pguid','image','tier','why','mal']].to_csv(os.path.join(OUT,'proc_labels.csv.gz'), index=False)

# ---------- LS and FB sessions ----------
Lb = ub[(ub.code=='4624') & (ub.ltype.isin(['3','10']))].copy(); Lb['D'] = False
lrows = []
for part, d in (('attack', L), ('benign', Lb)):
    for (h, lid), g in d.groupby(['host', d.tlogonid.str.lower()]):
        t = g.t.min(); isD = bool(g.D.any())
        lab = 'malicious' if isD else 'benign' if part=='benign' or t < cutoff else 'BL' if h not in dhosts else 'U'
        lrows.append(dict(variant=v, part=part, host=h, lid=lid, label=lab, user=g.tuser.iloc[0], ltype=g.ltype.iloc[0],
                          ip=g.ipn.iloc[0] if 'ipn' in g else nip(g.ip.iloc[0]), authpkg=g.authpkg.iloc[0], start=str(t), n_4624=len(g)))
ls = pd.DataFrame(lrows); ls.to_csv(os.path.join(OUT,'ls_sessions.csv.gz'), index=False)
Fb = ub[ub.code=='4625'].copy(); Fb['D'] = False; Fb['ipn'] = Fb.ip.map(nip)
frows = []
for part, d in (('attack', F), ('benign', Fb)):
    for (h, ip, u), g in d.sort_values('t').groupby(['host','ipn', d.tuser.str.lower()]):
        b = (g.t.diff() > pd.Timedelta(minutes=5)).cumsum()
        for _, gg in g.groupby(b):
            t = gg.t.min(); isD = bool(gg.D.any())
            lab = 'malicious' if isD else 'benign' if part=='benign' or t < cutoff else 'BL' if h not in dhosts else 'U'
            frows.append(dict(variant=v, part=part, host=h, ip=ip, user=u, label=lab, n=len(gg), start=str(t)))
fb = pd.DataFrame(frows, columns=['variant','part','host','ip','user','label','n','start']); fb.to_csv(os.path.join(OUT,'fb_sessions.csv.gz'), index=False)

# ---------- QA ----------
qa['proc_tiers_attack'] = s1a.tier.value_counts().to_dict()
qa['pt_labels'] = pt.groupby(['part','label']).size().to_dict()
qa['ls_labels'] = ls.groupby(['part','label']).size().to_dict()
qa['fb_labels'] = fb.groupby(['part','label']).size().to_dict() if len(fb) else {}
qa['d_hosts'] = sorted(dhosts); qa['inbound_only_hosts'] = sorted(inbound)
# action coverage: successful actions with a Windows c2 host or Windows target
def dtimes(h):
    gs = [g for g,t in tier.items() if t=='D' and by_guid.host.get(g)==h]
    ts = list(by_guid.t[gs]) + list(L[(L.D)&(L.host==h)].t) + list(F[(F.D)&(F.host==h)].t)
    return pd.Series(sorted(ts), dtype='datetime64[ns, UTC]')
cov = []; cache = {}
for a in A:
    if a.get('action_outcome') != 'SUCCESSFUL': continue
    c = a.get('c2_info') or {}; tg = (a.get('action_info') or {}).get('target'); tg = tg.get('host') if isinstance(tg, dict) else tg
    h = IP2H.get(c.get('session_host')) or IP2H.get(str(tg))
    if not h: continue
    ts = cache.setdefault(h, dtimes(h))
    hit = bool(((ts >= a['t0'] - pd.Timedelta(minutes=1)) & (ts <= a['t1'] + pd.Timedelta(minutes=15))).any())
    cov.append(dict(action=a.get('action_uid') or a.get('action_category'), host=h, hit=hit))
cv = pd.DataFrame(cov)
qa['action_coverage'] = dict(n=len(cv), mapped=int(cv.hit.sum()) if len(cv) else 0,
                             unmapped=cv[~cv.hit].groupby(['host','action']).size().to_dict() if len(cv) else {})
qa['action_coverage']['unmapped'] = {f'{k[0]}|{k[1]}': int(n) for k,n in qa['action_coverage']['unmapped'].items()}
for k in ('pt_labels','ls_labels','fb_labels'): qa[k] = {f'{a}|{b}': int(n) for (a,b), n in qa[k].items()}
json.dump(qa, open(os.path.join(OUT,'qa.json'),'w'), indent=1, default=str)
print(json.dumps({k: qa[k] for k in ['pt_labels','ls_labels','fb_labels','proc_tiers_attack','action_coverage']}, default=str)[:1500])
