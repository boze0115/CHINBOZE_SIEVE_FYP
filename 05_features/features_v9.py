"""V9 Phase 2: session features exactly as P2_PLAN.md (r0 + r1). Usage: python features_v9.py <variant>
Writes out/v<v>/{pt,ls,fb}.csv.gz. Columns: META (never features), TOK_ (raw tokens for fold-wise rarity, never
features directly), F_ (features). A denylist guard fails the run if any F_ column matches a banned pattern."""
import os, sys, re, math, collections
import pandas as pd, numpy as np
H=os.path.dirname(os.path.abspath(__file__)); TAB=os.path.join(H,'..','03_tables'); LAB=os.path.join(H,'..','04_labels','out')
v=int(sys.argv[1]); OUT=os.path.join(H,'out',f'v{v}'); os.makedirs(OUT,exist_ok=True)
def rd(p,n): return pd.read_csv(os.path.join(TAB,f'v{v}',p,n),dtype=str,keep_default_na=False)
base=lambda p: str(p).replace('"','').split('\\')[-1].lower()
ROLE=lambda h: 'dc' if h=='dc' else 'workstation' if h.startswith('hq') else 'server'
def pclass(p):
    p=str(p).lower().replace('"','')
    if re.search(r'\\(temp|appdata|programdata|users|test|vmtools)\\',p): return 'writable'
    if '\\windows\\system32\\' in p or '\\windows\\syswow64\\' in p: return 'sys32'
    if '\\windows\\' in p: return 'winother'
    if '\\program files' in p: return 'progfiles'
    return 'other'
FAM={'shell':{'cmd.exe','powershell.exe','pwsh.exe','wscript.exe','cscript.exe','mshta.exe'},
     'discovery':{'net.exe','net1.exe','ipconfig.exe','whoami.exe','nltest.exe','tasklist.exe','netstat.exe','arp.exe','route.exe','nslookup.exe','ping.exe','systeminfo.exe','quser.exe','qwinsta.exe','hostname.exe'},
     'syschange':{'netsh.exe','reg.exe','sc.exe','schtasks.exe','wmic.exe','bcdedit.exe','vssadmin.exe','wevtutil.exe'},
     'proxyexec':{'rundll32.exe','regsvr32.exe','certutil.exe','bitsadmin.exe','msiexec.exe','installutil.exe','regasm.exe'}}
SVCHOST={'services.exe','svchost.exe'}; OFFICE={'winword.exe','excel.exe','powerpnt.exe','outlook.exe','firefox.exe','msedge.exe','chrome.exe','iexplore.exe'}
def rclass(pimg_full, observed):
    b=base(pimg_full)
    if b in SVCHOST: return 'svc'
    if b=='explorer.exe': return 'explorer'
    if b in OFFICE: return 'office_browser'
    if b in FAM['shell']: return 'script'
    if b=='wmiprvse.exe': return 'wmi'
    if pclass(pimg_full)=='writable': return 'writable_bin'
    return 'other_observed' if observed else 'other_unobserved'
def entropy(s):
    if not s: return 0.0
    c=collections.Counter(s); n=len(s); return -sum(k/n*math.log2(k/n) for k in c.values())
IPV4=re.compile(r'\b\d{1,3}(?:\.\d{1,3}){3}\b'); PORTS=re.compile(r'(-p\s*\d+[-,]\d+|-p\d+[-,]\d+|\bports?\b)',re.I)
FLAGS={'enc':re.compile(r'-e(nc|ncodedcommand)?\s+[A-Za-z0-9+/=]{20,}',re.I),'download':re.compile(r'(https?://|invoke-webrequest|downloadstring|downloadfile|\bwget\b|\bcurl\b)',re.I),
       'hidden':re.compile(r'(-w(indowstyle)?\s+hidden|-nop\b|-noprofile)',re.I),'adminshare':re.compile(r'\\\\[^\\]+\\(admin\$|c\$)',re.I),
       'regsave':re.compile(r'reg(\.exe)?\s+save\s',re.I),'firewall':re.compile(r'advfirewall|firewall\s+set',re.I),'archive':re.compile(r'(compress-archive|expand-archive|\.zip\b)',re.I)}
def template(c):
    c=str(c).lower(); c=re.sub(r'\{[0-9a-f-]{36}\}','<guid>',c); c=IPV4.sub('<ip>',c); c=re.sub(r'0x[0-9a-f]+','<hex>',c); c=re.sub(r'\d+','<n>',c)
    return c[:200]
def acct(u):
    u=str(u).lower()
    if u.endswith('$'): return 'machine'
    if 'anonymous' in u: return 'anonymous'
    if u in ('administrator','localadministrator','domainadministrator'): return 'admin'
    if u in ('system','local service','network service') or u.startswith(('dwm-','umfd-')): return 'service'
    if u in ('','-'): return 'none'
    return 'user'
def srcclass(ip):
    ip=str(ip).replace('::ffff:','')
    if ip in ('::1','127.0.0.1'): return 'loopback'
    if ip.startswith('fe80'): return 'linklocal'
    if ip in ('','-'): return 'none'
    if ip.startswith('192.168.3.'): return 'ws_subnet'
    if ip.startswith('192.168.4.'): return 'srv_subnet'
    return 'other_subnet'
def family_pt(cmds, imgs):
    c=' '.join(cmds).lower(); s=set(imgs)
    if 'admin$\\__' in c or ('services.exe' in s and 'invoke-webrequest' in c): return 'initial_access'
    if 'ransom' in c or 'wiper' in c: return 'impact'
    if ('reg.exe' in s and ' save ' in c) or 'l_test' in c: return 'credential_access'
    if '--zipfilename' in c or 'sharphound' in c or 'bloodhound' in c: return 'ad_discovery'
    if 'responder' in c: return 'responder'
    if s & {'nmap.exe','vcredist_x86.exe','winpcap-nmap-4.12.exe'} or 'nmap' in c: return 'tool_staging_scan'
    if 'compress-archive' in c: return 'collection'
    if 'advfirewall' in c: return 'defense_evasion'
    if s <= {'ping.exe'}: return 'ping_sweep'
    if s & FAM['discovery']: return 'discovery'
    if s & FAM['shell']: return 'shell_other'
    return 'other'

# ---------------- PT ----------------
pt=pd.read_csv(f'{LAB}/v{v}/pt_sessions.csv.gz',dtype=str,keep_default_na=False)
procs=[]
for part in ('benign','attack'):
    p=rd(part,'proc.csv.gz'); p=p[p.src=='S1'].drop_duplicates(['host','ts','guid','image','cmd']); p['part']=part; procs.append(p)
P=pd.concat(procs); act=pd.concat([rd(x,'act.csv.gz').assign(part=x) for x in ('benign','attack')])
ACT=['n_net','n_net_ext','n_dport','n_file','n_file_exe','n_file_temp','n_reg','n_reg_persist','n_dns','n_dns_distinct','n_access_lsass','n_remthread','n_pipe']
for c in ACT: act[c]=pd.to_numeric(act[c])
act=act.drop_duplicates(['part','host','guid']).set_index(['part','host','guid'])
m=pt[['part','host','sid','guids']].assign(guid=pt.guids.str.split(' ')).explode('guid').drop(columns='guids')
P=P.merge(m,on=['part','host','guid'],how='inner').drop_duplicates(['part','host','guid'])
P['t']=pd.to_datetime(P.ts,utc=True,format='ISO8601'); P['img']=P.image.map(base); P['pc']=P.image.map(pclass)
for f,s in FAM.items(): P['fam_'+f]=P.img.isin(s).astype(int)
P['clen']=P.cmd.str.len(); P['cent']=P.cmd.map(entropy)
for k,rx in FLAGS.items(): P['fl_'+k]=P.cmd.str.contains(rx).astype(int)
P['n_ip']=P.cmd.map(lambda c: len(IPV4.findall(c))); P['n_portspec']=P.cmd.str.count(PORTS)
il=P.integrity.str.lower(); P['il_system']=(il=='system').astype(int); P['il_high']=(il=='high').astype(int); P['il_medium']=(il=='medium').astype(int)
ul=P.user.str.lower(); P['ac_system']=(ul=='nt authority\\system').astype(int); P['ac_service']=ul.isin(['nt authority\\local service','nt authority\\network service']).astype(int)
P['ac_user']=1-P.ac_system-P.ac_service; P['unsigned']=((P.company=='')&(P.descr=='')).astype(int)
A=act.reindex(pd.MultiIndex.from_arrays([P.part,P.host,P.guid]))
for c in ACT: P['a_'+c[2:]]=A[c].fillna(0).values
P['templ']=P.cmd.map(template); P['art']=P.cmd.str.contains('cratebot',case=False).astype(int)
allg=set(P.guid); P['pobs']=P.pguid.isin(allg)
P=P.sort_values('t'); G=P.groupby(['part','host','sid'],sort=False)
agg=G.agg(n=('guid','size'),t0=('t','min'),t1=('t','max'),n_images=('img','nunique'),clm=('clen','mean'),clx=('clen','max'),cex=('cent','max'),
          nip=('n_ip','sum'),nps=('n_portspec','sum'),uns=('unsigned','mean'),ils=('il_system','mean'),ilh=('il_high','mean'),ilm=('il_medium','mean'),
          acs=('ac_system','mean'),acv=('ac_service','mean'),acu=('ac_user','mean'),art=('art','max'),
          **{f'pc_{k}':('pc',lambda s,k=k:(s==k).mean()) for k in ('sys32','winother','progfiles','writable','other')},
          **{f'nf_{f}':('fam_'+f,'sum') for f in FAM}, **{f'fl_{k}':('fl_'+k,'max') for k in FLAGS},
          **{f'a_{c[2:]}':('a_'+c[2:],'sum') for c in ACT},
          r_pimage=('pimage','first'),r_pobs=('pobs','first'))
tok=G.agg(TOK_images=('img',' '.join),TOK_templates=('templ','\t'.join))
F=agg.join(tok).reset_index()
# tree shape inside a session
par=dict(zip(zip(P.part,P.host,P.guid),P.pguid)); sidof=dict(zip(zip(P.part,P.host,P.guid),P.sid))
dep={}; ch=collections.Counter()
for (pa,h,g),pg in par.items():
    if (pa,h,pg) in sidof and sidof[(pa,h,pg)]==sidof[(pa,h,g)]: ch[(pa,h,pg)]+=1
def depth(key):
    d=0; pa,h,g=key
    while d<60:
        pg=par.get((pa,h,g))
        if (pa,h,pg) not in sidof or sidof[(pa,h,pg)]!=sidof[(pa,h,g)]: break
        g=pg; d+=1
    return d
P['dep']=[depth(k) for k in zip(P.part,P.host,P.guid)]; P['nch']=[ch.get(k,0) for k in zip(P.part,P.host,P.guid)]
sh=P.groupby(['part','host','sid']).agg(dep=('dep','max'),mch=('nch','max')).reset_index(); F=F.merge(sh,on=['part','host','sid'])
cm=P.groupby(['part','host','sid']).cmd.apply(lambda s: ' || '.join(x[:200] for x in s.head(6))).rename('TOK_cmd_concat').reset_index(); F=F.merge(cm,on=['part','host','sid'])
fams=P.groupby(['part','host','sid']).apply(lambda g: family_pt(list(g.cmd),list(g.img))).rename('fam').reset_index(); F=F.merge(fams,on=['part','host','sid'])
dur=(F.t1-F.t0).dt.total_seconds()
O=pd.DataFrame({'part':F.part,'host':F.host,'sid':F.sid,'role':F.host.map(ROLE),'fam':F.fam,'is_artefact':F.art,
   'F_log_nprocs':np.log1p(F.n),'F_depth':F.dep,'F_max_children':F.mch,'F_n_images':F.n_images,
   'F_rootparent':[rclass(p,o) for p,o in zip(F.r_pimage,F.r_pobs)],'F_log_duration':np.log1p(dur),'F_procs_per_min':F.n/(dur/60+1),
   'F_cmd_len_mean':F.clm,'F_cmd_len_max':F.clx,'F_cmd_entropy_max':F.cex,'F_n_ip_literals':F.nip,'F_n_portspec':F.nps,'F_share_unsigned':F.uns,
   'F_share_il_system':F.ils,'F_share_il_high':F.ilh,'F_share_il_medium':F.ilm,'F_share_acct_system':F.acs,'F_share_acct_service':F.acv,'F_share_acct_user':F.acu})
for k in ('sys32','winother','progfiles','writable','other'): O['F_share_path_'+k]=F['pc_'+k]
for f in FAM: O['F_n_'+f]=F['nf_'+f]
for k in FLAGS: O['F_any_'+k]=F['fl_'+k]
for c in ACT: O['F_act_'+c[2:]]=F['a_'+c[2:]]
for c in ('TOK_images','TOK_templates','TOK_cmd_concat'): O[c]=F[c]
O=O.merge(pt[['part','host','sid','variant','label','start','supplied_any','inbound_only']],on=['part','host','sid'],how='left')
O.to_csv(os.path.join(OUT,'pt.csv.gz'),index=False); PTF=O
print('PT',len(O),O.groupby(['part','label']).size().to_dict(),flush=True)

# ---------------- LS ----------------
ls=pd.read_csv(f'{LAB}/v{v}/ls_sessions.csv.gz',dtype=str,keep_default_na=False)
U=pd.concat([rd(x,'auth.csv.gz').assign(part=x) for x in ('benign','attack')]).drop_duplicates(['part','host','ts','code','tlogonid','ip','tuser'])
U['t']=pd.to_datetime(U.ts,utc=True,format='ISO8601'); U['lid']=U.tlogonid.str.lower(); U['slid']=U.slogonid.str.lower(); U['ipn']=U.ip.str.replace('::ffff:','')
L=U[(U.code=='4624')&U.ltype.isin(['3','10'])].copy().sort_values('t').reset_index(drop=True)
L['ukey']=L.tuser.str.lower(); L['fanout']=1
for (u,ip),g in L.groupby(['ukey','ipn']):
    if ip in ('','-','::1','127.0.0.1') or ip.startswith('fe80'): continue
    ts=(g.t.astype('int64')//10**9).values; hs=g.host.values
    lo=np.searchsorted(ts,ts-60); hi=np.searchsorted(ts,ts+60,side='right')
    L.loc[g.index,'fanout']=[len(set(hs[a:b])) for a,b in zip(lo,hi)]
sp=U[U.code=='4672'].groupby(['part','host','slid']).size()
sh=U[U.code.isin(['5140','5145'])].copy(); sh['sh']=sh.share.str.lower().map(lambda s: 'admin' if 'admin$' in s else 'c' if 'c$' in s else 'ipc' if 'ipc$' in s else 'other')
shc=sh.groupby(['part','host','slid','sh']).size().unstack(fill_value=0) if len(sh) else pd.DataFrame()
pl=P.assign(lid=P.logonid.str.lower()).groupby(['part','host','lid']).size()
L=L.reset_index(drop=True)
Lg=L.groupby(['part','host','lid']).agg(user=('tuser','first'),ltype=('ltype','first'),authpkg=('authpkg','first'),ipn=('ipn','first'),elev=('elevated','first'),
        n4624=('code','size'),fanout=('fanout','max'),lproc=('lproc','first')).reset_index()
idx=pd.MultiIndex.from_frame(Lg[['part','host','lid']]); idx.names=['part','host','slid']
Lg['F_has_4672']=(sp.reindex(idx).fillna(0).values>0).astype(int)
for c in ['admin','c','ipc','other']: Lg['F_share_'+c]=shc[c].reindex(idx).fillna(0).values if c in shc.columns else 0
idx.names=['part','host','lid']; Lg['F_n_procs']=pl.reindex(idx).fillna(0).values
Lg['F_ltype']=Lg.ltype; Lg['F_authpkg']=Lg.authpkg.str.lower().map(lambda a: a if a in ('ntlm','kerberos','negotiate') else 'other')
Lg['F_acct']=Lg.user.map(acct); Lg['F_src']=Lg.ipn.map(srcclass); Lg['F_elevated']=(Lg.elev=='%%1842').astype(int)
Lg['F_log_n4624']=np.log1p(Lg.n4624); Lg['F_fanout']=Lg.fanout; Lg['F_lproc']=Lg.lproc.str.lower().map(lambda x: x if x in ('ntlmssp','kerberos','advapi','user32') else 'other')
Lg['role']=Lg.host.map(ROLE); Lg['fam']=Lg.F_acct+'|'+Lg.F_src
LS=Lg.merge(ls[['part','host','lid','label','variant','start']],on=['part','host','lid'],how='left').drop(columns=['user','ipn','ltype','authpkg','elev','lproc','n4624','fanout'])
LS.to_csv(os.path.join(OUT,'ls.csv.gz'),index=False); print('LS',len(LS),LS.groupby(['part','label']).size().to_dict(),flush=True)

# ---------------- FB ----------------
fb=pd.read_csv(f'{LAB}/v{v}/fb_sessions.csv.gz',dtype=str,keep_default_na=False)
Fl=U[U.code=='4625'].copy().reset_index(drop=True); Fl['ukey']=Fl.tuser.str.lower(); rows=[]
for (part,h,ip,u),g in Fl.sort_values('t').groupby(['part','host','ipn','ukey']):
    b=(g.t.diff()>pd.Timedelta(minutes=5)).cumsum()
    for _,gg in g.groupby(b):
        t0,t1=gg.t.min(),gg.t.max()
        o=Fl[(Fl.part==part)&(Fl.ipn==ip)&(Fl.t>=t0-pd.Timedelta(minutes=5))&(Fl.t<=t1+pd.Timedelta(minutes=5))] if ip not in ('','-') else gg
        rows.append(dict(part=part,host=h,ip_key=ip,user_key=u,start=str(t0),role=ROLE(h),F_log_nfail=math.log1p(len(gg)),F_n_status=gg.status.nunique(),
            F_acct=acct(u),F_src=srcclass(ip),F_authpkg=(str(gg.authpkg.iloc[0]).lower() or 'none'),F_log_duration=math.log1p((t1-t0).total_seconds()),
            F_fanout_hosts=o.host.nunique(),F_fanout_accts=o.ukey.nunique(),F_ltype=str(gg.ltype.iloc[0])))
FB=pd.DataFrame(rows)
if len(FB):
    FB=FB.merge(fb[['part','host','ip','user','start','label']].rename(columns={'ip':'ip_key','user':'user_key'}),on=['part','host','ip_key','user_key','start'],how='left')
    FB['fam']=FB.F_acct+'|'+FB.F_src; FB=FB.drop(columns=['ip_key','user_key'])
FB.to_csv(os.path.join(OUT,'fb.csv.gz'),index=False); print('FB',len(FB),FB.groupby(['part','label']).size().to_dict() if len(FB) else {})

# ---------------- denylist guard ----------------
BANNED=re.compile(r'(host|fqdn|domain|variant|ip_|_ip$|user_?name|time|hour|day|date|order|pid|guid|logonid|record|crate|vbox|wupdate|update_2|installer|hotfix|l_test|nqiwr|oxid|nmap|responder|lazagne|sharphound|crackmap|hydra|service_name|malicious|supplied)',re.I)
ALLOW={'F_n_ip_literals','F_fanout_hosts'}   # P2_PLAN 3.1 COUNT of IPv4 literals; 3.3 NUMBER of distinct destinations (fan-out). Never identities.
for name,D in (('pt',PTF),('ls',LS),('fb',FB)):
    feats=[c for c in D.columns if c.startswith('F_')]; bad=[c for c in feats if BANNED.search(c[2:]) and c not in ALLOW]
    assert not bad, f'DENYLIST VIOLATION in {name}: {bad}'
    print(name,'features',len(feats))
print('denylist guard passed')
