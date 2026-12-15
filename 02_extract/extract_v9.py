"""V9 stage E: one-pass extraction of AInception SL300 into compact tables (label-agnostic).
Usage: python extract_v9.py <variant> <benign|attack>
Reads raw logs/benign_days (clean) or labelled_logs/attack (clean; keeps supplied 'malicious' for the baseline only).
Writes ../03_tables/v<v>/<part>/: proc.csv.gz (Sysmon 1 + Security 4688), act.csv.gz (per-process Sysmon activity
aggregates), auth.csv.gz (Security logon/credential/share/service events + System 7045), meta.json.
Scope: 26 Windows hosts (mail excluded). Nothing here uses labels except copying the supplied flag on attack day."""
import os, sys, json, zipfile, gzip, csv, time, collections, re
DATA = os.environ.get('AINCEPTION_DIR', r'D:\Asia Pasific\Y3S2\AInception')
HOSTS = ['dc','media','apps','ca','rootca','mailrelay'] + [f'hq{i:02d}' for i in range(1,21)]
v, part = int(sys.argv[1]), sys.argv[2]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '03_tables', f'v{v}', part)
os.makedirs(out, exist_ok=True)
AUTH = {'4624','4625','4634','4647','4648','4672','4768','4769','4771','4776','5140','5145','4697','4698','4720','4732','4728','1102','7045'}
INT = re.compile(r'^(10\.|127\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|::1|fe80|0:0:0|::ffff:192\.168\.)')
EXE = ('.exe','.dll','.ps1','.bat','.vbs','.js','.hta','.scr','.sys','.cmd')
def hx(x):
    try: return int(x,16) if isinstance(x,str) and x.lower().startswith('0x') else int(x)
    except: return ''
zf = zipfile.ZipFile(f'{DATA}/SL300_variant_{v}.zip')
P = ['host','ts','src','guid','pguid','pid','ppid','image','pimage','cmd','pcmd','user','integrity','logonid','ofn','company','descr','curdir','tok_elev','mal']
A = ['host','guid','first','last','n_net','n_net_ext','n_dport','n_file','n_file_exe','n_file_temp','n_reg','n_reg_persist','n_dns','n_dns_distinct','n_access','n_access_lsass','n_remthread','n_pipe','n_other','mal_any']
U = ['host','ts','code','tuser','tdomain','tlogonid','ltype','ip','port','authpkg','lproc','wks','suser','slogonid','status','svc','svcpath','share','relname','elevated','mal']
fp, fa, fu = (gzip.open(os.path.join(out,n),'wt',newline='') for n in ('proc.csv.gz','act.csv.gz','auth.csv.gz'))
wp, wa, wu = csv.writer(fp), csv.writer(fa), csv.writer(fu)
wp.writerow(P); wa.writerow(A); wu.writerow(U)
meta = dict(variant=v, part=part, hosts={}, bad_lines=0)
t0 = time.time()
for h in HOSTS:
    fn = f'variant{v}/logs/benign_days/{h}.ecslogs' if part=='benign' else f'variant{v}/labelled_logs/bnhq{v}/attack/{h}.ecslogs'
    act = {}; n = bad = 0; codes = collections.Counter()
    for line in zf.open(fn):
        n += 1
        try: r = json.loads(line)
        except Exception: bad += 1; continue
        w = r.get('winlog'); ev = r.get('event')
        if not isinstance(w, dict) or not isinstance(ev, dict): bad += 1; continue
        ed = w.get('event_data') if isinstance(w.get('event_data'), dict) else {}
        ch = w.get('channel') or ''; c = str(ev.get('code')); ts = r.get('@timestamp') or ''
        mal = r.get('malicious','') if part=='attack' else ''
        sysm = ch.startswith('Microsoft-Windows-Sysmon')
        codes[('S' if sysm else ch[:3]) + c] += 1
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
            if mal == 1: a['mal'] = 1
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
        elif (ch=='Security' and c in AUTH) or (ch=='System' and c=='7045'):
            wu.writerow([h,ts,c,ed.get('TargetUserName',''),ed.get('TargetDomainName',''),ed.get('TargetLogonId',''),ed.get('LogonType',''),
                         ed.get('IpAddress',''),ed.get('IpPort',''),ed.get('AuthenticationPackageName',''),(ed.get('LogonProcessName') or '').strip(),
                         ed.get('WorkstationName',''),ed.get('SubjectUserName',''),ed.get('SubjectLogonId',''),ed.get('Status') or ed.get('FailureReason',''),
                         ed.get('ServiceName',''),(ed.get('ImagePath') or ed.get('ServiceFileName') or '')[:300],ed.get('ShareName',''),
                         (ed.get('RelativeTargetName') or '')[:200],ed.get('ElevatedToken',''),mal])
    for g,a in act.items():
        wa.writerow([h,g,a['first'],a['last'],a['net'],a['net_ext'],len(a['dports']),a['file'],a['file_exe'],a['file_temp'],a['reg'],a['reg_p'],
                     a['dns'],len(a['dnsq']),a['acc'],a['acc_lsass'],a['rt'],a['pipe'],a['other'],a['mal']])
    meta['hosts'][h] = dict(lines=n, bad=bad, codes=dict(codes.most_common(40)))
    meta['bad_lines'] += bad
    print(f'v{v} {part} {h}: {n} lines, {bad} bad, {time.time()-t0:.0f}s', flush=True)
for f in (fp,fa,fu): f.close()
meta['seconds'] = round(time.time()-t0)
json.dump(meta, open(os.path.join(out,'meta.json'),'w'), indent=1)
print('DONE', meta['seconds'], 's')
