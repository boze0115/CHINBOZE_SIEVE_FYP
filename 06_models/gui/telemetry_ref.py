"""P3 Stage 3b-r1 (D1.2a telemetry check): the AInception benign WORKSTATION profile, computed once and written to a hashed file.
Scope: workstation hosts hq01-hq20, benign days, all 8 variants; one profile per (variant, host). Reads only the frozen
extraction outputs of extract_v9.py: 03_tables/v*/benign/meta.json (per-host event-code counts; 'S<n>' = Sysmon event ID n),
proc.csv.gz (process rows) and act.csv.gz (per-process Sysmon activity aggregates). No label, score or model is read.
  sysmon   : per Sysmon event ID, the pooled share of all Sysmon events (all workstation profiles together) and the 5th-95th
             percentile range of the per-profile shares (numpy.percentile, linear; a profile without the ID counts as 0)
  activity : share of Sysmon-1 process rows (unique host + process guid) with at least one DNS / file / registry / network event
             (act.csv.gz n_dns / n_file / n_reg / n_net > 0), pooled and the same 5th-95th percentile range
  security 4688 rows with a command line (must stay 0)
Output: gui/telemetry_ref.json with the SHA-256 of every input; nothing is typed by hand.
  python gui/telemetry_ref.py          -> gui/telemetry_ref.json (prints its SHA-256)"""
import os, sys, json, glob, hashlib, collections, numpy as np, pandas as pd
TR_GUI = os.path.dirname(os.path.abspath(__file__)); TR_V9 = os.path.dirname(os.path.dirname(TR_GUI))
TR_HOSTS = [f'hq{i:02d}' for i in range(1, 21)]
TR_ACT = {'dns': 'n_dns', 'file': 'n_file', 'registry': 'n_reg', 'network': 'n_net'}
def tr_sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def tr_rel(p): return os.path.relpath(p, TR_V9).replace(os.sep, '/')
tr_dirs = sorted(glob.glob(os.path.join(TR_V9, '03_tables', 'v*', 'benign')), key=lambda p: int(p.split(os.sep)[-2][1:]))
if len(tr_dirs) != 8: sys.exit(f'STOP: expected 8 benign table folders (v2, v4-v10), found {len(tr_dirs)}')
tr_inputs, tr_eid, tr_actp, tr_tot = {}, [], [], dict(sysmon=collections.Counter(), procs=0, act=collections.Counter())
tr_4688rows = tr_4688cmd = 0
for d in tr_dirs:
    v = int(d.split(os.sep)[-2][1:]); mp, pp, ap = (os.path.join(d, f) for f in ('meta.json', 'proc.csv.gz', 'act.csv.gz'))
    for p in (mp, pp, ap): tr_inputs[tr_rel(p)] = tr_sha(p)
    m = json.load(open(mp)); assert m['part'] == 'benign', mp
    pr = pd.read_csv(pp, dtype=str, keep_default_na=False, usecols=['host', 'src', 'guid', 'cmd']); pr = pr[pr.host.isin(TR_HOSTS)]
    s4 = pr[pr.src == '4688']; tr_4688rows += len(s4); tr_4688cmd += int((s4.cmd != '').sum())
    s1 = pr[pr.src == 'S1'].drop_duplicates(['host', 'guid'])
    ac = pd.read_csv(ap, dtype=str, keep_default_na=False, usecols=['host', 'guid'] + list(TR_ACT.values()))
    ac = ac[ac.host.isin(TR_HOSTS)].drop_duplicates(['host', 'guid'])
    for c in TR_ACT.values(): ac[c] = pd.to_numeric(ac[c])
    s1 = s1.merge(ac, on=['host', 'guid'], how='left').fillna({c: 0 for c in TR_ACT.values()})
    for h in TR_HOSTS:
        codes = m['hosts'].get(h, {}).get('codes', {}); sc = {int(k[1:]): int(n) for k, n in codes.items() if k.startswith('S') and k[1:].isdigit()}
        if sum(sc.values()): tr_eid.append(dict(variant=v, host=h, total=sum(sc.values()), counts=sc)); tr_tot['sysmon'].update(sc)
        g = s1[s1.host == h]
        if len(g):
            row = dict(variant=v, host=h, procs=len(g)); tr_tot['procs'] += len(g)
            for k, c in TR_ACT.items(): n = int((g[c] > 0).sum()); row[k] = n; tr_tot['act'][k] += n
            tr_actp.append(row)
def tr_rng(x): return dict(p05=float(np.percentile(x, 5)), p95=float(np.percentile(x, 95)))
tot = sum(tr_tot['sysmon'].values()); eids = sorted(tr_tot['sysmon'], key=lambda e: -tr_tot['sysmon'][e])
TR_OUT = dict(kind='P3 Stage 3b-r1 telemetry reference (D1.2a): AInception benign WORKSTATION profile',
              scope='workstation hosts hq01-hq20, benign days, all 8 variants; one profile per (variant, host)',
              percentiles='5th-95th percentile over the per-(variant, host) profiles, numpy.percentile (linear); a profile without an event ID counts as share 0',
              sysmon_profiles=len(tr_eid), sysmon_total=tot,
              sysmon=[dict(eid=e, count=tr_tot['sysmon'][e], share=tr_tot['sysmon'][e] / tot, **tr_rng([p['counts'].get(e, 0) / p['total'] for p in tr_eid])) for e in eids],
              activity_profiles=len(tr_actp), process_rows=tr_tot['procs'],
              activity=[dict(kind=k, column=c, rows_with=tr_tot['act'][k], share=tr_tot['act'][k] / tr_tot['procs'], **tr_rng([p[k] / p['procs'] for p in tr_actp])) for k, c in TR_ACT.items()],
              security_4688_process_rows=tr_4688rows, security_4688_rows_with_command_line=tr_4688cmd,
              script_sha256=tr_sha(os.path.abspath(__file__)), inputs_sha256=tr_inputs)
tr_path = os.path.join(TR_GUI, 'telemetry_ref.json'); json.dump(TR_OUT, open(tr_path, 'w'), indent=1)
print(f"profiles: sysmon {TR_OUT['sysmon_profiles']}, activity {TR_OUT['activity_profiles']}; Sysmon events {tot:,}; process rows {tr_tot['procs']:,}; "
      f"4688 rows {tr_4688rows:,} (with command line {tr_4688cmd})")
for r in TR_OUT['sysmon']: print(f"  EID {r['eid']:>3}  {r['count']:>10,}  share {r['share']:.6f}  p05-p95 [{r['p05']:.6f}, {r['p95']:.6f}]")
for r in TR_OUT['activity']: print(f"  {r['kind']:<9} {r['rows_with']:>10,}  share {r['share']:.6f}  p05-p95 [{r['p05']:.6f}, {r['p95']:.6f}]")
print('telemetry_ref.json SHA-256', tr_sha(tr_path))
