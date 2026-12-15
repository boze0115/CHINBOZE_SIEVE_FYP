"""P3 M6 per-event units (PT): one Sysmon process creation (S1) in a Phase 1 process-tree session, with its own
process-level features only (section 1: path class, integrity, account, flags, command stats, its own Sysmon
activity; no tree/session features, no rarity). Label = the process's own Phase 1 tier (r2.3a). Helper functions
are taken from features_v9.py itself so definitions match the session features exactly.
Usage: python3 events_v9.py <variant>   -> cache/pt_events_v<v>.pkl"""
import os, sys, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); FV = os.path.join(H, '..', '05_features', 'features_v9.py'); v = int(sys.argv[1])
g = {'__file__': FV, '__name__': 'fv_helpers'}; argv = sys.argv; sys.argv = ['features_v9.py', str(v)]
exec(open(FV).read().split('# ---------------- PT')[0], g); sys.argv = argv
rd, pclass, entropy, FLAGS, IPV4, PORTS, LAB = g['rd'], g['pclass'], g['entropy'], g['FLAGS'], g['IPV4'], g['PORTS'], g['LAB']
pt = pd.read_csv(f'{LAB}/v{v}/pt_sessions.csv.gz', dtype=str, keep_default_na=False)
procs = []
for part in ('benign', 'attack'):
    p = rd(part, 'proc.csv.gz'); p = p[p.src == 'S1'].drop_duplicates(['host', 'ts', 'guid', 'image', 'cmd']); p['part'] = part; procs.append(p)
P = pd.concat(procs); act = pd.concat([rd(x, 'act.csv.gz').assign(part=x) for x in ('benign', 'attack')])
ACT = ['n_net', 'n_net_ext', 'n_dport', 'n_file', 'n_file_exe', 'n_file_temp', 'n_reg', 'n_reg_persist', 'n_dns', 'n_dns_distinct', 'n_access_lsass', 'n_remthread', 'n_pipe']
for c in ACT: act[c] = pd.to_numeric(act[c])
act = act.drop_duplicates(['part', 'host', 'guid']).set_index(['part', 'host', 'guid'])
m = pt[['part', 'host', 'sid', 'guids']].assign(guid=pt.guids.str.split(' ')).explode('guid').drop(columns='guids')
P = P.merge(m, on=['part', 'host', 'guid'], how='inner').drop_duplicates(['part', 'host', 'guid'])     # same as features_v9
tl = pd.read_csv(f'{LAB}/v{v}/proc_labels.csv.gz', dtype=str, keep_default_na=False)[['host', 'guid', 'tier']].drop_duplicates(['host', 'guid'])
P = P.merge(tl, on=['host', 'guid'], how='left'); P['tier'] = P.tier.fillna('NA')
il = P.integrity.str.lower(); ul = P.user.str.lower()
E = pd.DataFrame({'variant': v, 'part': P.part.values, 'host': P.host.values, 'sid': P.sid.values, 'tier': P.tier.values,
                  'E_pclass': P.image.map(pclass).values,
                  'E_il': np.where(il.isin(['system', 'high', 'medium']), il, 'other'),
                  'E_acct': np.where(ul == 'nt authority\\system', 'system', np.where(ul.isin(['nt authority\\local service', 'nt authority\\network service']), 'service', 'user')),
                  'E_unsigned': ((P.company == '') & (P.descr == '')).astype(np.int8).values,
                  'E_cmd_len': P.cmd.str.len().values, 'E_cmd_entropy': P.cmd.map(entropy).values,
                  'E_n_ip_literals': P.cmd.map(lambda c: len(IPV4.findall(c))).values, 'E_n_portspec': P.cmd.str.count(PORTS).values})
for k, rx in FLAGS.items(): E['E_flag_' + k] = P.cmd.str.contains(rx).astype(np.int8).values
A = act.reindex(pd.MultiIndex.from_arrays([P.part, P.host, P.guid]))
for c in ACT: E['E_act_' + c[2:]] = A[c].fillna(0).values.astype(np.float32)
E.to_pickle(os.path.join(H, 'cache', f'pt_events_v{v}.pkl'))
print(v, len(E), E.tier.value_counts().to_dict(), flush=True)
