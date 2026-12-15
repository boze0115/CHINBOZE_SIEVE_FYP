"""P3 Stage 3b - screen 3: import VM logs (D2.4, D2.4b, D1.2a). Files (upload or folder) + the warm-up end (local time -> UTC)
go through explain.import_logs (D2.4b merge by computer name, duplicate removal, then importer.run_live). The telemetry check
compares, per host and on the warm-up portion only, the Sysmon event-ID shares and activity shares with the AInception
workstation profile in gui/telemetry_ref.json (written by gui/telemetry_ref.py; its SHA-256 is shown), flag rule D1.2b, and counts Security 4688 events carrying a command line (must be 0).
LIVE results carry no label of any kind; warm-up sessions never appear as alerts (asserted; STOP otherwise)."""
import os, re, glob, json, time, datetime as dt, collections, numpy as np, pandas as pd, streamlit as st, altair as alt
import app_lib as L
xp = L.xp
REF = os.path.join(L.GUI, 'telemetry_ref.json')
def telemetry_ref():
    r = json.load(open(REF)); return r, L.sha256(REF), L.registered('gui/telemetry_ref.json')
def _ts(x):
    try: return dt.datetime.fromisoformat(str(x).replace('Z', '+00:00'))
    except Exception:
        try: return pd.Timestamp(x).to_pydatetime()
        except Exception: return None
def telemetry_counts(folder, warm_utc):
    """D1.2a on the merged import (one <host>.ndjson per machine): per host, Sysmon event-ID counts of the WARM-UP portion only
    (@timestamp < warm-up end) and Security 4688 counts over the whole import. Reads only @timestamp, channel, event code and
    4688's CommandLine."""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, '*.ndjson'))):
        sysm, n4688, n4688c = collections.Counter(), 0, 0
        with open(f, 'rb') as fh:
            for line in fh:
                try: r = json.loads(line)
                except Exception: continue
                w = r.get('winlog') if isinstance(r.get('winlog'), dict) else {}; ev = r.get('event') if isinstance(r.get('event'), dict) else {}
                ch = w.get('channel') or ''; code = str(ev.get('code'))
                if ch.startswith('Microsoft-Windows-Sysmon') and code.isdigit():
                    t = _ts(r.get('@timestamp'))
                    if t is not None and t < warm_utc: sysm[int(code)] += 1
                elif ch == 'Security' and code == '4688':
                    n4688 += 1; ed = w.get('event_data') if isinstance(w.get('event_data'), dict) else {}
                    if (ed.get('CommandLine') or '') != '': n4688c += 1
        out[os.path.splitext(os.path.basename(f))[0]] = dict(sysmon=dict(sysm), security_4688=n4688, security_4688_with_cmd=n4688c)
    return out
ACT_COLS = {'dns': 'E_act_dns', 'file': 'E_act_file', 'registry': 'E_act_reg', 'network': 'E_act_net'}
def activity_counts(res):
    """per host: the warm-up sessions' processes (importer's per-process table) and how many have >= 1 DNS / file / registry / network event"""
    S = res['sessions']; E = res['events']; wk = set(zip(S.part[S.warmup], S.host[S.warmup], S.sid[S.warmup].astype(str))); out = {}
    W = E[[k in wk for k in zip(E.part, E.host, E.sid.astype(str))]]
    for h, g in W.groupby('host'): out[h] = dict(procs=int(len(g)), **{k: int((g[c] > 0).sum()) for k, c in ACT_COLS.items()})
    return out
LOW_N = 20
def _flag(n, s, tot, r):
    """D1.2b: expected = pooled workstation share x the host's warm-up total. expected >= 20: OFF if the import share is more than
    3x above or below the pooled share. expected < 20: 'low count (info)', unless the import count >= 20 AND the import share is
    more than 3x the reference 95th percentile (rare on AInception workstations, common here) -> OFF."""
    share, p95 = (r.get('share', 0.0), r.get('p95', 0.0)) if r else (0.0, 0.0)
    exp = share * tot; ratio = (s / share) if share > 0 else (np.inf if s > 0 else np.nan)
    if exp >= LOW_N: fl = 'OFF >3x' if (s == 0 or ratio > 3 or ratio < 1 / 3) else 'ok'
    else: fl = 'OFF >3x p95' if (n >= LOW_N and s > 3 * p95) else 'low count (info)'
    return exp, ratio, fl
def telemetry_table(tc, ac, ref):
    """one row per imported host and item: Sysmon event-ID shares (warm-up events) and activity shares (warm-up processes)
    against the pooled AInception workstation share, with the expected count and the 5th-95th percentile range beside it (D1.2b)"""
    rs = {r['eid']: r for r in ref['sysmon']}; ra = {r['kind']: r for r in ref['activity']}; rows = []
    for h in sorted(set(tc) | set(ac)):
        sm = tc.get(h, {}).get('sysmon', {}); tot = sum(sm.values())
        for e in sorted(set(rs) | set(sm), key=lambda e: (-rs[e]['share'] if e in rs else 0, e)):
            n = sm.get(e, 0); s = n / tot if tot else 0.0; r = rs.get(e, {}); exp, ratio, fl = _flag(n, s, tot, r)
            rows.append({'host': h, 'item': f'EID {e}', 'count': n, 'of': tot, 'expected': exp, 'import share': s, 'AInception share': r.get('share', 0.0),
                         'AInception p05-p95': f"{r['p05']:.4f}-{r['p95']:.4f}" if r else '-', 'ratio': ratio, 'flag': fl})
        a = ac.get(h, {}); npr = a.get('procs', 0)
        for k in ('dns', 'file', 'registry', 'network'):
            n = a.get(k, 0); s = n / npr if npr else 0.0; r = ra[k]; exp, ratio, fl = _flag(n, s, npr, r)
            rows.append({'host': h, 'item': f'{k} activity', 'count': n, 'of': npr, 'expected': exp, 'import share': s, 'AInception share': r['share'],
                         'AInception p05-p95': f"{r['p05']:.4f}-{r['p95']:.4f}", 'ratio': ratio, 'flag': fl})
    return pd.DataFrame(rows, columns=['host', 'item', 'count', 'of', 'expected', 'import share', 'AInception share', 'AInception p05-p95', 'ratio', 'flag'])
def check_live(res, queue):
    """D2.3 / D1.4: warm-up sessions are the novelty base and never alerts; returns an error text or None"""
    S = res['sessions']; bad = S[S.warmup.values & (S.tier.fillna('').astype(str).values != '')]
    if len(bad): return f'STOP: {len(bad)} warm-up session(s) carry an alert tier (e.g. {bad.host.iloc[0]} {bad.sid.iloc[0]}). The import is not shown.'
    if len(queue) and S.warmup.values[queue.row.values].any(): return 'STOP: a warm-up session appears in the alert queue. The import is not shown.'
    return None
def _files_from_folder(folder):
    fs = sorted({f for e in ('*.ndjson', '*.json', '*.ecslogs') for f in glob.glob(os.path.join(folder, e)) if os.path.isfile(f)})
    return fs
STEPS = [('parse', 'Parse', 'Winlogbeat ECS JSON -> merged per machine -> process rows and Sysmon activity'),   # L11 4b
         ('sessions', 'Sessions', 'process-tree sessions per host over the whole import'),
         ('features', 'Features', "B's 50 session features (rarity: training counts + warm-up) and M6's 28 per-process features"),   # L11b 1
         ('score', 'Score', 'B and M6 at their thresholds -> tiers HIGH / MEDIUM / LOW; warm-up sessions never alert'),
         ('explain', 'Explain', 'alert queue (tactics, severity, priority); SHAP per card when it is opened')]
def steps_html(steps):
    col = lambda v: '#6EE7B7' if v.startswith('done') else ('#5EE6F5' if v.startswith('running') else ('#FF9A85' if v.startswith('failed') else '#4B6272'))
    return ''.join(f'<div style="display:grid;grid-template-columns:40px minmax(0,1fr) minmax(120px,40%);gap:14px;align-items:center;padding:12px 14px;border-radius:8px;'
                   f'border:1px solid {"#1E3A2F" if steps[k].startswith("done") else "#1E2A35"};background:#0A1118">'
                   f'<span style="width:32px;height:32px;border-radius:50%;border:2px solid {col(steps[k])};color:{col(steps[k])};display:flex;align-items:center;justify-content:center;'
                   f'font-family:{L.MONO};font-size:13px;font-weight:600">{i + 1}</span><span style="display:flex;flex-direction:column;gap:3px"><span style="font-size:15px;font-weight:600">{t}</span>'
                   f'<span style="font-size:13px;color:#8FA3B5">{L.esc(dsc)}</span></span><span style="justify-self:end;text-align:right;font-family:{L.MONO};font-size:12px;color:{col(steps[k])}">'
                   f'{L.esc(steps[k])}</span></div>' for i, (k, t, dsc) in enumerate(STEPS))
def run_import(files, warm_utc, steps_box):
    """explain.import_logs, then explain.alert_queue; steps shown as they complete; the result goes to the server-side LIVE store"""
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d_%H%M%S'); base = os.path.join(L.CACHE, 'live', stamp); work = os.path.join(base, 'merged')
    steps = collections.OrderedDict((k, 'pending') for k, _, _ in STEPS)
    def show(): steps_box.markdown(f'<div style="display:flex;flex-direction:column;gap:10px">{steps_html(steps)}</div>', unsafe_allow_html=True)
    for k in ('parse', 'sessions', 'features', 'score'): steps[k] = 'running'
    show(); t0 = time.time()
    try: res = xp.import_logs(files, warm_utc.isoformat(), work, L.bundle())
    except Exception as e:
        for k in ('parse', 'sessions', 'features', 'score'): steps[k] = 'failed'
        show(); raise
    S = res['sessions']; m = res['merge']
    steps['parse'] = f'done: {m["events"]:,} events read, {m["duplicates"]:,} duplicates dropped, {m["unparsed"]:,} unparsed; {len(res["procs"]):,} process rows'
    steps['sessions'] = f'done: {len(S):,} sessions ({int(S.warmup.sum()):,} warm-up)'
    steps['features'] = f'done: B features for {len(res["features"]):,} sessions, M6 features for {len(res["events"]):,} processes'
    steps['score'] = f'done: tiers {", ".join(f"{k} {v}" for k, v in S.tier.replace("", "none").value_counts().items())} ({time.time() - t0:.1f} s)'
    steps['explain'] = 'running'; show()
    Q = xp.alert_queue(res, L.bundle()); L.explainer(); steps['explain'] = f'done: {len(Q)} alerts queued; SHAP explainers ready'; show()
    return dict(id=f'LIVE-{stamp}', mode='LIVE', res=res, queue=Q, label=None, merge=m, warmup_end=res['warmup_end'], files=list(files),
                telemetry=telemetry_counts(work, warm_utc), activity=activity_counts(res), steps=dict(steps), seconds=round(time.time() - t0, 1))
FLAGCOL = {'ok': '#6EE7B7', 'low count (info)': '#8FA3B5', '-': '#8FA3B5'}
def _n(x): return '-' if pd.isna(x) else f'{int(x):,}'
def _e(x): return '-' if pd.isna(x) else f'{x:,.1f}'
def _s(x): return '-' if pd.isna(x) else f'{x:.4f}'                      # D2f.4: '-' before an import
USED_EIDS = {1, 3, 8, 10, 11, 12, 13, 14, 17, 18, 22, 23, 26}             # 3b-r11f 5: importer.py lines 68-91 (Sysmon EID 1 + the activity events it reads)
def used_by_models(item):
    """yes for EID 1, the activity event IDs and the four activity rows; no for every other event ID"""
    item = str(item)
    if item.endswith(' activity'): return True
    m = re.match(r'EID (\d+)$', item); return bool(m) and int(m.group(1)) in USED_EIDS
def _off(fl): return str(fl).startswith('OFF')
def flag_colour(fl, used):
    """OFF on a row the models use: red; OFF on a row they do not use: grey ("differs - not used by the models"); else as before"""
    return ('#FF9A85' if used else '#4B6272') if _off(fl) else FLAGCOL.get(fl, '#FF9A85')
def status_lines(T, tc):
    """3b-r11f 5: one status line per host, built only from the table's own flags and the 4688 count -> [(host, text, colour)]"""
    out = []
    for h, G in T.groupby('host', sort=False):
        e1 = G[G['item'] == 'EID 1']; e1_off = bool(len(e1)) and _off(e1.flag.iloc[0]); c4 = int(tc.get(h, {}).get('security_4688_with_cmd', 0))
        used_off = [r['item'] for _, r in G.iterrows() if used_by_models(r['item']) and _off(r.flag) and r['item'] != 'EID 1']
        other_off = [r['item'] for _, r in G.iterrows() if not used_by_models(r['item']) and _off(r.flag)]
        k, m = len(used_off), len(other_off)
        parts = [f'process creation (EID 1) {"differs" if e1_off else "OK"}', f'Security 4688 command lines {"0 - OK" if c4 == 0 else f"{c4:,} - must be 0"}']
        if k: parts.append(f'{k} item{"s" if k != 1 else ""} used by the models differ{"" if k != 1 else "s"} from the training workstations by more than 3x '
                           f'({", ".join(used_off)}) - detection may behave differently (e.g. more false alarms)')
        if m: parts.append(f'{m} other item{"s" if m != 1 else ""} differ{"" if m != 1 else "s"} but {"are" if m != 1 else "is"} not used by the models')
        col = '#FF9A85' if (e1_off or c4 > 0) else ('#F5C76B' if k else '#6EE7B7')
        out.append((h, f'{h}: ' + ' · '.join(parts) + '.', col))
    return out
def _ratio_lab(r):
    if not np.isfinite(r): return 'not in training' if r == np.inf else '-'
    if r == 0: return '0x'
    return f'{r:.0f}x' if r >= 10 else (f'{r:.1f}x' if r >= 1 else f'{r:.2f}x')
def ratio_frame(T):
    """3b-r11g 3: one row per table item (table order): ratio, plotted x (log axis 0.1x-100x), state from the table's own flag"""
    multi = T.host.nunique() > 1; rows = []
    for i, (_, r) in enumerate(T.iterrows()):
        u = used_by_models(r['item']); rt = r.ratio
        state = 'ok' if r.flag == 'ok' else ('off-used' if (_off(r.flag) and u) else 'other')
        x = 100.0 if rt == np.inf else (float(min(max(rt, 0.1), 100.0)) if np.isfinite(rt) else np.nan)
        rows.append(dict(i=i, y=(f'{r.host} · ' if multi else '') + f'{r["item"]} ({"used" if u else "not used"})', ratio=rt, x=x, x0=1.0, state=state,
                         lab=_ratio_lab(rt), inf=bool(rt == np.inf), flag=r.flag, tip=f'{r["item"]}: ratio {_ratio_lab(rt)} · {r.flag} · {"used" if u else "not used"} by the models'))
    return pd.DataFrame(rows)
STATECOL = {'ok': '#C3CFDA', 'off-used': '#FF9F43', 'other': '#4B6272'}
def ratio_chart(R):
    """lollipop on a log axis: stem from 1x to the ratio, a dot at the end, a shaded 1/3x-3x band, the 1x line; infinite -> arrow at 100x"""
    ys = list(R.y); yenc = alt.Y('y:N', title=None, sort=ys, axis=alt.Axis(labelLimit=260, labelFontSize=11, labelColor='#C3CFDA'))
    xs = alt.Scale(type='log', domain=[0.1, 100], clamp=True)
    xax = alt.Axis(values=[0.1, 1 / 3, 1, 3, 10, 100], labelExpr="datum.value < 0.2 ? '0.1x' : datum.value < 0.5 ? '1/3x' : datum.value < 2 ? '1x' : datum.value < 5 ? '3x' : datum.value < 50 ? '10x' : '100x'", grid=False)
    sc = alt.Scale(domain=list(STATECOL), range=list(STATECOL.values())); R2 = R[R.x.notna()]
    band = alt.Chart(pd.DataFrame({'a': [1 / 3], 'b': [3.0]})).mark_rect(color='#5EE6F5', opacity=0.07).encode(x=alt.X('a:Q', scale=xs, axis=xax, title=None), x2='b:Q')
    one = alt.Chart(pd.DataFrame({'a': [1.0]})).mark_rule(color='#4B6272', strokeDash=[3, 3]).encode(x=alt.X('a:Q', scale=xs))
    stem = alt.Chart(R2).mark_rule(strokeWidth=2).encode(x=alt.X('x0:Q', scale=xs), x2='x:Q', y=yenc, color=alt.Color('state:N', scale=sc), tooltip=[alt.Tooltip('tip:N', title='item')])
    dot = alt.Chart(R2[~R2.inf]).mark_point(filled=True, size=80, stroke=L.CH_PANEL, strokeWidth=2, opacity=1).encode(x=alt.X('x:Q', scale=xs), y=yenc, color=alt.Color('state:N', scale=sc), tooltip=[alt.Tooltip('tip:N', title='item')])
    arrow = alt.Chart(R2[R2.inf]).mark_point(shape='triangle-right', filled=True, size=90, opacity=1).encode(x=alt.X('x:Q', scale=xs), y=yenc, color=alt.Color('state:N', scale=sc), tooltip=[alt.Tooltip('tip:N', title='item')])
    lab = alt.Chart(R2).mark_text(align='left', dx=9, fontSize=11, color='#A9B8C6').encode(x=alt.X('x:Q', scale=xs), y=yenc, text='lab:N')
    labinf = lab.transform_filter('datum.inf').mark_text(align='right', dx=-10, fontSize=11, color='#A9B8C6')
    labfin = lab.transform_filter('!datum.inf && datum.ratio >= 1')
    lablow = lab.transform_filter('!datum.inf && datum.ratio < 1').mark_text(align='left', dx=-4, dy=-8, fontSize=10, color='#A9B8C6')   # below 1x: above the dot (the stem runs right)
    return L.chart_style(alt.layer(band, one, stem, dot, arrow, labfin, labinf, lablow).properties(height=22 * len(R) + 30, padding={'left': 0, 'right': 40, 'top': 4, 'bottom': 0}))
def telemetry_html(T, ref, rsha, reg, n4, n4c):
    g = 'minmax(124px,1fr) 38px 38px 46px 164px 50px 50px 112px'                     # fixed flag column: every row's grid lines up       # D2f.4: number cells never wrap (the table scrolls instead)
    head = (f'<div class="tel-head" style="display:grid;grid-template-columns:{g};gap:6px;padding:8px 0;font-family:{L.MONO};font-size:10px;color:#8FA3B5;border-bottom:1px solid #1E2A35;white-space:nowrap">'
            '<span>ITEM</span><span>COUNT</span><span>EXP.</span><span>IMPORT</span><span>AINCEPT. P05-P95</span><span>RATIO</span><span style="white-space:normal;line-height:1.25">USED BY MODELS</span><span>FLAG</span></div>')
    hdr = lambda h: (f'<div style="padding:10px 0 4px 0;font-family:{L.MONO};font-size:11px;color:#E6EDF3;letter-spacing:0.06em;border-bottom:1px solid #1E2A35">'
                     f'HOST <b style="color:#5EE6F5">{L.esc(h)}</b></div>')
    rows = ''.join((hdr(r.host) if (i == 0 or T.host.iloc[i - 1] != r.host) else '') +
                   f'<div class="tel-row" style="display:grid;grid-template-columns:{g};gap:6px;padding:7px 0;border-bottom:1px solid #16212B;font-size:11px;align-items:center;white-space:nowrap">'
                   f'<span style="font-family:{L.MONO};color:#5EE6F5">{L.esc(r["item"])}</span>'
                   f'<span style="font-family:{L.MONO}" title="of {r["of"]:,}">{_n(r["count"])}</span><span style="font-family:{L.MONO};color:#A9B8C6">{_e(r["expected"])}</span>'
                   f'<span style="font-family:{L.MONO}">{_s(r["import share"])}</span>'
                   f'<span style="font-family:{L.MONO};color:#8FA3B5">{_s(r["AInception share"])} ({L.esc(r["AInception p05-p95"])})</span><span style="font-family:{L.MONO};color:#A9B8C6">{L.num(r.ratio, 2) if np.isfinite(r.ratio) else ("inf" if r.ratio == np.inf else "-")}</span>'
                   f'<span class="tel-used" style="font-family:{L.MONO};color:#A9B8C6">{"yes" if used_by_models(r["item"]) else "no"}</span>'
                   f'<span class="tel-flag" title="{"differs - not used by the models" if (_off(r.flag) and not used_by_models(r["item"])) else ""}" style="font-family:{L.MONO};font-weight:600;white-space:nowrap;'
                   f'color:{flag_colour(r.flag, used_by_models(r["item"]))}">{L.esc(r.flag)}</span></div>' for i, (_, r) in enumerate(T.iterrows()))
    col = '#6EE7B7' if n4c == 0 else '#FF9A85'
    note = (f'<div style="padding:12px;border-radius:8px;background:#15110A;border:1px solid #45361A;font-size:13px;color:#E8D9B8;line-height:1.5">Security 4688 events carrying a command line: '
            f'<b style="color:{col}">{n4c:,}</b> of {n4:,} in this import (must be 0: AInception workstations {ref["security_4688_rows_with_command_line"]:,} of '
            f'{ref["security_4688_process_rows"]:,} benign 4688 rows; command lines come from Sysmon EID 1).</div>') if n4 is not None else \
           (f'<div style="padding:12px;border-radius:8px;background:#15110A;border:1px solid #45361A;font-size:13px;color:#E8D9B8;line-height:1.5">Security 4688 command-line logging must stay '
            f'<b>OFF</b>: in AInception {ref["security_4688_rows_with_command_line"]:,} of {ref["security_4688_process_rows"]:,} workstation 4688 rows carried one; command lines come from Sysmon EID 1.</div>')
    return (f'<div style="overflow-x:auto"><div style="min-width:680px;display:flex;flex-direction:column">{head}{rows}</div></div>'), note   # 3b-r11f 5: (table, 4688 box)
TEL_CAPTION = ("Each item's share of this host's warm-up events is compared with the training workstations (20 hosts, benign days). Items with an expected count "
               "of 20 or more are flagged when they differ by more than 3x; smaller items are informational unless they are both frequent here and above the "
               "training 95th percentile.")                                    # L11 4b: file name + hash removed
def telemetry_view(T, ref, rsha, reg, tc):
    """3b-r11f 5 / 3b-r11g 3: the data-health view - status line per host, the 4688 box, the ratio chart, the full table in "Details" (closed)"""
    n4 = sum(v['security_4688'] for v in tc.values()) if tc is not None else None; n4c = sum(v['security_4688_with_cmd'] for v in tc.values()) if tc is not None else None
    table, note = telemetry_html(T, ref, rsha, reg, n4, n4c)
    st.session_state['tel_status'] = sl = status_lines(T, tc) if tc is not None else []
    with st.container(key='tel_health'):
        L.html(f'<div style="display:flex;flex-direction:column;gap:10px">{L.h2("Telemetry Parity Check", "warm-up portion of each imported host vs the training workstations")}'
               + ''.join(f'<div class="tel-status" data-host="{L.esc(h)}" style="padding:10px 12px;border-radius:8px;border:1px solid {c}55;background:#0A1118;font-size:13px;line-height:1.5;color:#E6EDF3">'
                         f'<span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:{c};margin-right:8px"></span>{L.esc(t)}</div>' for h, t, c in sl) + note + '</div>')
        if tc is not None and len(T):
            R = ratio_frame(T); st.session_state['tel_ratio'] = R
            L.html(f'<div style="display:flex;justify-content:space-between;align-items:center;margin-top:6px"><span style="font-size:13px;color:#C3CFDA">Difference from training (import share / training share)</span>'
                   f'<span style="display:inline-flex;gap:12px;font-family:{L.MONO};font-size:11px;color:#A9B8C6">'
                   + ''.join(f'<span style="display:inline-flex;gap:5px;align-items:center"><span style="width:9px;height:9px;border-radius:50%;background:{c}"></span>{t}</span>'
                             for t, c in (('ok', STATECOL['ok']), ('differs, used by the models', STATECOL['off-used']), ('informational (low count or not used)', STATECOL['other']))) + '</span></div>')
            st.altair_chart(ratio_chart(R), theme=None, width='stretch', key='tel_chart')
        with st.expander('Details', expanded=False):
            L.html(f'<div class="tel-caption" style="font-size:12px;color:#8FA3B5;line-height:1.5;margin-bottom:8px">{L.esc(TEL_CAPTION.format(sha=rsha[:12]))}</div>{table}')
WARM_HELP = ("Required: sessions that start before this time are this machine's normal activity (its baseline) and never alert; without it, every "
             "program on the VM would count as never seen.")                                     # D2f.9: exactly this one sentence
BOTH_ROUTES = 'Use one route: a folder or uploaded files, not both'
def route_files(up, folder):
    """the input files of ONE route (3b-r7c): a folder path, or uploaded files; both given -> no files and the message above"""
    folder = (folder or '').strip()
    if up and folder: return [], BOTH_ROUTES
    if up: return list(up), None
    if folder: return (_files_from_folder(folder), None) if os.path.isdir(folder) else ([], f'Folder not found: {folder}')
    return [], None
def render(go_console, use_replay):
    ss = st.session_state
    L.html(L.title('// INGEST', 'Import VM Logs', 'Sysmon + Security events exported by Winlogbeat 8.10.3 (ECS JSON, one event per line), scored by the AND-M6 models.'))   # L11 4b
    a, b = st.columns([1.3, 1], gap='medium')
    with a:
        # D2f.9: the folder path is the first route (reads the copied folder directly, all rotated files, no upload limit); the upload second
        folder = st.text_input('Folder path on this laptop (Winlogbeat output, all rotated files)', key='imp_folder', placeholder='e.g. the copied Winlogbeat output folder')   # L11 4b: path removed
        up = st.file_uploader('…or upload the Winlogbeat export (.ndjson / .json, any rotation names; all files of all VMs at once - merged per machine)',   # L11 4b
                              type=['ndjson', 'json'], accept_multiple_files=True, key='imp_upload')
        c = st.columns(2); wd = c[0].date_input(f'Warm-up end date ({L.local_tz_name()})', value=None, key='imp_wdate')
        wt = c[1].time_input(f'Warm-up end time ({L.local_tz_name()})', value=None, key='imp_wtime', step=60)
        warm = L.local_to_utc(wd, wt) if (wd is not None and wt is not None) else None
        L.html(f'<div id="warm-help" style="font-size:12px;color:#8FA3B5;margin-top:-6px;padding-bottom:18px">{L.esc(WARM_HELP)}</div>')   # 3b-r7c: >= 16 px above the Pipeline panel
        files, route_err = route_files(up, folder)                       # 3b-r7c: one route only (folder OR upload)
        if route_err: st.error(route_err)
        wtxt = (f' · warm-up end = {warm.strftime("%Y-%m-%d %H:%M:%S")} UTC (from {L.local_tz_name()})' if warm is not None else '')
        L.html(L.panel(L.h2('Pipeline', ((f'{len(files)} file(s) selected: ' + L.esc(', '.join(os.path.basename(getattr(f, "name", f)) for f in files[:4])) + (' …' if len(files) > 4 else ''))
                                       if files else 'choose the files and enter the warm-up end to run') + L.esc(wtxt)), 'margin-bottom:0;border-bottom:none;border-radius:10px 10px 0 0'))
        steps_box = st.empty()
        go = st.button('Run detection', key='imp_run', type='primary', disabled=not (files and warm is not None) or bool(route_err))
        L.html('<span style="font-size:13px;color:#8FA3B5">Nothing is retrained: the trained models, thresholds and calibrator are used unchanged. Offline.</span>')   # L11 4b
        if go and up and not route_err:                                  # uploads are written to disk only when the run starts
            d = os.path.join(L.CACHE, 'live', 'upload_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d_%H%M%S_%f')); os.makedirs(d, exist_ok=True); files = []
            for i, u in enumerate(up):                                   # original names kept: merge_logs reads files in natural name order
                p = os.path.join(d, re.sub(r'[^A-Za-z0-9._-]', '_', os.path.basename(u.name)))
                if os.path.exists(p): p = os.path.join(d, f'dup{i}_' + os.path.basename(p))
                with open(p, 'wb') as fo: fo.write(u.getbuffer())
                files.append(p)
        lv0 = ss.get('live') if ss.get('mode') == 'LIVE' else None
        if go:
            try: live = run_import(files, warm, steps_box)
            except Exception as e: st.error(f'Import failed: {e}'); st.stop()
            err = check_live(live['res'], live['queue'])
            if err: st.error(err); ss.pop('live', None); st.stop()
            L.live_put(live); ss['live'] = live; ss['mode'] = 'LIVE'; ss['ds'] = live['id']; ss['cards'] = {}; L.url_sync(ss); st.rerun()   # rerun: header shows LIVE
        steps_box.markdown(f'<div id="pipe-steps" style="display:flex;flex-direction:column;gap:10px;padding:0 22px 18px 22px;margin-top:-16px;border:1px solid #1E2A35;border-top:none;'
                           f'border-radius:0 0 10px 10px;background:#0D141B">{steps_html(lv0["steps"] if lv0 else {k: "pending" for k, _, _ in STEPS})}</div>', unsafe_allow_html=True)
        if lv0:
            m = lv0['merge']
            L.html(L.panel(L.h2('Merge Report', 'grouped by computer name; duplicates by computer, channel and record ID') +   # L11 4b
                   f'<div style="display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px">' + ''.join(
                       f'<div style="padding:10px 12px;border:1px solid #1E2A35;border-radius:8px;background:#0A1118;display:flex;flex-direction:column;gap:4px"><span style="font-family:{L.MONO};'
                       f'font-size:10px;color:#8FA3B5;letter-spacing:0.08em">{k}</span><span style="font-family:{L.DISP};font-size:20px;font-weight:600">{v:,}</span></div>'
                       for k, v in (('FILES', m['files']), ('EVENTS READ', m['events']), ('DUPLICATES DROPPED', m['duplicates']), ('UNPARSED LINES', m['unparsed']), ('WITHOUT RECORD ID', m['no_record_id']))) + '</div>'
                   + f'<div style="display:grid;grid-template-columns:minmax(0,1fr) 120px 120px;gap:8px;font-size:13px"><span style="font-family:{L.MONO};font-size:10px;color:#8FA3B5">MACHINE</span>'
                     f'<span style="font-family:{L.MONO};font-size:10px;color:#8FA3B5">HOST</span><span style="font-family:{L.MONO};font-size:10px;color:#8FA3B5">EVENTS KEPT</span>'
                   + ''.join(f'<span style="font-family:{L.MONO}">{L.esc(k)}</span><span style="font-family:{L.MONO};color:#5EE6F5">{L.esc(v["host"])}</span><span style="font-family:{L.MONO}">{v["events"]:,}</span>'
                             for k, v in m['machines'].items()) + '</div>'
                   + f'<span style="font-size:12px;color:#8FA3B5">LIVE import {L.esc(lv0["id"])} · warm-up end {L.esc(L.fmt_time(lv0["warmup_end"], year=True))} ({L.esc(lv0["warmup_end"])})</span>'))
            if st.button('Open Alert Console', key='imp_open', type='primary'): go_console()
    with b:
        ref, rsha, rreg = telemetry_ref()
        reg = ('registered in P3_SHA256.txt' if rreg == rsha else ('DIFFERS from P3_SHA256.txt' if rreg else 'not yet registered in P3_SHA256.txt'))
        if lv0:
            tc = lv0['telemetry']; T = telemetry_table(tc, lv0['activity'], ref); st.session_state['tel_table'] = T
            telemetry_view(T, ref, rsha, reg, tc)
        else:
            T = pd.DataFrame([{'host': 'ref', 'item': f'EID {r["eid"]}', 'count': r['count'], 'of': ref['sysmon_total'], 'expected': np.nan, 'import share': np.nan, 'AInception share': r['share'],
                               'AInception p05-p95': f"{r['p05']:.4f}-{r['p95']:.4f}", 'ratio': np.nan, 'flag': '-'} for r in ref['sysmon']] +
                             [{'host': 'ref', 'item': f'{r["kind"]} activity', 'count': r['rows_with'], 'of': ref['process_rows'], 'expected': np.nan, 'import share': np.nan, 'AInception share': r['share'],
                               'AInception p05-p95': f"{r['p05']:.4f}-{r['p95']:.4f}", 'ratio': np.nan, 'flag': '-'} for r in ref['activity']])
            telemetry_view(T.assign(count=np.nan), ref, rsha, reg, None)
        bd = L.bundle()
        L.html(L.panel(L.h2('Detection Model') + f'<div style="display:grid;grid-template-columns:120px minmax(0,1fr);gap:8px;font-size:13px">'   # L11b 1 (was "Model Bundle")
                       f'<span style="color:#8FA3B5">System</span><span>AND-M6 (B and M6), each at its own threshold</span>'   # L11 4b: "frozen" and the plan-code Fold row removed
                       f'<span style="color:#8FA3B5">Thresholds</span><span style="font-family:{L.MONO}">B {bd["B"]["W080"]:.4f} · M6 {bd["M6"]["W080"]:.4f}</span>'
                       f'<span style="color:#8FA3B5">Novelty base</span><span>{bd["novelty_base"]["n_training_benign_sessions"]:,} AInception training-benign sessions + this import\'s warm-up</span></div>'))
        L.html(L.panel(L.h2('REPLAY') + '<span style="font-size:13px;color:#8FA3B5">Switch back to the AInception test data (fallback demo).</span>', 'margin-bottom:8px'))   # L11b 1
        if st.button('Use REPLAY data', key='imp_replay'): use_replay()
