"""P3 Stage 3b - screen 1: alert console (D2a.1, D2a.3; canvas Main, D2c.1). Every figure here is counted from the loaded data only
(no evaluation metric). The queue is explain.alert_queue in its own order; P1-P3 by default, P4 ('watchlist') behind one toggle.
The queue is the canvas's HTML table; each row is a link (?page=card&row=N&ds=...) that opens the evidence card.
D2e.1: colour only where it means something - tier, priority and severity colours; B cyan / M6 orange, bold when above that model's
frozen threshold, grey when below; replay label colours in REPLAY only. The analyst status is plain text.
D2f: centred headers and cells (Tactics left, wrapping), Start shows the time only with the zone in the header, distinct priority
colours, Title Case titles.
PG.1: the host cell carries its own colour / weight / size (it used to inherit them from the row link, 13 px and brighter than its
neighbours), fixed for every link state (visited / hover / focus / active), so every host renders identically.
3b-r11f: a "Time window" slider (first to last alert start, minute steps) filters the queue table together with the other filters (AND);
the KPI strip stays dataset-wide. 3b-r11g: "Alerts over time" stacked bars (all filters except the window, which is shaded).
3b-r12: the Tactics column and the Tactic filter show MITRE ATT&CK Enterprise v20.1 tactics (gui/attack_map.py through the card's activity
matcher, per alert); explain's labels stay in the "indicator" column; order, priority, tier and severity are explain.alert_queue's."""
import datetime as dt, math, numpy as np, pandas as pd, streamlit as st, altair as alt
import app_lib as L
import attack_map as AM
import app_card as C                                                    # 3b-r12: per-alert v20.1 tactics (activity matcher)
xp = L.xp
def queue_frame(data):
    """explain.alert_queue (unchanged order) + analyst status of this dataset (+ replay label in REPLAY only)"""
    Q = data['queue'].copy(); stat = L.status_map(data['id'])
    mq = C.queue_attack(data); Q['indicator'] = Q.tactics; Q['tactics'] = [', '.join(mq.get(int(r), [])) for r in Q.row]   # 3b-r12: displayed = v20.1
    Q['status'] = [stat.get((h, str(s)), 'open') for h, s in zip(Q.host, Q.sid)]
    if data['mode'] == 'REPLAY' and data.get('label') is not None: Q['replay_label'] = np.asarray(data['label'])[Q.row.values]
    return Q
def tactic_options(Q):
    """3b-r12: the (v20.1) tactics present in the queue, in ATT&CK matrix order"""
    return AM.lane_order([x.strip() for s in Q.tactics for x in str(s or '').split(',') if x.strip()])
def data_line(data):
    """L11 item 1: the data line under the page title (display only)"""
    src = 'REPLAY – AInception test data' if data['mode'] == 'REPLAY' else f'LIVE import {str(data["id"]).split("-", 1)[-1]}'
    return f'Data: {L.esc(src)} · times {L.esc(L.local_tz_name())}'
def display_frame(Q, mode):
    d = pd.DataFrame({'Priority': Q.priority.values, 'Tier': Q.tier.values, 'Severity': Q.severity.values, 'Tactics': Q.tactics.replace('', '-').values, 'Host': Q.host.values,
                      'Start': [L.fmt_clock(x) for x in Q.start], 'B score': Q.B_score.values,
                      'M6 score': Q.M6_score.values, 'Status': Q.status.values})
    if mode == 'REPLAY' and 'replay_label' in Q: d['Replay label'] = Q.replay_label.values
    return d
GRID = '64px 196px 108px minmax(0,1fr) 72px 132px 58px 58px 84px'
def table_html(ss, F, d, mode):
    """the canvas queue table (HTML); every row links to its evidence card"""
    g = GRID + (' 92px' if 'Replay label' in d else '')
    hd = ['PRIORITY', 'TIER', 'SEVERITY', 'TACTICS', 'HOST', L.start_head(), 'B', 'M6', 'STATUS'] + (['REPLAY LABEL'] if 'Replay label' in d else [])
    head = (f'<div class="qhead" style="display:grid;grid-template-columns:{g};gap:12px;padding:12px 22px;font-family:{L.MONO};font-size:11px;color:#8FA3B5;letter-spacing:0.08em;'
            f'border-bottom:1px solid #1E2A35;text-align:center;align-items:end">' + ''.join(f'<span class="th" style="text-align:center;white-space:nowrap">{h}</span>' for h in hd) + '</div>')
    rows = []; b = L.bundle(); thr = {'B score': ('B', float(b['B']['W080'])), 'M6 score': ('M6', float(b['M6']['W080']))}
    for (_, q), (_, r) in zip(F.iterrows(), d.iterrows()):
        stc = '#A9B8C6'                                                                          # D2e.1: status carries no colour
        cells = [L.prio_chip(r.Priority, minw=36), f'<span style="display:flex;gap:8px;align-items:center;justify-content:center;white-space:nowrap">{L.tier_chip(r.Tier, minw=72)}'
                 f'<span style="font-size:11px;color:#8FA3B5;display:inline-block;width:112px;text-align:left">{L.esc(L.TIERS.get(r.Tier, ""))}</span></span>',
                 f'<span style="font-family:{L.MONO};font-size:12px;font-weight:600;color:{L.SEVCOL.get(r.Severity, "#C3CFDA")}">{L.esc(str(r.Severity).upper())}</span>',
                 f'<span class="td-tactics" style="font-size:12px;color:#C3CFDA;line-height:1.4;justify-self:stretch;text-align:center;white-space:normal">{L.esc(r.Tactics)}</span>',
                 f'<span class="td-host" translate="no" style="font-family:{L.MONO};font-size:12px;font-weight:400;color:#C3CFDA;text-decoration:none">{L.esc(r.Host)}</span>',   # PG.1
                 f'<span class="td-start" style="font-family:{L.MONO};font-size:12px;color:#C3CFDA;white-space:nowrap">{L.esc(r.Start)}</span>'] + \
                [L.score(r[c], thr[c][1], thr[c][0], size=13) for c in ('B score', 'M6 score')] + \
                [f'<span style="font-size:12px;color:{stc}">{L.esc(r.Status)}</span>']
        if 'Replay label' in d: cells.append(f'<span style="font-size:12px;color:{L.LABCOL.get(r["Replay label"], "#C3CFDA")}">{L.esc(r["Replay label"])}</span>')
        rows.append(f'<a class="row-link" data-row="{int(q.row)}" href="{L.esc(L.href(ss, "card", int(q.row)))}" style="display:grid;grid-template-columns:{g};gap:12px;'
                    f'align-items:center;justify-items:center;text-align:center;padding:12px 22px;border-bottom:1px solid #16212B;color:#E6EDF3;text-decoration:none">{"".join(cells)}</a>')
    empty = '' if rows else '<div style="padding:18px 22px;color:#8FA3B5;font-size:13px">No alert matches the filters.</div>'
    foot = ('Replay rows are the AInception test data (variant 10, held out from training); the replay label column is hidden in live mode.' if mode == 'REPLAY'   # L11b 1
            else '')                                                            # 3b-r11f 1: the live footer moved to the Model Card
    return (f'<style>.row-link:hover{{background:#13202B}}.row-link .td-host,.row-link:visited .td-host,.row-link:hover .td-host,.row-link:focus .td-host,.row-link:active .td-host'
            f'{{color:#C3CFDA!important;font-weight:400!important;text-decoration:none!important;-webkit-text-fill-color:#C3CFDA}}</style>'   # PG.1: host cells never take link styles
            f'<div style="border:1px solid #1E2A35;border-top:none;border-radius:0 0 10px 10px;background:#0D141B;overflow:hidden;'
            f'margin-bottom:22px;font-family:{L.BODY};color:#E6EDF3"><div style="overflow-x:auto"><div style="min-width:1180px">{head}{"".join(rows)}{empty}</div></div>'
            + (f'<div style="padding:14px 22px;font-size:12px;color:#8FA3B5;border-top:1px solid #1E2A35">{foot}</div>' if foot else '') + '</div>')
def _dtv(t): return alt.DateTime(year=t.year, month=t.month, date=t.day, hours=t.hour, minutes=t.minute, seconds=t.second)
def chart_frame(F, ax):
    """per (bin, priority) alert counts of the filtered queue rows (time window NOT applied) - display only; ax = L.time_axis(...)"""
    f, sec = ax['freq'], ax['sec']; loc = pd.Series([L.local_naive(x) for x in F.start], index=F.index, dtype='datetime64[ns]')
    D = pd.DataFrame({'b': loc.dt.floor(f), 'priority': F.priority.values}).groupby(['b', 'priority']).size().rename('n').reset_index()
    D['e'] = D.b + pd.Timedelta(seconds=sec); D['rank'] = D.priority.map(L.PRANK)
    fs = L.time_fmt(ax['lo'], ax['hi'])[0]; fe = '%H:%M:%S' if fs.endswith('%S') else '%H:%M'
    D['tip'] = [f'{b.strftime(fs)}-{e.strftime(fe)} · {p} · {n} alert{"s" if n != 1 else ""}' for b, e, p, n in zip(D.b, D.e, D.priority, D.n)]
    return D, f
def alerts_chart(D, ax, win):
    """3b-r11h 4: a histogram over the shared domain (bin = ax['sec']); stacked P1 at the baseline, then P2, P3, P4 (2 px panel-colour gaps,
    4 px rounded top); bars outside the selected window dimmed (opacity 0.3); y = integer counts titled "alerts" """
    lo, hi = ax['lo'], ax['hi']; w0, w1 = (win if win is not None else (lo, hi))
    top = max(1, int(D.groupby('b').n.sum().max()) if len(D) else 1)
    DC = D.sort_values(['b', 'rank'], kind='stable').copy()
    DC['y1'] = DC.groupby('b').n.cumsum(); DC['y0'] = DC.y1 - DC.n; DC['top'] = DC.groupby('b').y1.transform('max') == DC.y1   # P1 at the baseline
    DC['inwin'] = (DC.b >= pd.Timestamp(w0)) & (DC.e <= pd.Timestamp(w1))
    xax, _ = L.time_xaxis(lo, hi)
    enc = dict(x=alt.X('b:T', title=None, scale=alt.Scale(domain=[_dtv(lo), _dtv(hi)]), axis=xax), x2='e:T',
               y=alt.Y('y1:Q', title='alerts', scale=alt.Scale(domain=[0, top], nice=False),
                       axis=alt.Axis(tickMinStep=1, format='d', grid=True, ticks=False, domain=False, values=list(range(0, top + 1, max(1, -(-top // 4)))),
                                     titleAngle=0, titleAlign='left', titleAnchor='end', titleX=-YAX, titleY=-12, minExtent=YAX - 6, maxExtent=YAX - 6)),
               y2='y0:Q', color=alt.Color('priority:N', scale=alt.Scale(domain=list(L.PCOL), range=list(L.PCOL.values()))),
               opacity=alt.condition('datum.inwin', alt.value(1.0), alt.value(0.3)), tooltip=[alt.Tooltip('tip:N', title='alerts')])
    seg = alt.Chart(DC[~DC.top]).mark_rect(stroke=L.CH_PANEL, strokeWidth=2, clip=True).encode(**enc)
    tops = alt.Chart(DC[DC.top]).mark_rect(stroke=L.CH_PANEL, strokeWidth=2, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, clip=True).encode(**enc)
    return L.chart_style(alt.layer(seg, tops).properties(height=190, padding={'left': 6, 'right': 6, 'top': 18, 'bottom': 0}))
YAX = 34                                                                    # y-axis label column (px); the slider is inset by the same amount so both share the x-range
def render(data, open_card):
    ss = st.session_state; res = data['res']; S = res['sessions']; Q = queue_frame(data); mode = data['mode']
    L.html(L.title('// THREAT OVERVIEW', 'Alert Console', right=data_line(data)))   # L11 item 1
    # ---- KPI strip (counts from the loaded data only)
    pc = Q.priority.value_counts(); n = {p: int(pc.get(p, 0)) for p in ('P1', 'P2', 'P3', 'P4')}; nw = int(S.warmup.sum()) if 'warmup' in S else 0
    hosts = Q.host.value_counts(); span = (S.start.min(), S.start.max()) if len(S) else (None, None); undecided = int((Q.status == 'open').sum())
    L.html(L.kpi_grid([
        L.kpi('SESSIONS ANALYSED', f'{len(S):,}', 'process-tree sessions' + (f' · {nw:,} warm-up (novelty base, never alert)' if nw else '')),
        L.kpi('P1 · ACT NOW', f'{n["P1"]}', 'HIGH tier with critical or high severity', hot=True, vcol=L.PCOL['P1'], lcol=L.PLAB['P1']),
        L.kpi('ALERTS BY PRIORITY', f'{len(Q)}', ' · '.join(f'<span style="color:{L.PLAB[p]}">{p} {n[p]}</span>' for p in n) + f'<br>{undecided} without analyst decision'),
        L.kpi('HOSTS WITH ALERTS', f'{len(hosts)}', L.esc(' · '.join(f'{h} {k}' for h, k in hosts.head(6).items())) + (' …' if len(hosts) > 6 else '')),
        L.kpi('DATA TIME SPAN', f'{L.fmt_day(span[0]) if span[0] else "-"}', f'to {L.fmt_day(span[1]) if span[1] else "-"} (session starts)', vsize=18)], minw=210))
    # ---- priority bar + tier legend
    seg = ''.join(f'<div class="pbar-{p}" style="flex:{n[p]};background:{L.PCOL[p]}"></div>' for p in n if n[p])     # D2f.2: one colour per priority
    means = {'P1': 'both models agree; critical or high severity', 'P2': 'both agree with lower or unknown severity, or B-only critical',
             'P3': 'B only, high or medium severity; or M6 only, critical or high', 'P4': 'B only, low or unclassified; or M6 only, medium or lower'}
    cols = ''.join(f'<div style="display:flex;flex-direction:column;gap:4px;padding-left:12px;border-left:3px {"dashed " if p == "P4" else "solid "}{L.PCOL[p]}">'
                   f'<span style="font-family:{L.MONO};font-size:11px;color:{L.PLAB[p]}">{p} · {L.PMEAN[p].upper()}</span><span style="font-family:{L.DISP};font-size:24px;font-weight:600">{n[p]}</span>'
                   f'<span style="font-size:12px;color:#A9B8C6">{means[p]}</span></div>' for p in n)
    def tl(t, txt):
        c = L.tier_chip(t, size=12, pad='4px 0').replace('display:inline-block;', 'display:inline-block;width:84px;text-align:center;flex:none;')
        return f'<div class="tier-line" style="display:flex;gap:12px;align-items:center">{c}<span style="font-size:14px;color:#C3CFDA;line-height:1.5;white-space:nowrap">{L.esc(txt)}</span></div>'
    L.links(f'<div style="display:flex;flex-wrap:wrap;gap:16px;margin-bottom:22px;font-family:{L.BODY};color:#E6EDF3">'
            f'<div style="flex:999 1 560px;min-width:0;padding:22px;border:1px solid #1E2A35;border-radius:10px;background:#0D141B;display:flex;flex-direction:column;gap:16px">'
            f'{L.h2("Alerts by Priority", "priority = confidence tier × severity")}<div style="display:flex;height:14px;border-radius:7px;overflow:hidden;gap:2px;background:#1A2733">{seg}</div>'
            f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px">{cols}</div></div>'
            f'<div style="flex:1 1 380px;min-width:0;padding:22px;border:1px solid #1E2A35;border-radius:10px;background:#0D141B;display:flex;flex-direction:column;gap:14px">'
            f'{L.h2("Confidence Tiers")}'
            + tl('HIGH', 'both models fired (B and M6)') + tl('MEDIUM', 'session model (B) only') + tl('LOW', 'process model (M6) only')   # 3b-r11h 3: one short line each (details on the Model Card)
            + f'<a href="{L.esc(L.href(ss, "model"))}" style="margin-top:auto;font-size:13px;color:#5EE6F5">Model and system details →</a></div></div>')
    # ---- queue: header, filters (widgets), HTML table
    L.html(f'<div style="border:1px solid #1E2A35;border-bottom:none;border-radius:10px 10px 0 0;background:#0D141B;padding:18px 22px 22px 22px">'
           f'{L.h2("Alert Queue")}<span style="font-size:13px;color:#8FA3B5">Ranked by priority, then severity, then the session model\'s calibrated probability, then start time. '
           f'Click a row to open its evidence card.</span></div>')                    # 3b-r11f 1
    with st.container(key='qfilters'):
        chart_box = st.container(key='qchart')                                  # 3b-r11g 1: drawn after the filters are read (below)
        lo = hi = win = ax = None; QT = [L.local_naive(x) for x in Q.start]
        if len(QT) > 1 and max(QT) > min(QT):                                    # 3b-r11h 4: one domain for the slider and the chart (bin = step)
            ax = L.time_axis(QT); lo, hi = ax['lo'], ax['hi']; step = dt.timedelta(seconds=ax['sec']); sw = ss.get('_qwin')
            snap = lambda t: min(hi, max(lo, lo + step * round((t - lo) / step)))  # any value (URL, other page, older state) snapped to this data's bin grid
            v0 = tuple(ss['q_win']) if 'q_win' in ss else (tuple(sw) if sw else (lo, hi)); cw = (snap(v0[0]), snap(v0[1])); cw = cw if cw[0] < cw[1] else (lo, hi)
            if 'q_win' not in ss or tuple(ss['q_win']) != cw: ss['q_win'] = cw
            with st.container(key='q_win_box'):
                win = st.slider(f'Time window ({L.local_tz_name()})', min_value=lo, max_value=hi, step=step, format=L.time_fmt(lo, hi)[1], key='q_win')
            if tuple(win) == (lo, hi): ss.pop('_qwin', None); win = None
            else: ss['_qwin'] = tuple(win)
        ss['console_window'] = win
        show_p4 = bool(ss.get('show_p4', False)); f = st.columns([1.2, 1, 1.1, 1.6, 1.1, 1.1], vertical_alignment='bottom')
        opts = dict(f_host=sorted(Q.host.unique()), f_prio=[p for p in ('P1', 'P2', 'P3', 'P4') if show_p4 or p != 'P4'], f_tier=['HIGH', 'MEDIUM', 'LOW'],
                    f_tactic=tactic_options(Q), f_status=['open', 'Confirm', 'False alarm', 'Escalate'])
        for k, o in opts.items():                                                                  # values restored from the URL must be valid options
            if k in ss: ss[k] = [v for v in ss[k] if v in o]
        hs = f[0].multiselect('Host', opts['f_host'], key='f_host'); pr = f[1].multiselect('Priority', opts['f_prio'], key='f_prio')
        ti = f[2].multiselect('Tier', opts['f_tier'], key='f_tier'); ta = f[3].multiselect('Tactic', opts['f_tactic'], key='f_tactic')
        stt = f[4].multiselect('Status', opts['f_status'], key='f_status'); show_p4 = f[5].toggle('Show P4 watchlist', key='show_p4')
    F = Q if show_p4 else Q[Q.priority != 'P4']
    if hs: F = F[F.host.isin(hs)]
    if pr: F = F[F.priority.isin(pr)]
    if ti: F = F[F.tier.isin(ti)]
    if ta: F = F[[any(t in [x.strip() for x in s.split(',')] for t in ta) for s in F.tactics]]
    if stt: F = F[F.status.isin(stt)]
    if lo is not None:                                                          # the chart = all filters except the time window (dimmed outside it)
        D, fq = chart_frame(F, ax); ss['console_chart'] = D; ss['console_chart_bin'] = fq; ss['console_axis'] = ax
        with chart_box:
            L.html(f'<div class="qchart-head" style="display:flex;justify-content:flex-start;gap:22px;align-items:center;padding-top:6px"><span style="font-size:13px;color:#C3CFDA">Alerts over time</span>'
                   f'{L.prio_legend(("P1", "P2", "P3", "P4") if show_p4 else ("P1", "P2", "P3"))}</div>')
            st.altair_chart(alerts_chart(D, ax, win), theme=None, width='stretch', key='q_chart')
    if win is not None:                                                         # the window filters the queue table (AND); bins are [start, end)
        loc = pd.Series([L.local_naive(x) for x in F.start], index=F.index); F = F[(loc >= win[0]) & (loc < win[1])]
    d = display_frame(F, mode); ss['console_shown'] = F[['row', 'priority']].copy(); ss['console_rows'] = d.assign(row=F.row.values)   # for the headless tests
    L.html(f'<div style="background:#0D141B;border-left:1px solid #1E2A35;border-right:1px solid #1E2A35;padding:4px 22px 10px 22px;font-family:{L.MONO};font-size:11px;color:#8FA3B5">'
           f'{len(F)} of {len(Q)} alerts shown' + ('' if show_p4 else f' · P4 watchlist hidden: {n["P4"]}') + '</div>')
    L.links(table_html(ss, F, d, mode))
