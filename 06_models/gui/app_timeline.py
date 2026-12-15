"""P3 Stage 3b - screen 4: host timeline (D2a.2; canvas Timeline, D2c.1). For one chosen host: every alert on it in time order (priority,
severity, tier, tactics, both scores, start time) as a time strip and a list, and the ATT&CK tactics seen on that host with first-seen
time. No clustering: rows are the explain.alert_queue rows of that host, sorted by start time; each row links
to its evidence card.
D2d.1 session finder: an "Alerts | All sessions" switch. "All sessions" lists every session of the chosen host (LIVE: after the warm-up end
by default; a toggle adds the warm-up sessions, marked "warm-up"), with a local time-window filter and a text search over the
session's program names and command lines (explain.session_procs). Columns: start, processes, tier or "no alert", B score / threshold,
M6 score / threshold, root program; at most 500 rows shown plus the total. A row opens the evidence card (also for a session without
an alert). Values come only from the frozen library: the sessions table of the import result, the bundle thresholds and session_procs.
D2e: one colour language (tier chips incl. grey "no alert" / "warm-up"; priority, severity; B cyan / M6 orange, bold above the model's
threshold, grey below; replay label in REPLAY only); the finder uses the alert list's own styling; one local time-window filter for
both views; the Alerts | All sessions switch sits under the title as tabs; row links carry from=timeline so "Back" returns here.
D2f: centred headers / cells (Tactics left, wrapping); Start = time only, zone in the header; priority chips; the strip stacks dots
that would overlap in up to three lanes (beyond three a dot shows a count), "first alert / last alert" labels and a P1-P4 legend
(display only; the table is unchanged); the finder lists newest first (sort switch), in pages of 500, with a tier filter.
D2g: in the strip every gap of more than 1 h between consecutive alerts (start order, inside the time window) is drawn as a fixed
~70 px break marker labelled with its length; the stretches between breaks share the rest of the width in proportion to their
duration (a single-alert stretch gets ~40 px) and carry a start-time label; lanes / counts only if dots still overlap (14 px).
A drawing rule only: no alert is merged into an incident or hidden, and the table is unchanged. Without a gap > 1 h (or with a
single alert) the strip is drawn to scale as before.
3b-r11f: priority / tier / tactic / status filters (Alerts view) narrow the chart and the table, AND with the time window; KPI cards and
"Tactics Seen on This Host" stay host-wide; "x of y alerts shown" above the table.
3b-r11g: the dot strip is replaced by an "attack chain" swimlane (Altair): one lane per tactic in a fixed kill-chain order, one dot per
(alert, tactic), colour + shape = priority, no connecting lines; clicking a dot opens that alert's card (from=timeline).
strip_layout / strip_lanes / gap_label are kept as functions (no longer drawn).
3b-r12: tactics (lanes, tooltip, table, filter, tactics-seen cards) in MITRE ATT&CK Enterprise v20.1 (gui/attack_map.py, via the alert console's
queue frame); lanes in the official v20.1 Enterprise matrix order (replaces the r11g order), "Unclassified" last."""
import datetime as dt, json, numpy as np, pandas as pd, streamlit as st, altair as alt
import app_lib as L
import app_console
xp, imp = L.xp, L.imp
FINDER_MAX = 500
_IDX = {}                                                       # (dataset id, host) -> per-session index, kept by the server process
def host_index(data, h):
    """one row per session of host h: processes, root program and search text, from explain.session_procs. session_procs is given the
    import result with procs/pt/events reduced to host h (sessions and features unchanged): the same output, ~15x faster."""
    key = (data['id'], h)
    if key in _IDX: return _IDX[key]
    res = data['res']; S = res['sessions']; rows = list(S.index[S.host == h])
    rh = dict(res, **{k: res[k][res[k].host == h] for k in ('procs', 'pt', 'events') if k in res and 'host' in getattr(res[k], 'columns', [])})
    out = []
    with st.spinner(f'Indexing the {len(rows):,} sessions of {h} (once per host) ...'):
        for r in rows:
            sp = xp.session_procs(rh, int(r)); gs = set(sp.guid)
            root = sp[~sp.pguid.isin(gs) | (sp.pguid == sp.guid)]
            rp = imp.base(root.image.iloc[0]) if len(root) else (imp.base(sp.image.iloc[0]) if len(sp) else '')
            txt = ' '.join(f'{imp.base(i)} {i} {c}' for i, c in zip(sp.image.astype(str), sp.cmd.fillna('').astype(str))).lower()
            out.append((int(r), len(sp), rp, txt))
    I = pd.DataFrame(out, columns=['row', 'procs', 'root', 'text']).set_index('row'); _IDX[key] = I; return I
VIEWS = ['Alerts', 'All sessions']
SHADOW = (('tl_view', '_tlv'), ('tl_host', '_tlh'), ('fd_q', '_tlq'), ('fd_warm', '_tlwarm'), ('fd_sort', '_tls'), ('fd_tier', '_tlt'))
SORTS = ['newest', 'oldest']; TIERF = ['all', 'alerts only', 'no alert']
def _labels(data):
    return np.asarray(data['label']) if (data['mode'] == 'REPLAY' and data.get('label') is not None) else None
def _list(title, right, head, rows, g, extra='', foot='', bare=False):
    """the alert list's styling, shared by both views (D2e.1); bare=True: the table only (3b-r11g: inside the Alert Timeline panel)"""
    hd = (f'<div class="qhead" style="display:grid;grid-template-columns:{g};gap:12px;padding:8px 10px;font-family:{L.MONO};font-size:10px;color:#8FA3B5;letter-spacing:0.08em;'
          f'border-bottom:1px solid #1E2A35;align-items:end">' + ''.join(f'<span class="th" style="text-align:center;white-space:nowrap">{x}</span>' for x in head) + '</div>')
    if bare:
        return (f'<style>.row-link:hover{{background:#13202B}}</style><div style="font-family:{L.BODY};color:#E6EDF3;display:flex;flex-direction:column;gap:4px">'
                f'<div style="overflow-x:auto"><div style="min-width:1000px">{hd}{rows}</div></div><span style="margin-top:8px;font-size:12px;color:#8FA3B5">{foot}</span></div>')
    return (f'<style>.row-link:hover{{background:#13202B}}</style><div style="padding:22px;border:1px solid #1E2A35;border-radius:10px;background:#0D141B;display:flex;flex-direction:column;gap:4px;'
            f'font-family:{L.BODY};color:#E6EDF3;margin-bottom:22px">{L.h2(title, right)}{extra}<div style="overflow-x:auto"><div style="min-width:1000px">{hd}{rows}</div></div>'
            f'<span style="margin-top:8px;font-size:12px;color:#8FA3B5">{foot}</span></div>')
def _row(ss, row, g, cells):
    return (f'<a class="row-link" data-row="{int(row)}" href="{L.esc(L.href(ss, "card", int(row), src="timeline"))}" style="display:grid;grid-template-columns:{g};gap:12px;'
            f'align-items:center;justify-items:center;text-align:center;padding:8px 10px;border-radius:6px;color:#E6EDF3;text-decoration:none">{"".join(cells)}</a>')
def _t(x): return f'<span style="font-family:{L.MONO};font-size:12px;color:#A9B8C6">{L.esc(x)}</span>'
def _start(x): return f'<span class="td-start" style="font-family:{L.MONO};font-size:12px;color:#A9B8C6;white-space:nowrap">{L.esc(L.fmt_clock(x))}</span>'
PRANK = {'P1': 0, 'P2': 1, 'P3': 2, 'P4': 3}
LANE_SEP = 14                      # px between dot centres at the strip's 1000 px minimum width (D2f.5); positions only grow with the width
GAP_BREAK, BRK_W, MIN_W, PAD_W, W_REF = 3600, 70, 40, 16, 1000   # D2g: break above 1 h; marker / single-alert stretch / end pad (px); reference width
def gap_label(s):
    """gap length for a break marker: "5 d 18 h", "3 h 10 min" """
    s = int(round(s)); d, h, m = s // 86400, s % 86400 // 3600, s % 3600 // 60
    return f'{d} d {h} h' if d else f'{h} h {m} min'
def strip_layout(ts):
    """D2g strip geometry (display only). ts: alert start times in start order. Every position is a*% + b px of the strip's inner width.
    Returns (xs [(a, b)] per alert, breaks [dict(i, a, b, label, gap_s)], stretches [dict(a, b, first index)], shortened?)."""
    n = len(ts); g = [(ts[i + 1] - ts[i]).total_seconds() for i in range(n - 1)]; cut = [i for i, x in enumerate(g) if x > GAP_BREAK]
    if n <= 1 or not cut:                                                     # to scale (as before): 2 % margin each side
        dur = (ts[-1] - ts[0]).total_seconds() if n else 0
        return [((2 + 96 * ((t - ts[0]).total_seconds() / dur)) if dur > 0 else 50.0, 0.0) for t in ts], [], [], False
    seg, s0 = [], 0
    for i in cut: seg.append((s0, i)); s0 = i + 1
    seg.append((s0, n - 1)); single = [a == b for a, b in seg]; dmul = sum((ts[b] - ts[a]).total_seconds() for (a, b), s in zip(seg, single) if not s)
    fixed = 2 * PAD_W + BRK_W * len(cut)
    if dmul > 0: F = fixed + MIN_W * sum(single); W = [(0.0, float(MIN_W)) if s else (100 * (ts[b] - ts[a]).total_seconds() / dmul, -F * (ts[b] - ts[a]).total_seconds() / dmul)
                                                        for (a, b), s in zip(seg, single)]
    else: W = [(100 / len(seg), -fixed / len(seg))] * len(seg)                 # only single-alert stretches: equal shares
    xs, brk, st_, pos = [None] * n, [], [], (0.0, float(PAD_W))
    for k, ((a, b), s, (wa, wb)) in enumerate(zip(seg, single, W)):
        st_.append(dict(a=pos[0], b=pos[1], i=a, wa=wa, wb=wb))
        d = (ts[b] - ts[a]).total_seconds()
        for i in range(a, b + 1):
            f = 0.5 if (s or d <= 0) else (ts[i] - ts[a]).total_seconds() / d; xs[i] = (pos[0] + f * wa, pos[1] + f * wb)
        pos = (pos[0] + wa, pos[1] + wb)
        if k < len(seg) - 1:
            gs = (ts[b + 1] - ts[b]).total_seconds(); brk.append(dict(i=b, a=pos[0], b=pos[1], label=gap_label(gs), gap_s=gs)); pos = (pos[0], pos[1] + BRK_W)
    return xs, brk, st_, True
def css_x(a, b): return f'calc({a:.4f}% + {b:.2f}px)'
def px_ref(a, b): return a * W_REF / 100 + b
def strip_lanes(xs, prios, sep=LANE_SEP, lanes=3):
    """greedy lanes for the time strip (display only): xs = dot centres in px at the reference width; a dot goes to the lowest lane whose
    last dot is at least `sep` px away; when all three lanes are blocked it joins the nearest drawn dot, which then shows a count.
    Returns [(x, lane, [member indices])]."""
    dots, last = [], [None] * lanes
    for i, x in enumerate(xs):
        free = [l for l in range(lanes) if last[l] is None or x - dots[last[l]][0] >= sep]
        if free: dots.append([x, free[0], [i]]); last[free[0]] = len(dots) - 1
        else: j = min((last[l] for l in range(lanes)), key=lambda j: abs(dots[j][0] - x)); dots[j][2].append(i)
    return [tuple(d) for d in dots]
def _lab(v): return f'<span style="font-size:12px;color:{L.LABCOL.get(v, "#C3CFDA")}">{L.esc(v)}</span>'
COLOUR_NOTE = 'B cyan, M6 orange: bold when above that model\'s threshold, grey when below.'   # L11 4b
CHAIN = L.attack_map.matrix_order()                                      # 3b-r12: ATT&CK v20.1 Enterprise matrix order (replaces the r11g order), "Unclassified" last
def swim_frame(HF):
    """one dot per (alert, tactic); an alert without a tactic is one dot in "Unclassified" - display only"""
    out = []
    for r in HF.itertuples():
        ts = [x.strip() for x in str(r.tactics or '').split(',') if x.strip()] or ['Unclassified']
        for t in ts:
            out.append(dict(row=int(r.row), tactic=t, lane=(f'{t} · {L.TACTIC_ID[t]}' if t in L.TACTIC_ID else t), t=L.local_naive(r.start), priority=r.priority,
                            when=L.fmt_time(r.start), severity=r.severity, tier=r.tier, tactics=r.tactics or 'Unclassified', session=str(r.sid)))
    D = pd.DataFrame(out, columns=['row', 'tactic', 'lane', 't', 'priority', 'when', 'severity', 'tier', 'tactics', 'session'])
    order = L.attack_map.lane_order(D.tactic)                             # 3b-r12: matrix order, other labels after, "Unclassified" last
    lanes = [(f'{t} · {L.TACTIC_ID[t]}' if t in L.TACTIC_ID else t) for t in order]
    return D, lanes
SW_W = 1084                     # 3b-r11h 7: plot width (px) of the swimlane at 1440 px (y-label column fixed at YLAB) - the reference for stacking / segment widths
YLAB, LANE_H, STEP, SIZE, DIAM = 240, 38, 11, 80, 11        # lane-label column, lane height, vertical stack step, marker area, overlap distance (one marker incl. ring)
SEG_MIN, BRK_W = 120, 96                                    # minimum segment width, break marker width (px at the reference width)
def gap_text(sec):
    d, r = divmod(int(sec), 86400); h, r = divmod(r, 3600); m = r // 60
    return (f'{d} d {h} h' if d else (f'{h} h {m} min' if h else f'{m} min'))
def swim_layout(D, W=SW_W):
    """3b-r11h 7: x position (px at the reference width) of every dot on a time axis split at long empty gaps, and its vertical slot.
    (b) gaps between consecutive alert times longer than max(1 h, 20 % of the span) split the axis into segments (width ~ span, >= 120 px)
    with a break marker between them. (a) per lane, dots closer than one marker diameter stack vertically: centre, above, below (highest
    priority first, then time); a dot with no free slot is not drawn and is counted in a "+N" marker next to the nearest drawn dot.
    Returns (D with x, slot, shown, plus_of), segments [dict(lo, hi, x0, x1)], breaks [dict(x0, x1, label, gap_s)], plus markers."""
    D = D.copy(); ts = sorted(set(D.t)); span = (ts[-1] - ts[0]).total_seconds() if ts else 0; G = max(3600.0, 0.2 * span)
    segs = [[ts[0], ts[0]]] if ts else []
    for a_, b_ in zip(ts, ts[1:]):
        if (b_ - a_).total_seconds() > G: segs.append([b_, b_])
        else: segs[-1][1] = b_
    nb = len(segs) - 1; R = W - nb * BRK_W; sp = [max((b_ - a_).total_seconds(), 0.0) for a_, b_ in segs]
    w = [R / len(segs)] * len(segs) if sum(sp) == 0 else [R * x / sum(sp) for x in sp]
    for _ in range(len(segs)):                                              # minimum width; the rest shared in proportion to the span
        low = [k for k, x in enumerate(w) if x < SEG_MIN]
        if not low: break
        fixed = set(low) | {k for k, x in enumerate(w) if x == SEG_MIN}; rest = R - SEG_MIN * len(fixed); tot = sum(sp[k] for k in range(len(segs)) if k not in fixed)
        w = [SEG_MIN if k in fixed else (rest * sp[k] / tot if tot else rest / (len(segs) - len(fixed))) for k in range(len(segs))]
    S, B, x = [], [], 0.0
    for k, ((a_, b_), wk) in enumerate(zip(segs, w)):
        pad = max((b_ - a_) * 0.04, dt.timedelta(seconds=30)); S.append(dict(lo=a_ - pad, hi=b_ + pad, x0=x, x1=x + wk)); x += wk
        if k < nb: B.append(dict(x0=x, x1=x + BRK_W, gap_s=(segs[k + 1][0] - b_).total_seconds(), label=f'… {gap_text((segs[k + 1][0] - b_).total_seconds())} …')); x += BRK_W
    def xpos(t):
        for g in S:
            if g['lo'] <= t <= g['hi']: return g['x0'] + (t - g['lo']) / (g['hi'] - g['lo']) * (g['x1'] - g['x0'])
        return np.nan
    D['x'] = [xpos(t) for t in D.t]; D['slot'] = 0; D['shown'] = True; D['plus_of'] = -1
    order = D.assign(_r=D.priority.map(L.PRANK)).sort_values(['_r', 't', 'row'], kind='stable').index
    placed = {}                                                             # (lane, slot) -> [x]
    for i_ in order:
        ln, xi = D.at[i_, 'lane'], D.at[i_, 'x']
        for sl in (0, -1, 1):
            if all(abs(xi - xx) >= DIAM for xx in placed.get((ln, sl), [])):
                placed.setdefault((ln, sl), []).append(xi); D.at[i_, 'slot'] = sl; break
        else: D.at[i_, 'shown'] = False
    P_ = []
    for i_ in D.index[~D.shown]:                                           # "+N": next to the nearest drawn dot of the same lane
        V = D[D.shown & (D.lane == D.at[i_, 'lane'])]; j_ = (V.x - D.at[i_, 'x']).abs().idxmin(); D.at[i_, 'plus_of'] = j_
    for j_, G_ in D[~D.shown].groupby('plus_of'):
        P_.append(dict(x=D.at[j_, 'x'], lane=D.at[j_, 'lane'], slot=int(D.at[j_, 'slot']), n=len(G_), label=f'+{len(G_)}',
                       hidden=' | '.join(f'{r.when} {r.priority} {r.session}' for r in G_.itertuples())))
    return D, S, B, P_
def swim_ticks(S, multiday):
    """per segment 5-8 ticks (fewer on a narrow segment), labels by the segment's span; a date prefix on a segment's first tick when the
    view spans several days; never two identical labels -> [(x, label)]"""
    out, seen = [], set()
    for g in S:
        wk = g['x1'] - g['x0']; nmax = max(1, min(8, int(wk // 100))); nmin = min(5, nmax)
        fmt = L.time_fmt(g['lo'], g['hi'])[0]
        for k, t in enumerate(L.time_ticks(g['lo'], g['hi'], nmin, nmax)):
            lab = t.strftime(('%d %b ' if (multiday and k == 0 and not fmt.startswith('%d')) else '') + fmt)
            xx = g['x0'] + (t - g['lo']) / (g['hi'] - g['lo']) * wk
            if lab not in seen and g['x0'] + 18 <= xx <= g['x1'] - 18: out.append((round(xx, 3), lab)); seen.add(lab)
        if not any(g['x0'] <= x_ <= g['x1'] for x_, _ in out):                 # a narrow segment (e.g. one alert): one label at its centre
            t = g['lo'] + (g['hi'] - g['lo']) / 2; lab = t.strftime(('%d %b ' if multiday else '') + '%H:%M')
            if lab not in seen: out.append((round((g['x0'] + g['x1']) / 2, 3), lab)); seen.add(lab)
    return sorted(out)
def swim_chart(D, lanes, S, B, P_, W=SW_W):
    """3b-r11h 7: lanes = tactics (kill-chain order); x = alert start on the split axis; colour + shape = priority (P4 hollow); stacked dots,
    "+N" markers, break markers labelled with the gap; no connecting lines"""
    sc = alt.Scale(domain=list(L.PCOL), range=list(L.PCOL.values())); p4 = "datum.priority == 'P4'"
    sel = alt.selection_point(name='pick', fields=['row'], on='click'); li = {l: k for k, l in enumerate(lanes)}; nl = len(lanes)
    DD = D[D.shown].assign(y=lambda d: [li[l] + s_ * STEP / LANE_H for l, s_ in zip(d.lane, d.slot)])
    multiday = len({g['lo'].date() for g in S} | {g['hi'].date() for g in S}) > 1
    tk = swim_ticks(S, multiday) + [(round((b['x0'] + b['x1']) / 2, 3), b['label']) for b in B]
    lab = ' : '.join(f"datum.value == {x!r} ? {json.dumps(t)}" for x, t in tk) + " : ''" if tk else "''"
    xs = alt.Scale(domain=[0, W], nice=False, zero=False)
    xax = alt.Axis(values=[x for x, _ in tk], labelExpr=lab, labelOverlap=False, grid=False, title=None, labelFontSize=11)
    ys = alt.Scale(domain=[nl - 0.5, -0.5], nice=False, zero=False)
    yax = alt.Axis(values=list(range(nl)), labelExpr=f'{json.dumps(lanes)}[datum.value]', labelLimit=YLAB - 10, labelFontSize=12, labelColor='#C3CFDA', grid=False, ticks=False,
                   domain=False, title=None, minExtent=YLAB, maxExtent=YLAB)
    base_y = alt.Y('y:Q', scale=ys, axis=yax)
    dots = alt.Chart(DD).mark_point(filled=True, size=SIZE, strokeWidth=2, opacity=1).encode(
        x=alt.X('x:Q', scale=xs, axis=xax), y=base_y,
        shape=alt.Shape('priority:N', scale=alt.Scale(domain=list(L.PSHAPE), range=list(L.PSHAPE.values()))),
        fill=alt.condition(p4, alt.value('transparent'), alt.Color('priority:N', scale=sc)),
        stroke=alt.condition(p4, alt.Color('priority:N', scale=sc), alt.value(L.CH_PANEL)),
        tooltip=[alt.Tooltip('when:N', title='time'), alt.Tooltip('priority:N'), alt.Tooltip('severity:N'), alt.Tooltip('tier:N'), alt.Tooltip('tactics:N'),
                 alt.Tooltip('session:N')]).add_params(sel)
    layers = []
    if B: layers.append(alt.Chart(pd.DataFrame(B)).mark_rect(color='#0A1118', opacity=1).encode(x=alt.X('x0:Q', scale=xs, axis=xax), x2='x1:Q',
                                                                                              tooltip=[alt.Tooltip('label:N', title='gap without alerts')]))
    if P_:
        PP = pd.DataFrame(P_).assign(y=lambda d: [li[l] + s_ * STEP / LANE_H for l, s_ in zip(d.lane, d.slot)])
        layers.append(alt.Chart(PP).mark_text(align='left', dx=8, fontSize=10, color='#A9B8C6').encode(x=alt.X('x:Q', scale=xs, axis=xax), y=base_y, text='label:N',
                                                                                                         tooltip=[alt.Tooltip('hidden:N', title='more alerts here (all in the table)')]))
    ch = alt.layer(*layers, dots) if layers else dots
    return L.chart_style(ch.properties(height=LANE_H * nl, padding={'left': 0, 'right': 6, 'top': 6, 'bottom': 0}))
def _dtv(t): return alt.DateTime(year=t.year, month=t.month, date=t.day, hours=t.hour, minutes=t.minute, seconds=t.second)
def _open_from_timeline(row):
    ss = st.session_state; ss.card_row = int(row); ss.page = 'card'; ss.card_from = 'timeline'; ss['qver'] = ss.get('qver', 0) + 1
    ss['tl_swim_ver'] = ss.get('tl_swim_ver', 0) + 1; L.url_sync(ss); st.rerun()   # a new chart key next time: no stale selection
TL_FILTERS = (('tl_f_prio', 'Priority'), ('tl_f_tier', 'Tier'), ('tl_f_tactic', 'Tactic'), ('tl_f_status', 'Status'))
def tl_filters(Q):
    """3b-r11f 2: the console's priority / tier / tactic / status multiselects, under the time window (Alerts view)"""
    ss = st.session_state; fc = st.columns(4)
    opts = dict(tl_f_prio=['P1', 'P2', 'P3', 'P4'], tl_f_tier=['HIGH', 'MEDIUM', 'LOW'],
                tl_f_tactic=app_console.tactic_options(Q), tl_f_status=['open', 'Confirm', 'False alarm', 'Escalate'])   # 3b-r12: v20.1 tactics present
    out = {}
    for (k, lab_), c_ in zip(TL_FILTERS, fc):
        if k in ss: ss[k] = [v for v in ss[k] if v in opts[k]]
        out[k] = c_.multiselect(lab_, opts[k], key=k)
    return out
def alerts_view(data, Q, h, tb, tm):
    ss = st.session_state; mode = data['mode']; lab = _labels(data)
    H = Q[Q.host == h].assign(_t=lambda d: pd.to_datetime(d.start, utc=True, format='ISO8601')).sort_values(['_t', 'row'], kind='stable').reset_index(drop=True)
    n_host = len(H); ss['timeline_total'] = n_host                       # 3b-r11h 5: KPI cards and tactics-seen are host-wide (no window, no filter)
    if not len(H): L.html(L.panel(f'<span style="font-size:14px;color:#A9B8C6">No alert on {L.esc(h)}.</span>')); return
    t0, t1 = H._t.min(), H._t.max(); dur = (t1 - t0).total_seconds()
    pc = H.priority.value_counts(); sev = max(H.severity, key=lambda s: L.xp.SEV_RANK[s]); crit = sev == 'Critical'
    sevk = (f'<div style="padding:18px;border:1px solid {"#4A1A26" if crit else "#1E2A35"};border-radius:10px;background:{"#160B10" if crit else "#0D141B"};display:flex;flex-direction:column;gap:6px">'
            f'<span style="font-family:{L.MONO};font-size:11px;color:{"#FF8FA3" if crit else "#8FA3B5"};letter-spacing:0.1em">PEAK SEVERITY</span>'
            f'<span style="font-family:{L.DISP};font-size:30px;font-weight:600;color:{L.SEVCOL.get(sev)}">{L.esc(sev)}</span>'
            f'<span style="font-size:13px;color:#A9B8C6">highest matched severity on this host</span></div>')
    L.html(L.kpi_grid([
        L.kpi('ALERTS', f'{len(H)}', ' · '.join(f'{t} {k}' for t, k in H.tier.value_counts().items()), vsize=30),
        L.kpi('ACTIVE WINDOW', f'{int(dur // 3600)} h {int(dur % 3600 // 60)} min', f'{L.fmt_time(H.start.iloc[0])} → {L.fmt_time(H.start.iloc[-1])}', vsize=30), sevk,
        L.kpi('PRIORITY', ' · '.join(f'{pc.get(p, 0)} {p}' for p in ('P1', 'P2', 'P3', 'P4') if pc.get(p, 0)), 'ranked inside the alert console', vsize=30)], minw=200))
    first = {}
    for t, s in zip(H.start, H.tactics):
        for x in [y.strip() for y in s.split(',') if y.strip()]:
            if x not in first: first[x] = t
    dsev = L.attack_map.display_severity                                  # 3b-r12: Stealth / Defense Impairment are not in explain.SEVERITY
    cards = ''.join(f'<div style="padding:12px;border-radius:8px;border:1px solid {L.SEVCOL.get(dsev(x), "#23394A")}55;background:#0A1118;display:flex;flex-direction:column;gap:4px;min-height:84px">'
                    f'<span style="font-family:{L.MONO};font-size:11px;color:#8FA3B5">{L.esc(L.TACTIC_ID.get(x, ""))}</span>'
                    f'<span style="font-size:14px;font-weight:600;color:{L.SEVCOL.get(dsev(x), "#E6EDF3")}">{L.esc(x)}</span>'
                    f'<span style="font-family:{L.MONO};font-size:12px;color:#C3CFDA">{L.esc(L.fmt_time(t))}</span></div>' for x, t in first.items())
    L.html(L.panel(L.h2('Tactics Seen on This Host', 'first time seen') + (f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px">{cards}</div>' if cards else
                   '<span style="font-size:13px;color:#8FA3B5">No tactic indicator matched on this host\'s alerts (all Unclassified).</span>')))
    # ---- 3b-r11h 5: the time window and the four filters sit inside the Alert Timeline panel (they narrow the swimlane and the table only)
    panel = st.container(key='tl_panel')
    with panel:
        L.html(f'<div style="display:flex;justify-content:space-between;align-items:flex-end;gap:12px;flex-wrap:wrap">{L.h2("Alert Timeline", "attack chain · one lane per tactic · click a dot to open its evidence card")}'
               f'{L.prio_legend(shapes=True)}</div>')
        HT = [L.local_naive(t) for t in H.start]; win = None
        if len(set(HT)) > 1:                                                 # window range = first to last ALERT on this host; bin / step / format as the console
            ax = L.time_axis(HT); lo, hi = ax['lo'], ax['hi']; step = dt.timedelta(seconds=ax['sec']); k = f'tl_win_{h}'; sw = ss.get('_tlwin')
            snap = lambda t: min(hi, max(lo, lo + step * round((t - lo) / step)))  # any value (URL, other tab, older state) snapped to this bin grid
            v0 = tuple(ss[k]) if k in ss else ((sw[1], sw[2]) if (sw and sw[0] == h) else (lo, hi)); cw = (snap(v0[0]), snap(v0[1]))
            cw = cw if cw[0] < cw[1] else (lo, hi)
            if k not in ss or tuple(ss[k]) != cw: ss[k] = cw
            ss['timeline_axis'] = ax
            win = st.slider(f'Time window ({L.local_tz_name()})', min_value=lo, max_value=hi, step=step, format=L.time_fmt(lo, hi)[1], key=k)
            if tuple(win) == (lo, hi): ss.pop('_tlwin', None); win = None
            else: ss['_tlwin'] = (h, win[0], win[1])
        ss['timeline_window'] = win; sel_ = tl_filters(Q)
    HF = H
    if win is not None:
        loc = pd.Series(HT); HF = HF[((loc >= win[0]) & (loc < win[1])).values]
    if sel_['tl_f_prio']: HF = HF[HF.priority.isin(sel_['tl_f_prio'])]
    if sel_['tl_f_tier']: HF = HF[HF.tier.isin(sel_['tl_f_tier'])]
    if sel_['tl_f_tactic']: HF = HF[[any(t in [x.strip() for x in str(s_).split(',')] for t in sel_['tl_f_tactic']) for s_ in HF.tactics]]
    if sel_['tl_f_status']: HF = HF[HF.status.isin(sel_['tl_f_status'])]
    HF = HF.reset_index(drop=True); ss['timeline_rows'] = HF.drop(columns='_t')                      # for the headless tests (the table's rows)
    g = '132px 24px 72px 104px minmax(0,1fr) 88px 60px 60px 44px 84px' + (' 84px' if lab is not None else '')
    rows = ''.join(_row(ss, r.row, g, [
        _start(r.start), f'<span style="width:12px;height:12px;border-radius:50%;background:{L.PCOL.get(r.priority)};justify-self:center"></span>', L.tier_cell(r.tier),
        f'<span style="font-family:{L.MONO};font-size:12px;font-weight:600;color:{L.SEVCOL.get(r.severity)}">{L.esc(r.severity.upper())}</span>',
        f'<span class="td-tactics" style="font-size:12px;color:#C3CFDA;justify-self:stretch;text-align:center;white-space:normal;line-height:1.4">{L.esc(r.tactics or "-")}</span>', _t(r.sid),
        L.score(r.B_score, tb, 'B'), L.score(r.M6_score, tm, 'M6'), L.prio_chip(r.priority, size=11, minw=34),
        f'<span style="font-size:12px;color:#A9B8C6">{L.esc(r.status)}</span>'] + ([_lab(lab[int(r.row)])] if lab is not None else [])) for r in HF.itertuples())
    with panel:                                                                 # swimlane, count, table under the controls
        if len(HF):
            D, lanes = swim_frame(HF); D, S_, B_, P_ = swim_layout(D); ss['timeline_swim'] = D; ss['timeline_lanes'] = lanes
            ss['timeline_segments'] = S_; ss['timeline_breaks'] = B_; ss['timeline_plus'] = P_
            ev = st.altair_chart(swim_chart(D, lanes, S_, B_, P_), theme=None, width='stretch', on_select='rerun', key=f'tl_swim_{ss.get("tl_swim_ver", 0)}')
            pts = (ev.selection.get('pick') if ev and getattr(ev, 'selection', None) else None) or []
            if pts and pts[0].get('row') is not None: _open_from_timeline(pts[0]['row'])
        else: ss['timeline_swim'] = pd.DataFrame(); ss['timeline_lanes'] = []
        L.html(f'<div id="tl-count" style="font-family:{L.MONO};font-size:12px;color:#A9B8C6;margin:4px 0 2px 0">{len(HF)} of {n_host} alerts shown</div>')
        L.links(_list('Alert Timeline', '', [L.start_head(), '', 'TIER', 'SEVERITY', 'TACTICS', 'SESSION', 'B', 'M6', 'PRI', 'STATUS'] + (['REPLAY LABEL'] if lab is not None else []),
                      rows, g, '', 'The view lists every alert on the chosen host in time order. ' + COLOUR_NOTE, bare=True)
                + ('' if len(HF) else '<span style="font-size:13px;color:#8FA3B5">No alert matches the filters.</span>'))
def finder(data, h, win, q, warm, tb, tm):
    ss = st.session_state; mode = data['mode']; S = data['res']['sessions']; lab = _labels(data); hasw = 'warmup' in S
    I = host_index(data, h)
    # ---- D2f.7 order / tier filter / pages (display only)
    c1, c2, c3, c4 = st.columns([1.1, 1.6, 2.2, 1.6], vertical_alignment='bottom')
    srt = c1.radio('Order', SORTS, horizontal=True, key='fd_sort'); tf = c2.radio('Tier', TIERF, horizontal=True, key='fd_tier')
    ss['_tls'] = srt; ss['_tlt'] = tf
    H = S[S.host == h].assign(_t=lambda d: pd.to_datetime(d.start, utc=True, format='ISO8601'))
    H = H.assign(row=H.index.astype(int)).sort_values(['_t', 'row'], ascending=(srt == 'oldest'), kind='stable')
    if mode == 'LIVE' and hasw and not warm: H = H[~H.warmup.astype(bool)]
    if win is not None:
        loc = H._t.map(lambda t: L.to_local(t).replace(tzinfo=None)); H = H[(loc >= win[0]) & (loc <= win[1])]
    if q.strip(): H = H[I.loc[H.row, 'text'].str.contains(q.strip().lower(), regex=False).values]
    tiers = H.tier.where(H.tier.map(lambda x: isinstance(x, str)), '').astype(str)
    if tf == 'alerts only': H = H[(tiers != '').values]
    elif tf == 'no alert': H = H[(tiers == '').values]
    total = len(H); npg = max(1, -(-total // FINDER_MAX))
    sig = (data['id'], h, q.strip().lower(), bool(warm), None if win is None else tuple(win), srt, tf)
    if ss.get('_fd_sig') is not None and ss['_fd_sig'] != sig: ss['fd_page'] = 0                     # a new filter starts at page 1
    ss['_fd_sig'] = sig; pg = min(max(int(ss.get('fd_page', 0) or 0), 0), npg - 1)
    with c4:
        b1, b2 = st.columns(2)
        if b1.button('← Previous', key='fd_prev', disabled=pg == 0, width='stretch'): ss['fd_page'] = pg - 1; st.rerun()
        if b2.button('Next →', key='fd_next', disabled=pg >= npg - 1, width='stretch'): ss['fd_page'] = pg + 1; st.rerun()
    ss['fd_page'] = pg
    V = H.iloc[pg * FINDER_MAX:(pg + 1) * FINDER_MAX]; J = I.loc[V.row]
    ss['finder_rows'] = V.drop(columns='_t').assign(procs=J.procs.values, root=J.root.values); ss['finder_total'] = total; ss['finder_page'] = (pg, npg)   # for the headless tests
    g = '132px 24px 72px 80px minmax(0,1fr) 88px 130px 130px' + (' 84px' if lab is not None else '')
    rows = ''.join(_row(ss, r.row, g, [
        _start(r.start), '<span></span>', L.tier_cell(r.tier if isinstance(r.tier, str) else '', warm=hasw and bool(r.warmup)),
        f'<span style="font-family:{L.MONO};font-size:12px;color:#C3CFDA">{int(n)}</span>',
        f'<span style="font-family:{L.MONO};font-size:12px;color:#E6EDF3;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:100%">{L.esc(rp)}</span>', _t(r.sid),
        L.score(r.B_score, tb, 'B', warm=hasw and bool(r.warmup), thr=True), L.score(r.M6_score, tm, 'M6', warm=hasw and bool(r.warmup), thr=True)]
        + ([_lab(lab[int(r.row)])] if lab is not None else [])) for r, n, rp in zip(V.itertuples(), J.procs, J.root))
    x0, x1 = (pg * FINDER_MAX + 1, pg * FINDER_MAX + len(V)) if len(V) else (0, 0)
    cnt = (f'rows {x0:,}-{x1:,} of {total:,} · page {pg + 1} of {npg} · {"newest" if srt == "newest" else "oldest"} first'
           + f' · {int((S.host == h).sum()):,} sessions on {L.esc(h)}' + (' · warm-up hidden' if (mode == 'LIVE' and hasw and not warm) else ''))
    c3.markdown(f'<div id="finder-pager" style="font-family:{L.MONO};font-size:12px;color:#A9B8C6;padding-bottom:12px;text-align:right">rows {x0:,}-{x1:,} of {total:,}</div>', unsafe_allow_html=True)
    extra = (f'<span id="finder-count" style="font-family:{L.MONO};font-size:12px;color:#A9B8C6;margin:6px 0 8px 0">{cnt}</span>'
             + ('' if len(V) else '<span style="font-size:13px;color:#8FA3B5;padding:10px">no session matches the filters</span>'))
    L.links(_list('Session Finder', 'click a row to open its card', [L.start_head(), '', 'TIER', 'PROCESSES', 'ROOT PROGRAM', 'SESSION', 'B / THRESHOLD', 'M6 / THRESHOLD']
                  + (['REPLAY LABEL'] if lab is not None else []), rows, g, extra,
                  'Scores and tiers are the import result\'s own; a session without an alert has no priority. ' + COLOUR_NOTE   # L11 4b
                  + (' Warm-up sessions never alert by design (novelty base): grey "warm-up", scores always grey.' if mode == 'LIVE' else '')))
def render(data, open_card):
    ss = st.session_state; Q = app_console.queue_frame(data); mode = data['mode']; S = data['res']['sessions']
    b = L.bundle(); tb, tm = float(b['B']['W080']), float(b['M6']['W080'])
    for w, sh in SHADOW:                                                        # widget values survive other pages (and come from the URL)
        if w not in ss and sh in ss: ss[w] = ss[sh]
    if ss.get('tl_view') not in VIEWS: ss['tl_view'] = 'Alerts'
    view = ss['tl_view']
    if view == 'Alerts': hc = Q.host.value_counts(); hosts = list(hc.index); fmt = lambda x: f'{x} ({hc[x]} alert{"s" if hc[x] != 1 else ""})'
    else: hc = S.host.value_counts(); hosts = sorted(hc.index, key=lambda x: (-hc[x], str(x))); fmt = lambda x: f'{x} ({hc[x]:,} session{"s" if hc[x] != 1 else ""})'
    if ss.get('tl_host') not in hosts: ss.pop('tl_host', None)
    a, c = st.columns([3.2, 1], vertical_alignment='bottom')
    h = c.selectbox('Host', hosts, format_func=fmt, key='tl_host') if hosts else None
    sub = ('Every alert on one host in time order, so an analyst sees the attack as a chain, not as separate alerts.' if view == 'Alerts'
           else 'Every session of one host, with or without an alert, newest first; click a row to open its card.') + f' Times in {L.esc(L.local_tz_name())}.'
    with a: L.html(L.title('// MULTI-STAGE VIEW', 'Host Timeline' + (f' · <span style="font-family:{L.MONO}">{L.esc(h)}</span>' if h else ''), sub).replace('margin:6px 0 18px 0', 'margin:6px 0 0 0'))
    view = st.radio('View', VIEWS, horizontal=True, key='tl_view', label_visibility='collapsed')     # D2e.5: tabs under the title
    ss['_tlv'] = view; ss['_tlh'] = h
    if h is None: L.html(L.panel('<span style="font-size:14px;color:#A9B8C6">No alerts in the loaded data.</span>')); return
    # ---- one local time-window filter (both views): the host's whole session span
    if view == 'Alerts': ss.pop('timeline_window', None); alerts_view(data, Q, h, tb, tm); return   # 3b-r11h 5: the Alerts view keeps its window inside the panel
    f1, f2, f3 = st.columns([1.3, 2.6, 1.1], vertical_alignment='bottom')
    q = f1.text_input('Search programs and command lines', key='fd_q', placeholder='e.g. powershell, \\temp\\, -enc') if view == 'All sessions' else ''
    warm = (f3.toggle('Include warm-up sessions', key='fd_warm') if (mode == 'LIVE' and 'warmup' in S) else True) if view == 'All sessions' else bool(ss.get('_tlwarm'))
    if view == 'All sessions': ss['_tlq'] = q; ss['_tlwarm'] = bool(warm) if (mode == 'LIVE' and 'warmup' in S) else False
    T = pd.to_datetime(S.start[S.host == h], utc=True, format='ISO8601'); win = None
    if len(T) > 1:
        lo, hi = [L.to_local(x).replace(tzinfo=None, microsecond=0) for x in (T.min(), T.max())]; hi = hi + dt.timedelta(seconds=1)
        if hi > lo + dt.timedelta(seconds=1):
            k = f'tl_swin_{h}'; sw = ss.get('_tlwin')                     # 3b-r11h 5: own key (own range); the window is carried across the tabs by _tlwin
            v0 = tuple(ss[k]) if k in ss else ((sw[1], sw[2]) if (sw and sw[0] == h) else (lo, hi)); cw = (max(lo, min(v0[0], hi)), min(hi, max(v0[1], lo)))   # the same window, clamped to this tab's own range
            cw = cw if cw[0] < cw[1] else (lo, hi)
            if k not in ss or tuple(ss[k]) != cw: ss[k] = cw
            win = f2.slider(f'Time window ({L.local_tz_name()})', min_value=lo, max_value=hi, step=dt.timedelta(minutes=1), format='DD MMM HH:mm', key=k)
            if tuple(win) == (lo, hi): ss.pop('_tlwin', None); win = None
            else: ss['_tlwin'] = (h, win[0], win[1])
    ss['timeline_window'] = win
    finder(data, h, win, q, warm, tb, tm)
