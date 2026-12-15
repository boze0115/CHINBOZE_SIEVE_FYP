"""P3 Stage 3b - shared helpers for the SIEVE demo GUI (display only; D2, D2a, D2.6a, D2.7a).
The frozen library is imported HERE and only here (`import explain as xp`; importer.py is reached as xp.imp). Every screen uses
app_lib.xp / app_lib.imp. A later frozen revision of the tactic rules is swapped in by changing that one import line.
Nothing in this file computes a feature, score, tier, SHAP value, tactic, severity or priority: it loads the frozen bundle,
builds the frozen Explainer, formats times, stores analyst decisions (never read by model code, D2a.7), keeps LIVE imports in a
server-side store keyed by import id (D2c), carries the view state in the URL and styles the page as the approved canvas (D2c.1).
D2f (display polish after the Windows run): short zone label "UTC+8" everywhere; distinct priority colours; centred chips; header in three
zones (logo left, navigation centred on the page, badges right); table / tab / SHAP-panel layout rules."""
import os, re, sys, csv, json, pickle, hashlib, platform, threading, warnings, urllib.parse, datetime as dt, html as _html
import numpy as np, pandas as pd, streamlit as st, altair as alt
# the ONE warning the GUI may silence (importer.py's str.contains on flag regexes; result unaffected - D2.6 outcome)
warnings.filterwarnings('ignore', message='This pattern is interpreted as a regular expression, and has match groups', category=UserWarning)
GUI = os.path.dirname(os.path.abspath(__file__)); M6D = os.path.dirname(GUI)
if GUI not in sys.path: sys.path.insert(0, GUI)
import explain as xp                                                   # <- the single import point of the frozen library
imp = xp.imp
GLOSSARY = os.path.join(M6D, 'review', 'r27', 'r27_feature_glossary.csv')                       # D2.7a
BUNDLE = os.path.join(GUI, 'bundle', 'demo_bundle_D.joblib')
CACHE = os.environ.get('SIEVE_CACHE_DIR', os.path.join(GUI, 'cache'))                             # REPLAY cache, LIVE import folders
STATE = os.environ.get('SIEVE_STATE_DIR', os.path.join(GUI, 'demo_state'))                        # analyst decisions (demo only)
AINCEPTION = os.environ.get('AINCEPTION_DIR', os.path.join(M6D, '..', '..', 'AInception'))         # as accept_d26.py
P3SHA = os.path.join(M6D, 'P3_SHA256.txt')
MODES = {'REPLAY': 'REPLAY · test data', 'LIVE': 'LIVE'}                 # L11 item 3: header chip wording (LIVE chip = "LIVE · <import id>")
PCOL = {'P1': '#FF4D5E', 'P2': '#FF9F43', 'P3': '#F5C542', 'P4': '#A9B8C6'}                      # D2f.2: P1 red, P2 orange, P3 yellow, P4 grey
PLAB = {'P1': '#FF8A95', 'P2': '#FFC285', 'P3': '#F8D97A', 'P4': '#C3CFDA'}                      # matching lighter label tones
PMEAN = {'P1': 'act now', 'P2': 'today', 'P3': 'review', 'P4': 'watch'}
TIERS = {'HIGH': 'both models', 'MEDIUM': 'session model only', 'LOW': 'process model only'}
SEVCOL = {'Critical': '#FF7A90', 'High': '#FFA066', 'Medium': '#F5C542', 'Low': '#8DB4E2', 'Unclassified': '#C3CFDA'}
LABCOL = {'malicious': '#FF9A85', 'BL': '#F5C76B', 'benign': '#7DD3A8'}
import attack_map                                                       # 3b-r12: versioned ATT&CK mapping (display only)
class _TacticIDs(dict):
    """3b-r12: tactic -> ATT&CK ID from gui/indicator_ref.json "tactic_ids" (all 15 v20.1 Enterprise tactics; loaded and hash-checked on
    first use, so a page that shows no tactic ID never opens the file). explain.TACTICS keeps the pre-v19 label and is not used for display."""
    def _l(self):
        if not dict.__len__(self): dict.update(self, attack_map.tactic_ids())
        return self
    def __getitem__(self, k): return dict.__getitem__(self._l(), k)
    def __contains__(self, k): return dict.__contains__(self._l(), k)
    def __iter__(self): return dict.__iter__(self._l())
    def __len__(self): return dict.__len__(self._l())
    def get(self, k, d=None): return dict.get(self._l(), k, d)
    def items(self): return dict.items(self._l())
    def keys(self): return dict.keys(self._l())
    def values(self): return dict.values(self._l())
TACTIC_ID = _TacticIDs()
DEC_COLS = ['time', 'mode', 'dataset', 'host', 'sid', 'decision', 'note']                # dataset = 'REPLAY' or the LIVE import id (3b-r1 3)
# ------------------------------------------------------------------ hashes
def sha256(path, progress=None, label=''):
    """SHA-256 of a file, read in 16 MB chunks; progress(fraction, text) is called for large files."""
    h = hashlib.sha256(); n = os.path.getsize(path); done = 0
    with open(path, 'rb') as f:
        while True:
            b = f.read(1 << 24)
            if not b: break
            h.update(b); done += len(b)
            if progress and n > (1 << 28): progress(done / n, f'{label}: {done / 2**30:.1f} of {n / 2**30:.1f} GB')
    return h.hexdigest()
def registered(rel):
    """the hash P3_SHA256.txt registers for a path relative to 06_models (None if not registered)"""
    want = [l.split()[0] for l in open(P3SHA) if l.strip().endswith(rel)] if os.path.exists(P3SHA) else []
    return want[-1] if want else None
def env_key():
    import sklearn, shap
    return dict(python=platform.python_version(), platform=platform.system(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, shap=shap.__version__)
# ------------------------------------------------------------------ frozen bundle, glossary, Explainer (loaded once per server)
@st.cache_resource(show_spinner='Loading the model bundle...')   # L11 4b
def bundle(): return imp.load_bundle(BUNDLE)
@st.cache_resource(show_spinner=False)
def glossary(): return xp.load_glossary(GLOSSARY, bundle())
@st.cache_resource(show_spinner='Preparing the SHAP explainers...')
def explainer(): return xp.Explainer(bundle(), glossary())
# ------------------------------------------------------------------ times: stored UTC, shown in the laptop's local zone
def to_local(x):
    t = pd.Timestamp(x); t = t.tz_localize('UTC') if t.tzinfo is None else t.tz_convert('UTC')
    return t.to_pydatetime().astimezone()
def tzlabel(d):
    m = int(d.utcoffset().total_seconds() // 60); s = '+' if m >= 0 else '-'; h, mm = divmod(abs(m), 60)
    return f'UTC{s}{h}' + (f':{mm:02d}' if mm else '')
def fmt_day(x):
    d = to_local(x); return d.strftime('%d %b %Y %H:%M') + ' ' + tzlabel(d)
def fmt_time(x, year=False):
    if x is None or (isinstance(x, float) and np.isnan(x)) or str(x) == '': return ''
    d = to_local(x); return d.strftime('%d %b %Y %H:%M:%S' if year else '%d %b %H:%M:%S') + ' ' + tzlabel(d)
def local_tz_name():
    """D2f.1: always the short form, e.g. "UTC+8" (never a long Windows zone name)"""
    return tzlabel(dt.datetime.now().astimezone())
def fmt_clock(x):
    """table Start cells (D2f.1): day and time without the zone, e.g. "05 Nov 17:54:08"; the zone is in the column header"""
    if x is None or (isinstance(x, float) and np.isnan(x)) or str(x) == '': return ''
    return to_local(x).strftime('%d %b %H:%M:%S')
def fmt_short(x):
    """e.g. "30 Oct 22:53" (strip end labels, D2f.5)"""
    return to_local(x).strftime('%d %b %H:%M')
def start_head(): return f'START ({local_tz_name()})'
# ------------------------------------------------------------------ 3b-r11g shared chart style (Altair, bundled with Streamlit: offline, no CDN)
CH_AXIS, CH_GRID, CH_PANEL = '#8FA3B5', '#1E2A35', '#0D141B'
PRANK = {'P1': 0, 'P2': 1, 'P3': 2, 'P4': 3}
PSHAPE = {'P1': 'circle', 'P2': 'diamond', 'P3': 'triangle-up', 'P4': 'circle'}          # P4 drawn hollow (matches the dashed P4 chip)
PSYM = {'P1': '●', 'P2': '◆', 'P3': '▲', 'P4': '○'}
def local_naive(x):
    """a start time as naive local wall-clock time (what the charts plot; Vega reads naive ISO times as local and shows them unchanged)"""
    return to_local(x).replace(tzinfo=None)
def chart_style(ch):
    """one look for every chart: transparent on the panel colour, recessive grid, muted axis text, no Vega legend (an HTML legend with
    the P1..P4 text is drawn beside each chart), SVG rendering, no action menu"""
    return (ch.configure(background='transparent', font='Inter, system-ui, sans-serif').configure_view(stroke=None)
              .configure_axis(labelColor=CH_AXIS, titleColor=CH_AXIS, gridColor=CH_GRID, domainColor=CH_GRID, tickColor=CH_GRID, labelFontSize=11,
                              titleFontSize=11, titleFontWeight=400, labelFont=MONO.split(',')[0].strip("'"))
              .configure_legend(disable=True).properties(usermeta={'embedOptions': {'renderer': 'svg', 'actions': False}}))
# ------------------------------------------------------------------ 3b-r11h 4: one time-axis rule for the console chart, its slider, the timeline window and the swimlane
TBINS = [(1, '1s'), (5, '5s'), (10, '10s'), (30, '30s'), (60, '1min'), (300, '5min'), (900, '15min'), (3600, '1h'), (21600, '6h'), (86400, '1D')]
def time_axis(ts, maxbins=40):
    """bin = the smallest of 1 s .. 1 day giving <= maxbins bins over the span; domain = [first floored to the bin, end of the last one's bin]
    (the last alert always falls inside the last bin); dict(sec, freq, lo, hi, n)"""
    ts = [pd.Timestamp(t) for t in ts]; a0, b0 = min(ts), max(ts)
    for sec, f in TBINS:
        lo = a0.floor(f); hi = b0.floor(f) + pd.Timedelta(seconds=sec); n = round((hi - lo).total_seconds() / sec)
        if n <= maxbins: break
    return dict(sec=sec, freq=f, lo=lo.to_pydatetime(), hi=hi.to_pydatetime(), n=n)
def time_fmt(lo, hi):
    """label format by span: < 1 h HH:MM:SS, < 1 day HH:MM, else DD Mon HH:MM -> (strftime, moment.js for the slider)"""
    sp = (hi - lo).total_seconds()
    return ('%H:%M:%S', 'HH:mm:ss') if sp < 3600 else (('%H:%M', 'HH:mm') if sp < 86400 else ('%d %b %H:%M', 'DD MMM HH:mm'))
TSTEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400, 172800, 604800]
def time_ticks(lo, hi, nmin=5, nmax=8):
    """5-8 tick values at round multiples inside [lo, hi]; the step never finer than the label format, so no two labels are identical"""
    sp = (hi - lo).total_seconds(); fmt = time_fmt(lo, hi)[0]; res = 1 if fmt.endswith('%S') else 60
    cand = []
    for st_ in TSTEPS:
        if st_ < res: continue
        t0 = pd.Timestamp(lo).ceil(f'{st_}s') if st_ < 86400 else pd.Timestamp(lo).ceil('1D')
        tk = []; t = t0
        while t <= pd.Timestamp(hi): tk.append(t.to_pydatetime()); t += pd.Timedelta(seconds=st_)
        cand.append(tk)
        if nmin <= len(tk) <= nmax: return tk
    ok = [c for c in cand if len(c) <= nmax and len(c) >= 2]
    return (max(ok, key=len) if ok else (cand[-1] if cand else [lo, hi]))
def time_xaxis(lo, hi, nmin=5, nmax=8, **kw):
    """an Altair x axis with those ticks and that format (labelOverlap off: the step guarantees room and distinct labels)"""
    vals = time_ticks(lo, hi, nmin, nmax); f = time_fmt(lo, hi)[0]
    return alt.Axis(values=[alt.DateTime(year=t.year, month=t.month, date=t.day, hours=t.hour, minutes=t.minute, seconds=t.second) for t in vals],
                    format=f, labelOverlap=False, labelFlush=True, grid=False, **kw), [t.strftime(f) for t in vals]
def prio_legend(prios=('P1', 'P2', 'P3', 'P4'), shapes=False):
    """HTML legend: symbol in the priority colour, the text "P1".."P4" never in the series colour"""
    sym = lambda p: (f'<span style="color:{PCOL[p]};font-size:13px;line-height:1">{PSYM[p]}</span>' if shapes else
                     f'<span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:{PCOL[p]}"></span>')
    return (f'<span class="ch-legend" style="display:inline-flex;gap:14px;align-items:center;font-family:{MONO};font-size:11px;color:#A9B8C6">'
            + ''.join(f'<span class="ch-leg-item" data-p="{p}" style="display:inline-flex;gap:5px;align-items:center">{sym(p)}{p}</span>' for p in prios) + '</span>')
def local_to_utc(date, time):
    """a local wall-clock date + time (the laptop's zone) -> timezone-aware UTC datetime"""
    return dt.datetime.combine(date, time).astimezone().astimezone(dt.timezone.utc)
# ------------------------------------------------------------------ analyst decisions (D2a.7: stored locally, never read by model code)
def dec_path(): return os.path.join(STATE, 'decisions.csv')
def read_decisions():
    """all stored decisions; rows written before the 'dataset' column existed count as REPLAY (3b-r1 3)"""
    p = dec_path()
    if not os.path.exists(p): return pd.DataFrame(columns=DEC_COLS)
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    if 'dataset' not in d: d.insert(2, 'dataset', 'REPLAY')
    d.loc[d.dataset == '', 'dataset'] = 'REPLAY'
    return d[DEC_COLS]
def add_decision(mode, dataset, host, sid, decision, note):
    os.makedirs(STATE, exist_ok=True); p = dec_path()
    if os.path.exists(p):                                                # an older file without the dataset column is rewritten once (old rows -> REPLAY)
        with open(p, newline='', encoding='utf-8') as f: hdr = next(csv.reader(f), [])
        if hdr != DEC_COLS: read_decisions().to_csv(p, index=False)
    new = not os.path.exists(p)
    with open(p, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if new: w.writerow(DEC_COLS)
        w.writerow([dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'), mode, dataset, host, str(sid), decision, note or ''])
def status_map(dataset):
    """latest analyst decision per (host, sid) for this dataset (REPLAY or one LIVE import); sessions without one are 'open'"""
    d = read_decisions(); d = d[d.dataset == dataset]
    return {(h, s): x for h, s, x in zip(d.host, d.sid, d.decision)}
# ------------------------------------------------------------------ LIVE store (server side, keyed by import id; survives a page reload)
_LIVE, _LIVE_LOCK = {}, threading.Lock()
LIVE_ID = re.compile(r'^LIVE-\d{8}_\d{6}$')
def live_dir(i): return os.path.join(CACHE, 'live', i.split('-', 1)[1])
def live_put(lv):
    """keep an import's result in server memory and on disk (gui/cache/live/<stamp>/live.pkl); never re-imported"""
    with _LIVE_LOCK:
        _LIVE[lv['id']] = lv
        try:
            p = os.path.join(live_dir(lv['id']), 'live.pkl'); os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p + '.tmp', 'wb') as f: pickle.dump(lv, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(p + '.tmp', p)
        except Exception: pass
def live_get(i):
    """the stored result of LIVE import i (memory, else its saved pickle); None if unknown - the caller never re-imports"""
    if not isinstance(i, str) or not LIVE_ID.match(i): return None
    with _LIVE_LOCK:
        if i in _LIVE: return _LIVE[i]
        p = os.path.join(live_dir(i), 'live.pkl')
        if os.path.exists(p):
            with open(p, 'rb') as f: _LIVE[i] = pickle.load(f)
            return _LIVE[i]
    return None
# ------------------------------------------------------------------ view state in the URL (row links reload the page)
URL_LISTS = {'host': 'f_host', 'prio': 'f_prio', 'tier': 'f_tier', 'tactic': 'f_tactic', 'status': 'f_status',
             'tfp': 'tl_f_prio', 'tft': 'tl_f_tier', 'tfa': 'tl_f_tactic', 'tfs': 'tl_f_status'}   # 3b-r11f 2: the timeline filters survive the card round trip
def _ai_default():
    """L3 3: llm_config.json ai_default true (L12: whether or not the provider can run - v4.3 shows fixed text when it cannot); any error -> False"""
    try:
        LSm = sys.modules.get('llm_summary'); cp = LSm.CONFIG_PATH if LSm else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'llm_config.json')
        if json.load(open(cp, encoding='utf-8')).get('ai_default') is not True: return False   # shipped (false): llm_summary is not even imported
        import llm_summary; return bool(llm_summary.ai_default_active())
    except Exception: return False
def url_restore(ss):
    """first run of a browser session: page / dataset / row / filters from the query string"""
    if ss.get('_url_done'): return
    q = st.query_params; ss['_url_done'] = True
    if q.get('page') in ('console', 'card', 'import', 'timeline', 'model'): ss['page'] = q['page']
    ds = q.get('ds', 'REPLAY'); ss['ds'] = ds if (ds == 'REPLAY' or LIVE_ID.match(ds)) else 'REPLAY'
    ss['mode'] = 'REPLAY' if ss['ds'] == 'REPLAY' else 'LIVE'
    if str(q.get('row', '')).isdigit(): ss['card_row'] = int(q['row'])
    for k, w in URL_LISTS.items():
        if q.get(k): ss[w] = [x for x in q[k].split('|') if x]
    if q.get('p4') == '1': ss['show_p4'] = True
    ad = _ai_default()                                                              # L3 3 / L12: True when ai_default is true (no key needed)
    if ad: ss['_ai_dflt'] = True
    if q.get('ai') == '1' or (ad and 'ai' not in q): ss['ai_summary'] = True        # L1: optional AI-assisted summary switch (Model Card); L3: default ON
    if q.get('tl'): ss['tl_host'] = ss['_tlh'] = q['tl']
    if q.get('tlv') == 'all': ss['tl_view'] = ss['_tlv'] = 'All sessions'          # D2d.1 session finder
    if q.get('tlq'): ss['fd_q'] = ss['_tlq'] = q['tlq']                            # D2e.4/5: the timeline view the card was opened from
    if q.get('tlwu') == '1': ss['fd_warm'] = ss['_tlwarm'] = True
    if q.get('tls') == 'oldest': ss['fd_sort'] = ss['_tls'] = 'oldest'              # D2f.7 finder order / tier filter / page
    if q.get('tlt') in ('alerts', 'none'): ss['fd_tier'] = ss['_tlt'] = {'alerts': 'alerts only', 'none': 'no alert'}[q['tlt']]
    if str(q.get('tlp', '')).isdigit(): ss['fd_page'] = int(q['tlp'])
    try:
        if q.get('tlw') and q.get('tl'):
            a, b = [dt.datetime.fromisoformat(x) for x in q['tlw'].split('|')]; ss['_tlwin'] = (q['tl'], a, b)
    except Exception: pass
    try:
        if q.get('qw'): a, b = [dt.datetime.fromisoformat(x) for x in q['qw'].split('|')]; ss['_qwin'] = (a, b)     # 3b-r11f 1: the console time window
    except Exception: pass
    ss['card_from'] = 'timeline' if q.get('from') == 'timeline' else 'console'      # D2e.4 back target
def url_state(ss, page=None, row=None, src=None):
    d = {'page': page or ss.get('page', 'console'), 'ds': ss.get('ds', 'REPLAY')}
    if d['page'] == 'card' and (row if row is not None else ss.get('card_row')) is not None: d['row'] = str(row if row is not None else ss.get('card_row'))
    for k, w in URL_LISTS.items():
        if ss.get(w): d[k] = '|'.join(map(str, ss[w]))
    if ss.get('show_p4'): d['p4'] = '1'
    if ss.get('ai_summary'): d['ai'] = '1'                                           # L1: absent when OFF, so every URL is unchanged
    elif ss.get('_ai_dflt'): d['ai'] = '0'                                           # L3 3: only with ai_default active - OFF must survive a reload
    h = ss.get('_tlh') or ss.get('tl_host')
    if h: d['tl'] = str(h)
    if ss.get('_tlv') == 'All sessions': d['tlv'] = 'all'
    if ss.get('_tlq'): d['tlq'] = str(ss['_tlq'])
    if ss.get('_tlwarm'): d['tlwu'] = '1'
    if ss.get('_tls') == 'oldest': d['tls'] = 'oldest'
    if ss.get('_tlt') in ('alerts only', 'no alert'): d['tlt'] = {'alerts only': 'alerts', 'no alert': 'none'}[ss['_tlt']]
    if ss.get('_tlv') == 'All sessions' and int(ss.get('fd_page', 0) or 0) > 0: d['tlp'] = str(int(ss['fd_page']))
    w = ss.get('_tlwin')
    if w and h and w[0] == h: d['tlw'] = f'{w[1].isoformat()}|{w[2].isoformat()}'
    qw = ss.get('_qwin')
    if qw: d['qw'] = f'{qw[0].isoformat()}|{qw[1].isoformat()}'
    f = src if src is not None else (ss.get('card_from') if page is None else None)
    if d['page'] == 'card' and f == 'timeline': d['from'] = 'timeline'
    return d
def url_sync(ss):
    d = url_state(ss)
    if dict(st.query_params) != d: st.query_params.from_dict(d)
def href(ss, page, row=None, src=None): return '?' + urllib.parse.urlencode(url_state(ss, page, row, src))
# ------------------------------------------------------------------ small display helpers (canvas look, D2c.1)
def esc(x): return _html.escape('' if x is None else str(x)).replace('$', '&#36;')
def num(v, nd=3):
    if v is None: return ''
    if isinstance(v, (str, bytes)): return str(v)
    try: f = float(v)
    except Exception: return str(v)
    if np.isnan(f): return 'n/a'
    return str(int(f)) if f.is_integer() and abs(f) < 1e9 else f'{f:.{nd}f}'
MONO = "'JetBrains Mono', ui-monospace, Consolas, monospace"; DISP = "'Space Grotesk', Inter, sans-serif"; BODY = "Inter, system-ui, 'Segoe UI', sans-serif"
def chip(text, fg, border=None, bg='transparent', dashed=False, size=12, weight=600, pad='3px 8px', minw=None):
    return (f'<span style="display:inline-block;{f"min-width:{minw}px;box-sizing:border-box;" if minw else ""}padding:{pad};border-radius:4px;border:1px {"dashed" if dashed else "solid"} {border or fg};background:{bg};'
            f'color:{fg};font-family:{MONO};font-size:{size}px;font-weight:{weight};white-space:nowrap;text-align:center;line-height:1.35">{esc(text)}</span>')
def tier_chip(t, label=None, size=11, pad='4px 9px', minw=None):
    lab = label or t or '-'
    if t == 'HIGH': return chip(lab, '#1A0905', '#FF6B4A', '#FF6B4A', size=size, pad=pad, minw=minw)
    if t == 'MEDIUM': return chip(lab, '#1A1203', '#F2B33D', '#F2B33D', size=size, pad=pad, minw=minw)
    if t == 'LOW': return chip(lab, '#C3CFDA', '#9AA8B5', dashed=True, size=size, pad=pad, minw=minw)
    return chip(lab, '#8FA3B5', '#23394A', size=size, pad=pad, minw=minw)
def prio_chip(p, size=12, minw=None): return chip(p, PCOL.get(p, '#A9B8C6'), dashed=(p == 'P4'), size=size, minw=minw)
def sev_chip(s, size=13): return chip(f'SEVERITY {str(s).upper()}', SEVCOL.get(s, '#C3CFDA'), size=size, pad='6px 12px')
def fired_chip(f, m=None):
    """FIRED in the model's own colour (D2e.1: B cyan, M6 orange); DID NOT FIRE grey"""
    if not f: return chip('DID NOT FIRE', '#A9B8C6', '#3A4A58', size=11, weight=500)
    return chip('FIRED', '#A5F3FC', '#12303A', '#12303A', size=11) if m == 'B' else (chip('FIRED', '#FFC58A', '#2A1E10', '#2A1E10', size=11) if m == 'M6'
           else chip('FIRED', '#1A0905', '#FF6B4A', '#FF6B4A', size=11))
# ------------------------------------------------------------------ D2e.1 one colour language
SCOL = {'B': '#A5F3FC', 'M6': '#FFC58A'}; GREY = '#8FA3B5'
def score(s, t, m, warm=False, thr=False, size=12):
    """a B / M6 score: the model's colour and bold when above its frozen threshold, grey when not; warm-up sessions always grey (D2e.6)"""
    above = (not warm) and float(s) > float(t)
    cls = f'sc sc-{m} ' + ('sc-warm' if warm else ('sc-above' if above else 'sc-below'))
    return (f'<span class="{cls}" style="font-family:{MONO};font-size:{size}px;font-weight:{700 if above else 400};color:{SCOL[m] if above else GREY}">{float(s):.3f}'
            + (f'<span style="color:#4B6272;font-weight:400"> / {float(t):.4f}</span>' if thr else '') + '</span>')
def noalert_chip(size=10, pad='2px 6px', label='no alert', minw=None): return chip(label, '#A9B8C6', '#3A4A58', size=size, weight=500, pad=pad, minw=minw)
def warm_chip(size=10, pad='2px 6px', label='warm-up', minw=None): return chip(label, '#A9B8C6', '#3A4A58', '#121B24', size=size, weight=500, pad=pad, minw=minw)
def tier_cell(t, warm=False, size=10, pad='2px 6px', minw=64):
    """table tier cell (D2f.1: equal-width chips, text centred); grey "warm-up" (LIVE warm-up, never alerts) or grey "no alert" otherwise"""
    if warm: return warm_chip(size, pad, minw=minw)
    return tier_chip(t, size=size, pad=pad, minw=minw) if t else noalert_chip(size, pad, minw=minw)
def h2(t, right=''):
    r = f'<span style="font-family:{MONO};font-size:11px;color:#8FA3B5">{right}</span>' if right else ''
    return (f'<div style="display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap">'
            f'<h2 style="margin:0;font-family:{DISP};font-size:18px;font-weight:600;color:#E6EDF3">{t}</h2>{r}</div>')
def panel(inner, style=''):
    return f'<div class="sv-panel" style="{style}">{inner}</div>'
def title(eyebrow, t, sub='', right=''):
    return (f'<div style="display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:12px;margin:6px 0 18px 0">'
            f'<div style="display:flex;flex-direction:column;gap:6px"><span style="font-family:{MONO};font-size:12px;color:#5EE6F5;letter-spacing:0.12em">{eyebrow}</span>'
            f'<h1 style="margin:0;padding:0;font-family:{DISP};font-size:34px;font-weight:600;color:#E6EDF3;line-height:1.2">{t}</h1>'
            + (f'<span style="font-size:14px;color:#A9B8C6">{sub}</span>' if sub else '') + '</div>'
            + (f'<span style="font-family:{MONO};font-size:12px;color:#8FA3B5">{right}</span>' if right else '') + '</div>')
def kpi(label, value, sub='', hot=False, vcol=None, lcol=None, vsize=34):
    bd, bg = ('#4A2018', '#160D0B') if hot else ('#1E2A35', '#0D141B')
    return (f'<div style="padding:20px;border:1px solid {bd};border-radius:10px;background:{bg};display:flex;flex-direction:column;gap:8px;min-width:0">'
            f'<span style="font-family:{MONO};font-size:11px;color:{lcol or ("#FF9A85" if hot else "#8FA3B5")};letter-spacing:0.1em">{label}</span>'
            f'<span style="font-family:{DISP};font-size:{vsize}px;font-weight:600;color:{vcol or "#E6EDF3"};line-height:1.15">{value}</span>'
            f'<span style="font-size:13px;color:{"#C9B3AD" if hot else "#A9B8C6"}">{sub}</span></div>')
def kpi_grid(items, minw=220): return f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax({minw}px,1fr));gap:16px;margin-bottom:22px">{"".join(items)}</div>'
def html(s): st.markdown(s, unsafe_allow_html=True)
def links(s): st.html(s)                                                 # blocks with links (st.markdown would force new tabs)
_LOGO_SVG = ('<svg width="36" height="36" viewBox="0 0 36 36" fill="none" aria-hidden="true"><path d="M18 3 31 8v9c0 8-5.6 13.6-13 16-7.4-2.4-13-8-13-16V8l13-5Z" '
        'stroke="#5EE6F5" stroke-width="1.6"/><circle cx="18" cy="17" r="6" stroke="#5EE6F5" stroke-width="1.4"/><path d="M18 17l5-4" stroke="#FF6B4A" '
        'stroke-width="1.6" stroke-linecap="round"/><circle cx="18" cy="17" r="1.6" fill="#5EE6F5"/></svg>')
def svg_img(svg, w, h):
    """an inline SVG as an <img> data URI: kept by both st.markdown and st.html sanitizers (Streamlit 1.67 drops raw <svg>)"""
    import base64; s = svg.replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    return f'<img alt="" width="{w}" height="{h}" style="display:block;flex:none" src="data:image/svg+xml;base64,{base64.b64encode(s.encode()).decode()}">'
LOGO = svg_img(_LOGO_SVG, 36, 36)
INFO_ICON = svg_img('<svg width="18" height="18" viewBox="0 0 20 20" fill="none"><circle cx="10" cy="10" r="8" stroke="#5EE6F5" stroke-width="1.5"/>'
                    '<path d="M10 9v5M10 6.2v.1" stroke="#5EE6F5" stroke-width="1.8" stroke-linecap="round"/></svg>', 18, 18)
_FONTS = [('Inter', 'inter'), ('Space Grotesk', 'space-grotesk'), ('JetBrains Mono', 'jetbrains-mono')]
_LATIN = 'U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD'
_LATINX = 'U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+0304,U+0308,U+0329,U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,U+2C60-2C7F,U+A720-A7FF'
FONT_CSS = ''.join(f"@font-face{{font-family:'{n}';font-style:normal;font-display:swap;font-weight:100 900;src:url('./app/static/fonts/{f}-{sub}-wght-normal.woff2') format('woff2');unicode-range:{r}}}"
                   for n, f in _FONTS for sub, r in (('latin-ext', _LATINX), ('latin', _LATIN)))
CSS = """<style>""" + FONT_CSS + """
:root{--bg:#070B10;--panel:#0D141B;--inner:#0A1118;--line:#1E2A35;--line2:#23394A;--text:#E6EDF3;--muted:#8FA3B5;--sub:#A9B8C6;--body:#C3CFDA;--accent:#5EE6F5}
html,body,.stApp,.stApp p,.stApp li,.stApp label,.stApp input,.stApp textarea,.stApp button,.stApp div{font-family:Inter,system-ui,'Segoe UI',sans-serif}
.stApp{background-color:#070B10;background-image:radial-gradient(rgba(94,230,245,0.07) 1px,transparent 1px);background-size:22px 22px;color:#E6EDF3}
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important}
.block-container,[data-testid="stMainBlockContainer"]{max-width:1440px;padding:0 32px 48px 32px!important}
.stApp a{color:#5EE6F5;text-decoration:none}.stApp a:hover{color:#A5F3FC}
.sv-panel{padding:22px;border:1px solid #1E2A35;border-radius:10px;background:#0D141B;display:flex;flex-direction:column;gap:14px;margin-bottom:22px;min-width:0}
.sv-mono,code{font-family:'JetBrains Mono',ui-monospace,Consolas,monospace!important}
.stMarkdown code,[data-testid="stMarkdownContainer"] code{background:transparent!important;padding:0!important;border:none!important;font-size:12px!important}
.row-link{color:#E6EDF3!important}.row-link:hover{background:#13202B}
/* header (D2f.6 / D2f.10): three zones on one line - logo left, navigation centred on the page width, badges right; all vertically
   centred; on narrow windows the badges wrap below and the navigation stays centred */
.st-key-sv_header{border-bottom:1px solid #1E2A35;margin:0 -32px 26px -32px!important;width:calc(100% + 64px)!important;max-width:none!important;box-sizing:border-box;padding:12px 32px!important;background:rgba(7,11,16,0.92);
  display:grid!important;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);grid-template-areas:"logo nav badges";align-items:center!important;column-gap:16px;row-gap:10px}
.st-key-sv_header > div{width:auto!important;min-width:0;margin:0!important}
.st-key-sv_header > div:has(.st-key-hz_logo){grid-area:logo;justify-self:start}
.st-key-sv_header > div:has(.st-key-hz_nav){grid-area:nav;justify-self:center}
.st-key-sv_header > div:has(.st-key-hz_badges){grid-area:badges;justify-self:stretch;width:100%!important}
.st-key-hz_badges{width:100%!important}
#badges{flex-wrap:wrap!important;row-gap:6px}
.st-key-hz_nav{gap:4px!important;align-items:center!important;flex-wrap:nowrap!important}
.st-key-hz_nav > div{width:auto!important;flex:none!important}
@media (max-width:1240px){.st-key-sv_header{grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);grid-template-areas:"logo nav ." "badges badges badges"}
}
@media (max-width:760px){.st-key-sv_header{grid-template-columns:minmax(0,1fr);grid-template-areas:"logo" "nav" "badges"}
  .st-key-sv_header > div:has(.st-key-hz_logo){justify-self:center}.st-key-hz_nav{flex-wrap:wrap!important;justify-content:center!important}}
div[class*="st-key-nav_"] button{background:transparent!important;border:1px solid transparent!important;color:#A9B8C6!important;min-height:40px!important;height:40px!important;padding:0 13px!important;border-radius:6px!important;display:flex!important;align-items:center!important;justify-content:center!important;margin:0!important}
div[class*="st-key-nav_"]{width:auto!important}div[class*="st-key-nav_"] button p{line-height:1!important;margin:0!important;padding:0!important}
/* 3b-r7d: the label text centred inside each navigation box (Streamlit's markdown wrapper adds a bottom offset) */
div[class*="st-key-nav_"] button > div,div[class*="st-key-nav_"] button [data-testid="stMarkdownContainer"]{display:flex!important;align-items:center!important;justify-content:center!important;height:100%!important;margin:0!important;padding:0!important}
div[class*="st-key-nav_"] button [data-testid="stMarkdownContainer"] p{margin-bottom:0!important}
div[class*="st-key-nav_"] button p{font-size:14px!important;font-weight:500!important;white-space:nowrap!important;overflow:visible!important}
div[class*="st-key-nav_"] button div{overflow:visible!important}
div[class*="st-key-nav_"] button:hover{border-color:#23394A!important;color:#E6EDF3!important}
/* widgets restyled to the canvas */
[data-testid="stWidgetLabel"] p,[data-testid="stWidgetLabel"] label{font-family:'JetBrains Mono',monospace!important;font-size:11px!important;color:#8FA3B5!important;letter-spacing:0.08em;text-transform:uppercase}
[data-baseweb="input"],[data-baseweb="select"]>div,[data-baseweb="textarea"]{background:#0A1118!important;border:1px solid #23394A!important;border-radius:6px!important}
[data-baseweb="base-input"]{background:#0A1118!important}
[data-baseweb="input"] input,[data-baseweb="select"] div,[data-baseweb="base-input"] input{color:#E6EDF3!important;font-family:'JetBrains Mono',monospace!important;font-size:13px!important}
[data-baseweb="tag"]{background:#12303A!important;border:1px solid #5EE6F5!important}[data-baseweb="tag"] span{color:#A5F3FC!important;font-family:'JetBrains Mono',monospace!important}
[data-baseweb="popover"] li{font-family:'JetBrains Mono',monospace!important;font-size:13px}
button[data-testid="stBaseButton-secondary"]{background:#0A1118!important;border:1px solid #23394A!important;color:#E6EDF3!important;min-height:44px;border-radius:6px!important}
button[data-testid="stBaseButton-secondary"]:hover{border-color:#5EE6F5!important;color:#A5F3FC!important}
button[data-testid="stBaseButton-primary"]{background:#5EE6F5!important;border:1px solid #5EE6F5!important;color:#04161A!important;min-height:44px;border-radius:6px!important}
button[data-testid="stBaseButton-primary"] p{font-weight:600!important;color:#04161A!important}
.st-key-dec_confirm button{background:#FF6B4A!important;border:none!important;color:#1A0905!important}.st-key-dec_confirm button p{color:#1A0905!important;font-weight:600!important}
.st-key-dec_esc button{border:1px solid #5EE6F5!important;color:#A5F3FC!important}.st-key-dec_esc button p{color:#A5F3FC!important}
.st-key-card_back button,.st-key-imp_replay button{min-height:34px!important}
[data-testid="stFileUploaderDropzone"]{border:2px dashed #2A4A5C!important;background:#0A1118!important;border-radius:12px!important;padding:30px 26px!important}
[data-testid="stFileUploaderDropzone"] button{border:1px solid #5EE6F5!important;color:#A5F3FC!important;background:transparent!important}
[data-testid="stFileUploaderDropzone"]{display:flex!important;flex-direction:column!important;align-items:center!important;justify-content:center!important;gap:12px!important;text-align:center!important}
[data-testid="stFileUploaderDropzone"]>div{display:flex!important;justify-content:center!important;width:100%!important}
[data-testid="stFileUploaderDropzoneInstructions"]{margin:0!important}
[data-testid="stFileChipDeleteBtn"] button{border:none!important;background:transparent!important;color:#F87171!important;padding:0!important;min-height:0!important}
[data-testid="stFileChipDeleteBtn"] button:hover{color:#FCA5A5!important}
[data-testid="stFileChipDeleteBtn"] svg{width:24px!important;height:24px!important}
[data-testid="stFileChip"]{background:#111C27!important;border:1px solid #2A4A5C!important;border-radius:10px!important;padding:6px 10px 6px 6px!important;gap:10px!important}
[data-testid="stFileChips"]{gap:10px!important;align-items:center!important}
[data-testid="stFileUploaderDropzone"] button[aria-label="Add files"]{border:1px solid #5EE6F5!important;border-radius:10px!important;background:rgba(94,230,245,.08)!important;color:#A5F3FC!important;height:46px!important;min-height:46px!important;padding:0 14px!important;margin-left:10px!important;width:auto!important;white-space:nowrap!important;display:flex!important;align-items:center!important}
[data-testid="stFileUploaderDropzone"] button[aria-label="Add files"]::after{content:"Add files";font-size:14px;margin-left:6px;white-space:nowrap}
[data-testid="stFileUploaderDropzone"] button[aria-label="Add files"]:hover{background:rgba(94,230,245,.18)!important}
[data-testid="stRadio"] label p{font-family:'JetBrains Mono',monospace!important;font-size:12px!important;color:#C3CFDA}
/* D2e.5 host timeline view switch drawn as tabs under the page title */
.st-key-tl_view{width:100%!important;margin-top:10px}
.st-key-tl_view [role="radiogroup"]{gap:0!important;border-bottom:1px solid #1E2A35;width:100%}
.st-key-tl_view label[data-testid="stRadioOption"]{padding:10px 20px 12px 20px!important;margin:0 0 -1px 0!important;border-bottom:2px solid transparent;cursor:pointer}
.st-key-tl_view label[data-testid="stRadioOption"] > div > div:first-child{display:none!important}
.st-key-tl_view label[data-testid="stRadioOption"] p{font-family:Inter,sans-serif!important;font-size:15px!important;color:#8FA3B5!important}
.st-key-tl_view label[data-testid="stRadioOption"][data-selected="true"]{border-bottom-color:#5EE6F5}
.st-key-tl_view label[data-testid="stRadioOption"][data-selected="true"] p{color:#E6EDF3!important;font-weight:600!important}
.st-key-tl_view label[data-baseweb="radio"]{padding:10px 20px 12px 20px!important;margin:0!important;border-bottom:2px solid transparent;cursor:pointer}
.st-key-tl_view label[data-baseweb="radio"] > div:first-child{display:none!important}
.st-key-tl_view label[data-baseweb="radio"] p{font-family:Inter,sans-serif!important;font-size:15px!important;color:#8FA3B5!important}
.st-key-tl_view label[data-baseweb="radio"]:has(input:checked){border-bottom-color:#5EE6F5}
.st-key-tl_view label[data-baseweb="radio"]:has(input:checked) p{color:#E6EDF3!important;font-weight:600!important}
[data-testid="stCheckbox"] label p,[data-testid="stToggle"] label p{font-family:'JetBrains Mono',monospace!important;font-size:12px!important;color:#C3CFDA!important;text-transform:none}
/* queue filter bar sits between the queue header and the table */
.st-key-qfilters{background:#0D141B;border-left:1px solid #1E2A35;border-right:1px solid #1E2A35;padding:6px 22px 4px 22px;margin:-22px 0 -16px 0}
.st-key-decide{background:#0D141B;border:1px solid #1E2A35;border-radius:10px;padding:18px 22px;margin-bottom:22px}
/* 3b-r11i 4: no min / max range labels under the time-window sliders (the thumb labels show the values) */
.st-key-q_win_box [data-testid="stSliderTickBar"],.st-key-tl_panel [data-testid="stSliderTickBar"],[class*="st-key-tl_swin_"] [data-testid="stSliderTickBar"]{display:none!important}
/* 3b-r11h 4: the console slider inset by the chart's y-axis label column, so slider and chart share the x-range */
.st-key-q_win_box{padding-left:34px}
/* 3b-r11h 2: "+N more" toggle; opened label "hide" */
.prev-more .lab-hide{display:none}.prev-more[open] .lab-more{display:none}.prev-more[open] .lab-hide{display:inline}
.prev-more summary::marker{color:#5EE6F5}
/* 3b-r11g: chart panels (swimlane + table, telemetry data-health view) */
.st-key-tl_panel,.st-key-tel_health{background:#0D141B;border:1px solid #1E2A35;border-radius:10px;padding:22px;margin-bottom:22px;gap:12px!important}
.st-key-tel_health [data-testid="stExpander"] details{background:#0A1118;border:1px solid #1E2A35!important;border-radius:8px}
[class*="st-key-tl_swim"],.st-key-q_chart,.st-key-tel_chart{background:transparent}
.st-key-dec_note [data-baseweb="input"]{background:#070B10!important;border:1px solid #4B6272!important}.st-key-dec_note input{background:#070B10!important;color:#E6EDF3!important}
.st-key-dec_note [data-baseweb="input"]:focus-within{border-color:#5EE6F5!important}
[data-testid="stTextInputRootElement"]{background:#0A1118!important;border:1px solid #23394A!important;border-radius:6px!important}
[data-testid="stTextInputRootElement"] input{color:#E6EDF3!important;font-family:'JetBrains Mono',monospace!important;font-size:13px!important}
.st-key-dec_note [data-testid="stTextInputRootElement"]{background:#070B10!important;border:1px solid #4B6272!important}
.st-key-dec_note [data-testid="stTextInputRootElement"]:focus-within{border-color:#5EE6F5!important}
.st-key-svmetaB,.st-key-svmetaM{margin-top:-22px}
/* D2f.3 / 3b-r7c SHAP panels: both columns stretch, so the panels have equal height; rows stay top-aligned, spare height at the bottom */
.st-key-shapgrid{gap:0!important;margin-bottom:22px}
.st-key-shapgrid [data-testid="stHorizontalBlock"]{align-items:stretch!important}
.st-key-shapgrid [data-testid="stColumn"]{display:flex!important;flex-direction:column!important}
.st-key-shapgrid [data-testid="stColumn"] > div{flex:1 1 auto!important;display:flex!important;flex-direction:column!important}
.st-key-shapgrid [data-testid="stColumn"] > div > div{flex:1 1 auto!important}
div[class*="st-key-shapA_"]{background:#0D141B;border:1px solid #1E2A35;height:100%;min-width:0;justify-content:flex-start!important}
div[class*="st-key-shapA_"]{border-radius:10px;padding:22px;gap:14px!important}
div[class*="st-key-shaphd_"]{align-items:flex-start!important}
div[class*="st-key-view_"]{display:flex;justify-content:flex-end}
div[class*="st-key-view_"] [role="radiogroup"]{justify-content:flex-end;flex-wrap:nowrap;gap:2px 10px}
/* D2f.4 import: the Run detection button sits at least 20 px below the pipeline panel */
.st-key-imp_run{margin-top:24px!important}
[data-testid="stStatusWidget"]{visibility:hidden}
/* panel / table classes shared by the model card (canvas look) */
.panel{padding:22px;border:1px solid #1E2A35;border-radius:10px;background:#0D141B;display:flex;flex-direction:column;gap:12px;margin-bottom:22px;color:#E6EDF3}
.panel h3{margin:0;font-family:'Space Grotesk',Inter,sans-serif;font-size:18px;font-weight:600;color:#E6EDF3}
.ptab{width:100%;border-collapse:collapse;font-size:14px;line-height:1.5;border:none!important}.ptab tr,.ptab th,.ptab td{border-left:none!important;border-right:none!important;border-top:none!important;background:transparent!important}
.ptab th{text-align:left;font-family:'JetBrains Mono',monospace;font-size:10px;color:#8FA3B5;letter-spacing:0.06em;font-weight:500;border-bottom:1px solid #1E2A35;padding:8px 8px 8px 0}
.ptab td{border-bottom:1px solid #16212B;padding:9px 10px 9px 0;vertical-align:top;color:#E6EDF3}
.ptab td.mono,.mono{font-family:'JetBrains Mono',monospace;font-size:13px}.muted{color:#8FA3B5!important}.small{font-size:12px}
.ptab td.muted{width:130px;font-size:14px}
</style>"""
def inject_css(active=None):
    html(CSS + (f'<style>div.st-key-nav_{active} button{{background:#12202B!important;border:1px solid #23394A!important;color:#E6EDF3!important}}'
                f'div.st-key-nav_{active} button p{{font-weight:600!important}}</style>' if active else ''))
