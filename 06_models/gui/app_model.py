"""P3 Stage 3b - screen 5: model card (static, D2a.1; canvas Model, D2c.1). Every number is READ from hashed files (named on the screen with their
SHA-256 and whether it matches P3_SHA256.txt): review/t1/t1_metrics_W080.csv, t1_bootstrap_ci.csv, t1_worst_fold.csv,
t1_B_stress_M1b_M2.csv, review/r26/r26_global_families.csv and the frozen bundle. The severity
table and priority matrix are read from the frozen explain.py (SEVERITY, PRIORITY). Nothing is typed by hand.
3b-r12: tactic names and IDs in MITRE ATT&CK Enterprise v20.1 from gui/indicator_ref.json (tactic_ids, display_severity) through
gui/attack_map.py: explain's pre-v19 label Defense Evasion is shown as its two successors Stealth and Defense Impairment (both High).
L12b: heading "AI Features" (was "Optional Features"); Explanations row "the AI-assisted summary below".
L14: the Known Limitations panel is removed (the limitations are reported in the FYP report, Chapter 6.2); the AI Features panel keeps
the switch and one short description line; title line without "where it is weak"."""
import os, json, pandas as pd, streamlit as st
import app_lib as L
xp = L.xp
FILES = {'t1': 'review/t1/t1_metrics_W080.csv', 'ci': 'review/t1/t1_bootstrap_ci.csv', 'worst': 'review/t1/t1_worst_fold.csv', 'stress': 'review/t1/t1_B_stress_M1b_M2.csv',
         'fam': 'review/r26/r26_global_families.csv', 'bundle': 'gui/bundle/demo_bundle_D.joblib'}
ROWS = [('AND-M6', 'AND-M6 (final system)'), ('B', 'B (pre-registered primary)'), ('M6-RF-default MAX', 'M6 alone'),
        ('RAW view A', 'RAW view A — per-event baseline (comparison; not deployed)')]           # D2d.4: AND-RAW row removed (stays in the report only)
# L14: the AI evaluation sentences (eval_sentence, eval_sentence_v43) and their file readers are removed; the Model Card no longer shows them
@st.cache_data(show_spinner=False)
def _load():
    p = {k: os.path.join(L.M6D, v) for k, v in FILES.items()}
    sh = {k: (L.sha256(p[k]), L.registered(FILES[k])) for k in FILES}
    return dict(t1=pd.read_csv(p['t1']), ci=pd.read_csv(p['ci']), worst=pd.read_csv(p['worst']), stress=pd.read_csv(p['stress']), fam=pd.read_csv(p['fam']), sha=sh)
def _src(keys, F):
    return '<div class="mono small muted" style="margin-top:8px">source: ' + ' · '.join(
        f'{FILES[k]} <span title="{F["sha"][k][0]}">{F["sha"][k][0][:12]}…</span> ' + ('✓ P3_SHA256' if F['sha'][k][0] == F['sha'][k][1] else '✗ NOT MATCHING P3_SHA256')
        for k in keys) + '</div>'
def _on43():
    """L12b: prompt v4.3 with ai_default true (the AI summary is ON by default); any config error -> False"""
    try:
        import llm_summary as LS; c = LS.config(); return c['prompt'] == 'v4.3' and c['ai_default'] is True
    except Exception: return False
def render():
    F = _load(); b = L.bundle(); T = F['t1']; ci = F['ci']; pooled = T[T.scope == 'pooled'].set_index('model'); W = F['worst'].set_index('model')
    L.html(L.title('// ABOUT THE DETECTOR', 'Model Card', 'What the system is and how it was evaluated. Static: it does not change with the loaded logs.'))
    a, c = st.columns(2, gap='medium')
    with a:
        nb = b['novelty_base']
        L.html('<div class="panel"><h3>System</h3><table class="ptab">'
               f'<tr><td class="muted">Detector</td><td><b>AND-M6</b>: an alert is HIGH confidence when B and M6 both fire, each at its own frozen rule-W threshold '
               f'(W080); MEDIUM = B only, LOW = M6 only (display tiers, D2a.3).</td></tr>'
               f'<tr><td class="muted">B</td><td>a supervised random forest trained on labelled malicious and benign sessions, three of whose features measure novelty '
               f'against normal activity ({len(b["B"]["columns"])} session-level features; setting {L.esc(json.dumps(b["B"]["setting"]))}).</td></tr>'
               f'<tr><td class="muted">M6</td><td>random forest with library-default settings on {len(b["M6"]["columns"])} per-process features; session score = '
               f'{L.esc(b["M6"]["session_score"])}.</td></tr>'
               f'<tr id="normal-activity"><td class="muted">Normal activity</td><td>{L.esc(__import__("app_card").history_def())} The training sessions come from fit groups {L.esc(", ".join(b["fit_groups"]))} '
               f'({len(nb["token_counts"]["TOK_images"]):,} program tokens, {len(nb["token_counts"]["TOK_templates"]):,} command-line templates).</td></tr>'
               f'<tr><td class="muted">Explanations</td><td>TreeSHAP (tree_path_dependent) per model on its positive-class probability; B on the session, M6 on the '
               f'session\'s highest-scoring process. In Plain Words sentences come from fixed templates (no language model); the {"" if _on43() else "optional "}AI-assisted summary below is separate and never replaces them.</td></tr>'   # L12b
               f'<tr><td class="muted">Calibration</td><td>B\'s probability from a frozen {L.esc(b["B"]["calibrator"]["kind"])} calibrator, calibrated on AInception; used only to order alerts '
               f'within a priority.</td></tr></table></div>')
        fam = F['fam'][F['fam'].scope == 'pooled']
        bar = lambda m, s: (f'<span class="fam-track" style="display:inline-block;position:relative;width:90px;height:6px;border-radius:3px;background:#1A2733;vertical-align:middle;margin-right:10px">'
                            f'<span class="fam-bar" data-share="{s:.6f}" style="position:absolute;left:0;top:0;bottom:0;width:{100 * s:.3f}%;border-radius:3px;'
                            f'background:{"rgba(94,230,245,0.55)" if m == "B" else "rgba(255,138,61,0.6)"}"></span></span>')   # 3b-r11g 4: data bar, width = share
        fr = ''.join(f'<tr><td>{m}</td><td>{L.esc(f)}</td><td class="mono">{bar(m, s)}{s:.1%}</td><td class="mono">{v:.4f}</td></tr>' for m, f, s, v in zip(fam.model, fam.family, fam.share, fam.mean_abs_shap))
        L.html(f'<div class="panel"><h3>SHAP Family Shares (r26, Pooled over the Outer Folds)</h3><table class="ptab"><tr><th>MODEL</th><th>FAMILY</th><th>SHARE OF MEAN |SHAP|</th><th>MEAN |SHAP|</th></tr>{fr}</table>'
               + _src(['fam'], F) + '</div>')
    with c:
        n_att = int(pooled.loc['B', 'TP'] + pooled.loc['B', 'FN'])
        def cell(m, met):
            r = ci[(ci.model == m) & (ci.metric == met)]
            return f'{pooled.loc[m, met]:.3f}' + (f' <span class="muted small">[{r.ci_low.iloc[0]:.3f}, {r.ci_high.iloc[0]:.3f}]</span>' if len(r) else '')
        tr = ''.join(f'<tr><td>{L.esc(lab)}</td><td class="mono">{cell(m, "precision")}</td><td class="mono">{cell(m, "precision_BL_as_FP")}</td><td class="mono">{pooled.loc[m, "recall"]:.3f}</td>'
                     f'<td class="mono">{pooled.loc[m, "F1"]:.3f}</td><td class="mono">{int(pooled.loc[m, "benign_FP"])}</td><td class="mono">{int(pooled.loc[m, "BL_FP"])}</td>'
                     f'<td class="mono">{W.loc[m, "worst_fold_precision"]:.3f}</td></tr>' for m, lab in ROWS)
        g = T[(T.model.isin(['AND-M6', 'B'])) & (T.scope != 'pooled')]
        gr = ''.join(f'<tr><td>{L.esc(m)}</td>' + ''.join(f'<td class="mono">{g[(g.model == m) & (g.scope == s)].precision.iloc[0]:.3f}</td>' for s in ('outer A', 'outer B', 'outer C', 'outer D')) + '</tr>'
                     for m in ('AND-M6', 'B'))
        L.html('<div class="panel"><h3>Outer-Fold Evaluation (T1)</h3><div class="small" style="color:#E8C873">May be optimistic: design choices were refined on validation data from the same dataset.</div>'
               f'<div class="small muted">Rule W thresholds, pooled over the {T[T.scope != "pooled"].scope.nunique()} held-out user groups; {n_att} held-out attack sessions; bootstrap confidence intervals in brackets. '
               'AND-M6 was selected using the outer-fold results, so its reported performance may be optimistic. The VM demo is a demonstration, not an evaluation.</div>'
               '<table class="ptab" style="margin-top:8px"><tr><th>MODEL</th><th>PRECISION</th><th>WITH BL</th><th>RECALL</th><th>F1</th><th>BENIGN FP</th><th>BL FP</th><th>WORST GROUP</th></tr>'
               f'{tr}</table><div class="small muted" style="margin-top:6px">BL = benign-looking activity on attack days, counted as false alarms in "with BL". Worst group = lowest '
               'per-group precision.</div><table class="ptab" style="margin-top:10px"><tr><th>PRECISION PER HELD-OUT GROUP</th><th>A</th><th>B</th><th>C</th><th>D</th></tr>'
               f'{gr}</table>' + _src(['t1', 'ci', 'worst'], F) + '</div>')
        gate = b['gate']
        L.html('<div class="panel"><h3>Bundle</h3><table class="ptab">'
               f'<tr><td class="muted">Fold</td><td>outer fold {L.esc(b["fold"])}: fit groups {L.esc(", ".join(b["fit_groups"]))}, held-out group {L.esc(b["held_out_group"])} (the REPLAY data)</td></tr>'
               f'<tr><td class="muted">SHA-256</td><td class="mono small" style="word-break:break-all">{F["sha"]["bundle"][0]} '
               + ('✓ P3_SHA256' if F['sha']['bundle'][0] == F['sha']['bundle'][1] else '✗ NOT MATCHING') + '</td></tr>'
               f'<tr><td class="muted">Thresholds (W080)</td><td class="mono">B {b["B"]["W080"]:.6f} · M6 {b["M6"]["W080"]:.6f}</td></tr>'
               f'<tr><td class="muted">Build gate</td><td class="mono small">B max |diff| {gate["B"]["max_abs_diff"]:.1e} · M6 {gate["M6"]["max_abs_diff"]:.1e} · {gate["held_out_sessions"]:,} held-out sessions</td></tr>'
               f'<tr><td class="muted">Built</td><td class="mono small">{L.esc(b["built"])} · Python {L.esc(b["versions"]["python"])} · scikit-learn {L.esc(b["versions"]["sklearn"])} · shap {L.esc(b["versions"]["shap"])}</td></tr></table></div>')
    # ---- severity, priority
    a, c = st.columns(2, gap='medium')
    with a:
        lv = ['Critical', 'High', 'Medium', 'Low']
        tid = L.TACTIC_ID                                                              # 3b-r12: all 15 v20.1 tactics (indicator_ref tactic_ids)
        AM = L.attack_map; im = AM.ref()['indicator_map']
        # explain.SEVERITY with each internal label listed in indicator_map (the pre-v19 Defense Evasion: an explain label, never displayed)
        # replaced by its v20.1 successors at their display severity (Stealth High, Defense Impairment High)
        sv = [(u, AM.display_severity(u)) for t, v in xp.SEVERITY.items() for u in ([x for x in AM.matrix_order() if x in set(im[t].values())] if isinstance(im.get(t), dict) else [t])]
        succ = {u: t for t in xp.SEVERITY if isinstance(im.get(t), dict) for u in im[t].values() if u in tid}
        note = lambda s: ''.join(f'<div class="sev-note small muted" style="margin-top:2px">{L.esc(" and ".join(us))}: both successors of {L.esc(t)} (ATT&amp;CK v19)</div>'
                                 for t in dict.fromkeys(succ.values()) for us in [[u for u, v in sv if succ.get(u) == t and v == s]] if us)
        sr = ''.join(f'<tr><td style="color:{L.SEVCOL[s]}"><b>{s}</b></td><td>{L.esc(", ".join(f"{t} ({tid[t]})" if t in tid else t for t, v in sv if v == s))}{note(s)}</td></tr>' for s in lv)
        sr += '<tr><td style="color:#7D8590"><b>Unclassified</b></td><td>no indicator matched (a separate class, never ranked as Low)</td></tr>'
        L.html(f'<div class="panel"><h3>Severity (D2.10, Expert-Defined)</h3><table class="ptab"><tr><th>SEVERITY</th><th>TACTICS</th></tr>{sr}</table>'
               '<div class="small muted" style="margin-top:6px">Session severity = the highest of its matched tactics; all matched tactics are shown. Severity and priority only '
               'ORDER alerts; they never change detection. Source: gui/explain.py (SEVERITY); tactic names and IDs: gui/indicator_ref.json (MITRE ATT&amp;CK Enterprise v20.1).</div></div>')
    with c:
        cols = ['Critical', 'High', 'Medium', 'Low', 'Unclassified']
        pr = ''.join(f'<tr><td>{L.tier_chip(t)}</td>' + ''.join(f'<td class="mono" style="color:{L.PCOL[xp.PRIORITY[(t, s)]]}"><b>{xp.PRIORITY[(t, s)]}</b></td>' for s in cols) + '</tr>'
                     for t in ('HIGH', 'MEDIUM', 'LOW'))
        L.html('<div class="panel"><h3>Priority Matrix (D2a.3)</h3><table class="ptab"><tr><th>TIER \\ SEVERITY</th>' + ''.join(f'<th>{s.upper()}</th>' for s in cols) + f'</tr>{pr}</table>'
               '<div class="small muted" style="margin-top:6px">Within a priority: severity, then B\'s calibrated probability, then start time. P4 = watchlist. '
               'Source: gui/explain.py (PRIORITY).</div></div>')
    # ---- L14: the Known Limitations panel is removed (reported in the FYP report, Chapter 6.2)
    # ---- L1: optional features. The switch lives here (not on the evidence card, which stays byte-identical while it is OFF); carried in the URL as ai=1
    import llm_summary as LS
    ss = st.session_state; ss['ai_toggle'] = bool(ss.get('ai_summary', False))
    def _ai(): ss['ai_summary'] = bool(ss.get('ai_toggle'))
    try: cfg = LS.config(); ph = LS.prompt_hash(cfg['prompt'])
    except Exception as e: cfg, ph = dict(provider='?', model='?', prompt='?'), f'unavailable ({e})'
    gem = cfg['provider'] == 'gemini'                                          # L3 3: cloud or local wording by provider
    L.html('<style>.st-key-opt_features{padding:22px;border:1px solid #1E2A35;border-radius:10px;background:#0D141B;gap:10px;margin-bottom:22px}</style>')
    with st.container(key='opt_features'):
        L.html('<h3 style="margin:0;font-family:\'Space Grotesk\',Inter,sans-serif;font-size:18px;font-weight:600;color:#E6EDF3">' + ('AI Features' if _on43() else 'Optional Features') + '</h3>')   # L12b
        st.toggle('AI-assisted summary', key='ai_toggle', on_change=_ai)   # L14: short label (details in the line below)
        via = 'via the Google Gemini API' if gem else ('via the local Ollama server (127.0.0.1)' if cfg['provider'] == 'ollama' else f'via {cfg["provider"]}')
        on43 = cfg.get('prompt') == 'v4.3' and cfg.get('ai_default') is True     # L12 item 4: ON by default (v4.3 shows fixed text when the AI service is not available)
        L.html(f'<div id="ai-line" class="small muted" style="line-height:1.55">'   # L14: one short line
               + ('On by default and can be switched off here. ' if on43 else 'Off by default. ')
               + f'{L.esc(cfg["model"])} {via} receives only placeholder facts (no host, account, process or command text), its output is checked against the alert evidence, '
               + 'and it is never used for detection. When the AI service is not available, the evidence card shows a fixed text summary instead.</div>')
