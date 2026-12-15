"""P3 Stage 3b - screen 2: evidence card (D2.5-D2.8, D2a.4; canvas Alert, D2c). Everything shown comes from explain.evidence /
Explainer.view / explain.plain_words; the screen only lays it out. AND-M6 is a decision strip (no score, no SHAP of its own); both
SHAP panels are always shown, each marked FIRED / DID NOT FIRE, drawn as the canvas's HTML bars (B cyan, M6 orange, negatives grey).
Headline (D2c.2) and "What to check" (D2c.3) use fixed templates over values already on the card; the SHAP caption (D2c.4) is
display arithmetic on the explainer's own values (Explainer.view(..., k=None)).
D2d: the same card opens for a session WITHOUT an alert (from the host timeline's "All sessions" finder): "NO ALERT", both decision
strips, both SHAP panels ("why it did not alert"), plain words, tree, What to check, matched indicators shown as "indicators matched
(no alert)"; no priority and no decision buttons. Tree nodes show each process's own Sysmon activity counts (explain.session_procs,
E_act_* columns, non-zero only; D2d.2). "Download alert (JSON)" exports the card's own content (D2d.3); nothing is written to disk.
D2e: B cyan / M6 orange only (bold above threshold); red / orange tree highlights, "EXPLAINED BY M6" and "TIED AT THE TOP" only when M6
fired, otherwise "M6's highest-scoring process" and one neutral line "N processes share the highest M6 score"; the B-calibrated note
only when B fired below 0.5; Back returns to where the card was opened; LIVE warm-up sessions show "WARM-UP" (never alert, novelty base).
D2f: the view selector sits in each SHAP panel's header; the B and M6 panels have equal height (3b-r7c: rows top-aligned with normal
spacing - header, caption, M6 process box, tie note, features, other features (net), sum line, In Plain Words - and the spare height of
the shorter panel below its last element); the tree connector runs only in the
indentation gutter, from a parent's dot down to its last shown child's dot; Title Case panel titles.
3b-r9: "In Plain Words" and the JSON export show plain_display (wording only over explain.plain_words: count-1 singulars, B's three
novelty sentences distinct and naming the rarest program / command); a rarest command with <n> carries a "digits shown as <n>" note.
3b-r10: "the benign history" wording; F_n_novel_templates names the rarest command once per panel (PG.6); a one-line summary under the
headline of alert cards (PG.7); B "Pulling the score down" line (PG.8); "From the model's starting value" (PG.9). Display only.
3b-r11 (SOC-ready card): one header panel (priority, severity, tier with meaning, tactics; headline; summary; meta + other alerts on this
host; ONE detection row; "Technical details" expander with the calibrated line, threshold captions and AND-M6 note); left: "Why This
Alert Was Raised" (matched activities from the display-only activity matcher, prevalence in the benign history, what the models weighed)
+ process tree with tactic / first-seen badges; right: "About This Detection" (gui/indicator_ref.json, hash-checked) + analyst
decision; bottom: "Model Explanation (SHAP)". The What to Check panel is removed (its content moved, nothing lost).
3b-r11b: Prevalence header says what the benign history holds (bundle training sessions + this import's warm-up sessions); rarest items
named as in the plain words; rarity values in the SHAP tables shown as counts; no dataset name in the card body outside Technical details.
3b-r11c: tree fills its 12 slots explained -> tied -> rule-matched (highest severity first) -> others; >= 3 processes with one branch set
grouped; one rarest command line per line; no summary line, no header tactic chips, "CONFIDENCE ..." tier chip, scores once, labels-only
"What the models weighed", no tie line above the tree, collapsed tie names, "Status:" only, no "rule:" caption, breadcrumb after Back.
3b-r11e: the collapsed tree also shows every in-session ancestor of the selected processes (connectors find their parents).
3b-r11f: "Why" panel in three sections (What happened / How rare it is / Why the models flagged it), one line per matched branch with
its tactic chip(s); ~10 px between the headline and the meta row.
3b-r12: every DISPLAYED tactic (headline, chips, "What happened", tree badges, About panel, JSON) is in MITRE ATT&CK Enterprise v20.1 via
gui/attack_map.py (the pre-v19 label Defense Evasion -> Stealth or Defense Impairment by rule branch); the matcher keeps explain's labels.
L3 (display wording, explain.py frozen): "normal activity" replaces "the benign history" in every displayed string (same POOLED meaning:
the bundle's benign training sessions + a LIVE import's warm-up sessions; the definition is the "How rare it is" header tooltip and a Model
Card row); rarity tails "- first seen: never seen in normal activity before" / "- seen N times in normal activity". B's In Plain Words:
the never-seen command-lines bullet lists up to 3 command lines as logged (importer.template maps each never-seen template to the first
process of the session with that template), the rest behind "+N more"; no "(see Prevalence ...)" / "<n>" note in that box. "What
happened" process column and the M6 tie note: one count per program name ("cmd.exe (3) · reg.exe (3)"), first 4 names + "+N more".
B's SHAP panel explains a starting value at or above B's threshold. facts() keeps its own frozen labels (llm_summary._facts_label)."""
import os, re, json, urllib.parse, datetime as dt, numpy as np, pandas as pd, streamlit as st
import app_lib as L
import attack_map as AM                                                  # 3b-r12: ATT&CK v20.1 display mapping
xp, imp = L.xp, L.imp
VIEWS = {'top 5': 5, 'top 10': 10, 'all': None}
COL = {'B': ('#5EE6F5', '#A5F3FC'), 'M6': ('#FF8A3D', '#FFC58A')}; NEG = ('#6B8296', '#A9B8C6')
def get_card(data, row):
    """explain + evidence for one alert, once per dataset and row (kept in the browser session)"""
    c = st.session_state.setdefault('cards', {}); key = (data['id'], int(row))
    if key not in c:
        X = L.explainer(); ex = X.explain(data['res'], [int(row)]); c[key] = (ex, xp.evidence(data['res'], L.bundle(), X, ex, 0, k=5))
    return c[key]
def get_procs(data, row):
    """explain.session_procs for this session (per-process E_act_* activity counts), once per dataset and row"""
    c = st.session_state.setdefault('cards_sp', {}); key = (data['id'], int(row))
    if key not in c: c[key] = xp.session_procs(data['res'], int(row))
    return c[key]
# ------------------------------------------------------------------ D2d.2 per-process activity (label -> exact session_procs column)
ACTIVITY = [('net', 'E_act_net', [('ext', 'E_act_net_ext'), ('ports', 'E_act_dport')]), ('DNS', 'E_act_dns', [('', 'E_act_dns_distinct')]),
            ('files', 'E_act_file', [('exe', 'E_act_file_exe'), ('temp', 'E_act_file_temp')]), ('registry', 'E_act_reg', [('persistence', 'E_act_reg_persist')]),
            ('LSASS access', 'E_act_access_lsass', []), ('remote threads', 'E_act_remthread', []), ('pipes', 'E_act_pipe', [])]
def _cnt(r, c):
    v = r.get(c, 0); return 0 if (v is None or pd.isna(v)) else int(round(float(v)))
def activity_counts(r):
    """non-zero E_act_* counts of one session_procs row, keyed by column"""
    return {c: _cnt(r, c) for _, m, subs in ACTIVITY for c in [m] + [s for _, s in subs] if _cnt(r, c)}
def activity_label(r):
    """e.g. 'net 2 (ext 1, ports 1) · DNS 5 (3) · files 46 (exe 46)': non-zero counts only"""
    out = []
    for lab, m, subs in ACTIVITY:
        n = _cnt(r, m); sb = [(s, _cnt(r, c)) for s, c in subs if _cnt(r, c)]
        if n or sb: out.append(f'{lab} {n}' + (f' ({", ".join((f"{s} {v}" if s else f"{v}") for s, v in sb)})' if sb else ''))
    return ' · '.join(out)
# ------------------------------------------------------------------ D2c.2 headline, D2c.3 what to check, D2c.4 caption
def headline(card, warm=False, mt=None):
    """mt: the card's mapped tactics (card_attack); without it the labels are mapped with no branch information"""
    name = card['M6_explained']['name']; t = [x['tactic'] for x in (mt if mt is not None else card_attack(card, []))]
    if warm: return f'{name} - warm-up (never alerts)'                                      # D2e.6
    if not card['tier']: return f'{name} - no alert'                                       # D2d.1: a session without an alert
    if t: return f'{name} - {" + ".join(t)}'
    f = card['fired']; who = 'B and M6' if (f['B'] and f['M6']) else ('B' if f['B'] else 'M6')
    return f'{name} - flagged by {who} (no tactic indicator matched)'
def _count(c): return 'never seen' if c == 0 else f'seen {c:,} time{"s" if c != 1 else ""}'
NOTE_N = ' (command-line pattern; digits shown as <n>)'                    # 3b-r9 PG.3: <n> is the digit placeholder, not a typo
PAT_LABEL = 'Rarest command-line pattern (numbers shown as <n>)'              # L10 2c: the "How rare it is" row label wherever the rarest command-line pattern (digits as <n>), not the raw
                                                                               # command, is shown (the What to Check panel left the page in 3b-r11; what_to_check()
                                                                               # only feeds the card JSON export and keeps its PG.3 note)
def _cut(t): t = str(t); return t if len(t) <= 160 else t[:159] + '…'
def _first_more(toks):
    """PG.6b: the first rarest token (cut at 160 characters as in What to Check) + '+N more'; '' when there are none"""
    toks = [str(t) for t in toks if str(t).strip()]
    return (_cut(toks[0]) + (f' +{len(toks) - 1} more' if len(toks) > 1 else '')) if toks else ''
_ACT1 = {'network connections': 'network connection', 'connections to external addresses': 'connection to an external address',
         'distinct destination ports': 'distinct destination port', 'file creations': 'file creation', 'executable-file creations': 'executable-file creation',
         'file creations in temp folders': 'file creation in a temp folder', 'registry changes': 'registry change',
         'registry changes in autostart (persistence) keys': 'registry change in an autostart (persistence) key', 'DNS queries': 'DNS query',
         'distinct DNS names queried': 'distinct DNS name queried', 'accesses to LSASS (credential store)': 'access to LSASS (credential store)',
         'remote threads in other processes': 'remote thread in another process', 'named pipes': 'named pipe'}
BH = 'normal activity'                                                  # L3 wording rule (was 3b-r10 "the benign history"; same pooled meaning)
PREV = 'Prevalence in normal activity'
def _tail(c):
    """L3 4a: the rarity tail after the em dash"""
    return 'first seen: never seen in normal activity before' if c == 0 else f'seen {c:,} time{"s" if c != 1 else ""} in normal activity'
def history_def():
    """L3 4a: the one definition of "normal activity" (How rare it is header tooltip, Model Card); N read from the bundle"""
    n = int(L.bundle()['novelty_base']['n_training_benign_sessions'])
    return (f'Normal activity = the benign sessions the models were trained on ({n:,}) plus, for a LIVE import, its warm-up sessions '
            f'(all hosts pooled; REPLAY has none).')
def nw(t):
    """L3 4a: display-only wording for reference text read from the frozen gui/indicator_ref.json (file unchanged; the facts never use these fields)"""
    return re.sub(r'(?:the )?benign history', BH, str(t), flags=re.I)
def _cut120(t): t = str(t); return t if len(t) <= 120 else t[:117] + '...'
def orig_cmds(card, toks):
    """L3 4b / 6c: for each command template, the command line AS LOGGED of the first process of the session (start order) whose template
    equals it - the template comes from importer.template (the same hash-checked map that builds TOK_templates); no process maps -> the template"""
    P = card['process_tree']; first = {}
    for c in P.sort_values('ts', kind='stable').cmd if 'ts' in P else P.cmd:
        try: t = imp.template(c)
        except Exception: continue
        if t not in first and c is not None and not (isinstance(c, float) and np.isnan(c)): first[t] = str(c)
    return [first.get(str(t), str(t)) for t in toks]
def _seen(c): return 'never been seen' if c == 0 else f'been seen {c:,} time{"s" if c != 1 else ""}'
def _novel_named(card, n):
    """PG.6 safeguard for F_n_novel_templates: name the rarest command only when the card agrees with the feature - the rarest command's
    benign count is 0 (never seen) and the number of never-seen command lines on the card is the feature's N"""
    rc = card['rarest_command']; toks = [str(t) for t in rc['tokens'] if str(t).strip()]
    return bool(toks) and int(rc['benign_count']) == 0 and len(toks) == n
def _names(toks):
    """r11: up to 3 names joined ("a and b", "a, b and c"); more than 3: the first two + "+N more" (each cut at 160 characters)"""
    t = [_cut(x) for x in toks if str(x).strip()]
    if len(t) > 3: return f'{t[0]}, {t[1]} +{len(t) - 2} more'
    return t[0] if len(t) == 1 else ', '.join(t[:-1]) + ' and ' + t[-1]
def _across(N): return f'across all {N} processes' if N != 1 else 'in its only process'
HINT = {'F_cmd_entropy_max': 'random-looking text, as in encoded commands, scores higher', 'E_cmd_entropy': 'random-looking text, as in encoded commands, scores higher',
        'F_n_ip_literals': 'raw IP addresses instead of names', 'E_n_ip_literals': 'raw IP addresses instead of names',
        'F_n_portspec': 'explicit network ports', 'E_n_portspec': 'explicit network ports'}                     # r11: fixed meaning hints
WIDE = ('F_n_images', 'F_n_shell', 'F_n_discovery', 'F_n_syschange', 'F_n_proxyexec', 'F_n_ip_literals', 'F_n_portspec')   # r11 "across all N processes"
# r11 PG.8: zero-value sentences (value == 0 and SHAP < 0 only), B session features F_share_* / F_n_* / F_any_* / F_act_*
ZERO_SHARE = {'unsigned': 'ran a program without vendor information', 'il_system': 'ran at System integrity', 'il_high': 'ran at High integrity',
              'il_medium': 'ran at Medium integrity', 'acct_system': 'ran as the SYSTEM account', 'acct_service': 'ran as a service account',
              'acct_user': 'ran as a user account', 'path_sys32': 'ran a program from System32', 'path_winother': 'ran a program from elsewhere under Windows',
              'path_progfiles': 'ran a program from Program Files', 'path_writable': 'ran a program from a user-writable folder', 'path_other': 'ran a program from another folder'}
ZERO_N = {'F_n_shell': 'it started no shell / script interpreters', 'F_n_discovery': 'it started no discovery tools',
          'F_n_syschange': 'it started no system-change tools', 'F_n_proxyexec': 'it started no proxy-execution tools',
          'F_n_ip_literals': 'its command lines contain no IP addresses', 'F_n_portspec': 'its command lines specify no ports',
          'F_n_novel_templates': f'none of its command lines is new: every one has been seen in {BH}'}
ZERO_FLAG = {'hidden': 'a hidden-window or no-profile option (-w hidden / -nop)'}             # 3b-r11b 4: the flag also matches -nop / -noprofile
def zero_sentence(f, N):
    """the r11 zero-value sentence for B feature f (None when f has none)"""
    if f.startswith('F_share_') and f[8:] in ZERO_SHARE: return (f'none of its {N} processes ' if N != 1 else 'its only process never ') + ZERO_SHARE[f[8:]]
    if f in ZERO_N: return ZERO_N[f] + ('' if f == 'F_n_novel_templates' else f', {_across(N)}')
    if f.startswith('F_any_') and f[6:] in xp._FLAG: return f'no command line contains {ZERO_FLAG.get(f[6:], xp._FLAG[f[6:]])}'
    if f.startswith('F_act_') and f[6:] in xp._ACT: return f'{_across(N)} it made no {xp._ACT[f[6:]]}'
    return None
def _zero(f, v): return f.startswith(('F_share_', 'F_n_', 'F_any_', 'F_act_')) and v is not None and float(v) == 0
def _sentence(card, f, v, st_, neg=False):
    """one display sentence for feature f with value v (explain._template + the r9 / r10 / r11 wording rules) -> (supported, sentence | None);
    st_ = panel state: 'cmd' the rarest command is already named in this panel, 'novel_named' F_n_novel_templates names it, 'N' processes,
    'proc' M6's explained process (M6 sentences name it). None = the sentence is dropped (r11: rarest command already named)."""
    N = st_.get('N', 0)
    if neg and _zero(f, v) and zero_sentence(f, N): return True, zero_sentence(f, N)
    ok, s = xp._template(f, v)
    if f.startswith(('F_act_', 'E_act_')) and xp._n(v) == 0: return True, s.replace(' made 0 ', ' made no ')
    if f.startswith(('F_act_', 'E_act_')) and xp._n(v) == 1: s = s.replace(xp._ACT[f[6:]], _ACT1.get(xp._ACT[f[6:]], xp._ACT[f[6:]]))
    if f == 'F_n_novel_templates':
        n = xp._n(v); s = f'{n} of its command lines {"has" if n == 1 else "have"} never been seen in {BH}'
        if st_['novel_named'] and not st_['cmd']:                            # L3 4b: the command lines as logged, listed under the bullet
            toks = [str(t) for t in card['rarest_command']['tokens'] if str(t).strip()]
            st_['cmds'] = orig_cmds(card, toks); s += ':'; st_['cmd'] = True
    elif f in ('F_rare_image_max', 'F_rare_template_max'):
        c = xp._n(np.expm1(-v)); key = 'rarest_program' if 'image' in f else 'rarest_command'
        if key == 'rarest_program':
            toks = [str(t) for t in card[key]['tokens'] if str(t).strip()]; nm = _names(toks) if (toks and int(card[key]['benign_count']) == c) else ''
            many = len(toks) > 1
            s = (f'it ran {nm}, never seen in {BH}' if c == 0 else (f'its rarest programs ({nm}) have each {_seen(c)} in {BH}' if many else
                 f'its rarest program ({nm}) has {_seen(c)} in {BH}')) if nm else \
                (f'it ran a program never seen in {BH}' if c == 0 else f'its rarest program has {_seen(c)} in {BH}')
        elif st_['novel_named'] and not neg:                                 # r11: already named in the never-seen-command-lines sentence -> dropped
            return ok, None
        elif st_['cmd']:
            s = f'its rarest command line (named above) has {_seen(c)} in {BH}'
        else:                                                                # L3 4b: as logged, cut at 120; no <n> note in this box
            toks = [str(t) for t in card[key]['tokens'] if str(t).strip()]
            nm = (_cut120(orig_cmds(card, toks[:1])[0]) + (f' +{len(toks) - 1} more' if len(toks) > 1 else '')) if (toks and int(card[key]['benign_count']) == c) else ''
            s = f'its rarest command ({nm}) has {_seen(c)} in {BH}' if nm else f'its rarest command line has {_seen(c)} in {BH}'
            st_['cmd'] = st_['cmd'] or bool(nm)
    elif f == 'F_log_duration' and f'{np.expm1(v):.0f}' == '1': s = 'it lasted 1 second'
    elif s.endswith(' 1 characters'): s = s[:-len('characters')] + 'character'
    if f in HINT: s += f' ({HINT[f]})'
    if f.startswith('F_act_'): s = s.replace('its processes made ', f'{_across(N)} it made ', 1)
    elif f.startswith('F_share_') or f in WIDE: s += f', {_across(N)}'
    p = st_.get('proc')
    if p and f.startswith('E_'):                                             # r11: M6 sentences name their process
        if s.startswith('the program '): s = f'{p} ' + s[len('the program '):]
        elif s.startswith('its '): s = f"{p}'s " + s[len('its '):]
        elif s.startswith('it '): s = f'{p} ' + s[len('it '):]
    return ok, s
def _usable(r):
    v = r['value']; return not (v is None or (isinstance(v, float) and np.isnan(v)))
def _state(card, m):
    return {'cmd': False, 'novel_named': False, 'N': len(card['process_tree']), 'proc': card['M6_explained']['name'] if m == 'M6' else None}
def plain_display(card, m, k=5, neg=False, detail=None):
    """3b-r9/r10/r11 display layer over explain.plain_words (explain.py stays frozen). Positive (neg=False): explain.plain_words' selection
    (top k with SHAP > 0 whose own value supports the sentence), same order; only the wording changes (singulars, "normal activity",
    named rarest programs / command, "across all N processes", meaning hints, M6 sentences name the process). r11: B's rarest-command
    sentence is dropped when the never-seen-command-lines sentence already names the command.
    neg=True (PG.8): up to 2 shown features (top k) with SHAP < 0, most negative first; a value of 0 of an F_share_* / F_n_* / F_any_* /
    F_act_* feature uses the r11 zero-value sentence; otherwise the template only where the value supports it.
    detail (L3 4b, positive only): a dict that receives idx (the never-seen command-lines bullet, or None) and cmds (its command lines as logged)."""
    view = card[f'{m}_view']
    if 'error' in view: return []
    top = view['shown'][:k]
    pos = [r for r in top if r['shap'] > 0 and xp._template(r['feature'], r['value'])[0]]     # explain.plain_words' own rule
    nv = [r for r in pos if r['feature'] == 'F_n_novel_templates']
    st_ = _state(card, m); st_['novel_named'] = bool(nv) and _novel_named(card, xp._n(nv[0]['value']))
    out, idx = [], None
    for r in pos:
        x = _sentence(card, r['feature'], r['value'], st_)[1]
        if x:
            if r['feature'] == 'F_n_novel_templates' and st_.get('cmds'): idx = len(out)
            out.append(x)
    if detail is not None: detail.update(idx=idx, cmds=st_.get('cmds') or [])
    if not neg: return out
    st_['cmd'] = st_['cmd'] or st_['novel_named']; st_['novel_named'] = False
    out = []
    for r in sorted([r for r in top if r['shap'] < 0 and _usable(r)], key=lambda r: r['shap']):
        ok, s = _sentence(card, r['feature'], r['value'], st_, neg=True)
        if ok and s: out.append(s)
        if len(out) == 2: break
    return out
def pull_line(card, m='B'):
    """PG.8: 'Pulling the score down: <sentence>; <sentence>.' or '' (B only)"""
    d = plain_display(card, m, neg=True); return f'Pulling the score down: {"; ".join(d)}.' if d else ''
PW_HEAD = {'B': 'Pushed B toward the malicious class (patterns learned from labelled training sessions):',
           'M6': 'Pushed M6 toward the malicious class (patterns learned from labelled training processes):'}
def m6_note(card):
    """r11: first line of M6's In Plain Words box when M6 did not fire"""
    d = card['decision']['M6']
    return '' if card['fired']['M6'] else f'M6 did not fire: its highest process scored {d["score"]:.3f} ≤ {d["threshold"]:.4f}. The contributions below are small.'
SUMMARY_MAX = 290       # PG.7: measured at 1280 / 1440 px (15 px, max 1200 px): every REPLAY summary up to 290 characters fits in 2 lines; longer -> no command clause
def summary(card, alert, warm):
    """PG.7 (3b-r11b C: without the matched-indicator sentence): one line under the headline (alert cards only): the rarest command line and its benign count, which
    model(s) scored above the frozen threshold - all values from explain.evidence. Returns (text, command clause dropped) or (None, False)."""
    if warm or not alert: return None, False
    s1 = ''                                                                # 3b-r11b C: tactics are already the chips and the headline
    toks = [str(x) for x in card['rarest_command']['tokens'] if str(x).strip()]
    s2 = (f'Its rarest command line ({toks[0] if len(toks[0]) <= 120 else toks[0][:119] + "…"}) has {_seen(int(card["rarest_command"]["benign_count"]))} in {BH}.') if toks else ''   # (unused since 3b-r11c 4)
    f = card['fired']
    s3 = ('Both models (B and M6) scored it above their frozen threshold.' if (f['B'] and f['M6']) else
          'The session model (B) scored it above its frozen threshold.' if f['B'] else 'The process model (M6) scored it above its frozen threshold.' if f['M6'] else '')
    full = ' '.join(x for x in (s1, s2, s3) if x)
    if len(full) > SUMMARY_MAX and s2: return ' '.join(x for x in (s1, s3) if x), True
    return full, False
def _pl(card, m):
    """the plain words shown for model m (kept in ss['last_plain'][m] / ss['last_pull'][m] / ss['last_plain_cmds'][m] for the tests)"""
    d = {}; p = plain_display(card, m, detail=d); st.session_state.setdefault('last_plain', {})[m] = p; st.session_state.setdefault('last_plain_cmds', {})[m] = d
    u = pull_line(card) if m == 'B' else ''; st.session_state.setdefault('last_pull', {})[m] = u; return p, u, d
# ------------------------------------------------------------------ r11 feature labels, "what the models weighed"
def label(name): return str(name)                                     # L3 4a: the glossary's own "normal activity" (the r11 "benign history" override removed; facts keep it - llm_summary._facts_label)
def short_label(name): return re.sub(r'\s*\([^()]*\)$', '', label(name))                            # trailing "( ... )" dropped
def _sv(x): return f'{"+" if x >= 0 else "−"}{abs(x):.2f}'
def weighed(card, warm=False):
    """3b-r11c 7: one short line per model, labels only (scores are in the detection row, the negative side is in the SHAP panel)"""
    f = card['fired']; out = {}
    pos = lambda v, n: [short_label(r['name']) for r in v.get('shown', []) if r['shap'] > 0][:n] if 'error' not in v else []
    b = pos(card['B_view'], 2); m = pos(card['M6_view'], 1); name = card['M6_explained']['name']
    out['B'] = (f'B (whole session) — top reasons: {", ".join(b)}.' if b else 'B (whole session) — no shown feature raised the score.') if f['B'] else 'B did not fire.'
    out['M6'] = (f'M6 ({name}) — top reason: {m[0]}.' if m else f'M6 ({name}) — no shown feature raised the score.') if f['M6'] else 'M6 did not fire.'
    return out
def weighed_rows(card):
    """3b-r11f 3c: the same content as weighed() as (label, value) rows"""
    f = card['fired']; name = card['M6_explained']['name']
    pos = lambda v, n: [short_label(r['name']) for r in v.get('shown', []) if r['shap'] > 0][:n] if 'error' not in v else []
    b = pos(card['B_view'], 2); m = pos(card['M6_view'], 1)
    return [('B (whole session)', (f'top reasons: {", ".join(b)}.' if b else 'no shown feature raised the score.') if f['B'] else 'did not fire.'),
            (f'M6 ({name})', (f'top reason: {m[0]}.' if m else 'no shown feature raised the score.') if f['M6'] else 'did not fire.')]
# ------------------------------------------------------------------ r11 indicator reference (static, hash-checked) + activity matcher
REF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'indicator_ref.json'); _REF = {}
def ref():
    """gui/indicator_ref.json, refused unless its SHA-256 equals the P3_SHA256.txt entry (same pattern as the bundle check)"""
    if 'ref' not in _REF:
        h = imp._sha(REF_PATH)
        if h != imp._frozen('gui/indicator_ref.json'): raise RuntimeError('gui/indicator_ref.json SHA-256 differs from P3_SHA256.txt: refusing to open the card')
        _REF['ref'] = json.load(open(REF_PATH, encoding='utf-8')); _REF['sha'] = h
    return _REF['ref']
_SCHTASKS = r'schtasks(\.exe)?\b.*\s/create\b'; _SCCREATE = r'\bsc(\.exe)?\s+create\b'      # reproduced character for character from explain.tactics (inline there)
# 3b-r12: BRANCH_TACTIC stays on explain's INTERNAL labels ('de' -> the pre-v19 label): the matcher and its safety gate (attributed tactics a
# subset of explain.tactics) compare with explain's own output. Every DISPLAYED tactic goes through attack_map (branch_tactic / map_tactics).
BRANCH_TACTIC = {'impact': 'Impact', 'cred': 'Credential Access', 'lat': 'Lateral Movement', 'pers': 'Persistence', 'de': 'Defense Evasion',
                 'pe': 'Privilege Escalation', 'c2': 'Command and Control', 'col': 'Collection', 'exec': 'Execution', 'disc': 'Discovery'}
def _f(r, c):
    v = r.get(c, 0); return 0.0 if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)
def branches(r):
    """r11 item 5: the D2.9 branches one process (an explain.session_procs row) matches - explain's own compiled patterns and FAM lists"""
    cmd = '' if (r.get('cmd') is None or (isinstance(r.get('cmd'), float) and np.isnan(r.get('cmd')))) else str(r['cmd']); img = imp.base(r['image']); cl = cmd.lower(); b = []
    if xp._IMPACT.search(cmd):
        b += [k for k, w in (('impact_vss', 'vssadmin'), ('impact_wbadmin', 'wbadmin'), ('impact_bcdedit', 'bcdedit')) if w in cl]
    if 'ransom' in img or 'wiper' in img: b.append('impact_name')
    if _f(r, 'E_flag_regsave') == 1: b.append('cred_regsave')
    if xp._DUMP.search(cmd): b.append('cred_dumptool')
    if _f(r, 'E_act_access_lsass') > 0: b.append('cred_lsass')
    if _f(r, 'E_flag_adminshare') == 1: b.append('lat_adminshare')
    if _f(r, 'E_act_reg_persist') > 0: b.append('pers_reg')
    if re.search(_SCHTASKS, cmd, re.I): b.append('pers_schtasks')
    if re.search(_SCCREATE, cmd, re.I): b.append('pers_sc')
    b += [k for k, c in (('de_enc', 'E_flag_enc'), ('de_hidden', 'E_flag_hidden'), ('de_firewall', 'E_flag_firewall')) if _f(r, c) == 1]
    if img in xp._PROXY and (xp._URL_IP.search(cmd) or xp._WRIT.search(cmd) or xp._SCRIPT.search(cmd)): b.append('de_proxy')
    if _f(r, 'E_act_remthread') > 0: b += ['de_remthread', 'pe_remthread']
    if _f(r, 'E_flag_download') == 1: b.append('c2_download')
    if xp._ARCH.search(cmd): b.append('col_archive')
    if r.get('E_pclass') == 'writable' and _f(r, 'E_unsigned') == 1: b.append('exec_writable')
    if img in imp.FAM['shell'] and (_f(r, 'E_flag_enc') == 1 or _f(r, 'E_flag_hidden') == 1 or _f(r, 'E_flag_download') == 1): b.append('exec_shellflag')
    if img in imp.FAM['discovery']: b.append('disc_tool')
    return b
def match_activities(SP):
    """every process of explain.session_procs (start order) with at least one branch: dict(guid, process, command, branches, tactics)"""
    out = []
    for r in SP.to_dict('records'):
        b = branches(r)
        if b:
            t = list(dict.fromkeys(BRANCH_TACTIC[x.split('_')[0]] for x in b))
            out.append(dict(guid=r['guid'], process=imp.base(r['image']), command=r.get('cmd') or '', branches=b, tactics=t))
    return out
def attributed(card, SP):
    """(matched lines restricted to explain.tactics, tactics explain returned that no process carries). The restriction is defensive:
    the safety test checks that the matcher never attributes a tactic explain did not return."""
    tt = [t for t, _ in card['tactics']]; lines = []
    for a in match_activities(SP):
        keep = [x for x in a['branches'] if BRANCH_TACTIC[x.split('_')[0]] in tt]
        if keep: lines.append(dict(a, branches=keep, tactics=[t for t in a['tactics'] if t in tt]))
    got = {t for a in lines for t in a['tactics']}; return lines, [t for t in tt if t not in got]
def phrases(a):
    R = ref()['tactics']; return list(dict.fromkeys(R[AM.branch_tactic(x)]['activities'][x] for x in a['branches']))
# ------------------------------------------------------------------ 3b-r12: tactics shown in MITRE ATT&CK v20.1 (attack_map; explain's labels unchanged)
def card_attack(card, lines, count=True):
    """the card's tactics in ATT&CK v20.1, in explain's order: [dict(tactic, attack_id, indicator, evidence)]; explain's label is kept as
    "indicator"; a label listed in indicator_map (the pre-v19 Defense Evasion) is mapped by the branches the matcher attributes (lines)"""
    bs = [b for x in lines for b in x['branches']]; out = []
    for lab, ev in card['tactics']:
        for t, i in AM.map_tactics([lab], bs, count=count):
            if t not in [o['tactic'] for o in out]: out.append(dict(tactic=t, attack_id=i, indicator=lab, evidence=ev))
    return out
def line_tactics(x):
    """the mapped tactics of one matched process line (its explain labels + its own branches)"""
    return [t for t, _ in AM.map_tactics(x['tactics'], x['branches'])]
def unattr_tactics(unattr):
    """explain tactics no process carries ("matched by the session as a whole"), mapped without branches"""
    return [t for t, _ in AM.map_tactics(list(unattr), [])]
_QMAP = {}
def _host_res(res, h):
    return dict(res, **{k: res[k][res[k].host == h] for k in ('procs', 'pt', 'events') if k in res and 'host' in getattr(res[k], 'columns', [])})
def queue_attack(data):
    """row -> the alert's tactics in ATT&CK v20.1 (names, explain's order) for every row of data['queue']: the activity matcher runs per alert
    whose labels need branch information (display only; explain.session_procs on the import reduced to the alert's host, same output)"""
    Q = data['queue']; key = (data['id'], tuple(Q.row), tuple(Q.tactics))
    if key not in _QMAP:
        im = {k for k, v in AM.ref()['indicator_map'].items() if isinstance(v, dict)}; out = {}; hr = {}
        for r, h, s in zip(Q.row, Q.host, Q.tactics):
            labs = [x.strip() for x in str(s or '').split(',') if x.strip()]; lines = []
            if any(l in im for l in labs):
                if h not in hr: hr[h] = _host_res(data['res'], h)
                lines, _ = attributed(dict(tactics=[(l, '') for l in labs]), xp.session_procs(hr[h], int(r)))
            out[int(r)] = [x['tactic'] for x in card_attack(dict(tactics=[(l, '') for l in labs]), lines)]
        _QMAP[key] = out
    return _QMAP[key]
# ------------------------------------------------------------------ 3b-r11h 1: TRIGGER spans (the matcher's own compiled patterns)
ACT_BRANCHES = ('pers_reg', 'cred_lsass', 'de_remthread', 'pe_remthread', 'disc_tool', 'exec_writable', 'impact_name')   # decided by Sysmon activity / image name: no span
def branch_patterns(b):
    """the compiled pattern(s) that decide branch b in branches() / importer features (same objects, same order); [] for activity / image branches"""
    if b.startswith('impact_') and b != 'impact_name': return [xp._IMPACT]
    F = imp.FLAGS
    return {'cred_regsave': [F['regsave']], 'cred_dumptool': [xp._DUMP], 'lat_adminshare': [F['adminshare']], 'pers_schtasks': [re.compile(_SCHTASKS, re.I)],
            'pers_sc': [re.compile(_SCCREATE, re.I)], 'de_enc': [F['enc']], 'de_hidden': [F['hidden']], 'de_firewall': [F['firewall']],
            'de_proxy': [xp._URL_IP, xp._WRIT, xp._SCRIPT], 'c2_download': [F['download']], 'col_archive': [xp._ARCH],
            'exec_shellflag': [F['enc'], F['hidden'], F['download']]}.get(b, [])
def trigger_span(b, cmd):
    """(start, end) of the first match of b's pattern in cmd, extended to the end of the next whitespace-separated token; None if no pattern / no match"""
    cmd = '' if cmd is None or (isinstance(cmd, float) and np.isnan(cmd)) else str(cmd)
    for rx in branch_patterns(b):
        m = rx.search(cmd)
        if m:
            j, n = m.end(), len(cmd)
            while j < n and cmd[j].isspace(): j += 1
            while j < n and not cmd[j].isspace(): j += 1
            return (m.start(), j)
    return None
def snippet(cmd, sp, cut=48):
    t = ' '.join(str(cmd)[sp[0]:sp[1]].split()); return t if len(t) <= cut else t[:cut - 1] + '…'
def join_snippets(sn, cut=70):
    """distinct snippets joined ' · '; leading tokens common to all shown once ("reg save hklm\\sam · hklm\\system"); (text, full text)"""
    sn = list(dict.fromkeys(sn)); full = ' · '.join(sn)
    if len(sn) > 1:
        tk = [x.split(' ') for x in sn]; k = 0
        while all(len(t) > k + 1 for t in tk) and len({t[k] for t in tk}) == 1: k += 1
        if k: sn = [sn[0]] + [' '.join(t[k:]) for t in tk[1:]]
    t = ' · '.join(sn); return (t if len(t) <= cut else t[:cut - 1] + '…'), full
def tree_spans(lines, P):
    """guid -> sorted distinct (start, end) highlight spans: each matched pattern branch of that process, on that process's own command"""
    cm = dict(zip(P.guid, P.cmd)); out = {}
    for x in lines:
        for b in x['branches']:
            sp = trigger_span(b, cm.get(x['guid'], x['command']))
            if sp: out.setdefault(x['guid'], set()).add(sp)
    return {g: sorted(v) for g, v in out.items()}
def hl_cmd(cmd, spans):
    """the command with the trigger spans marked (search-hit look); overlapping spans merged"""
    cmd = '' if cmd is None or (isinstance(cmd, float) and np.isnan(cmd)) else str(cmd)
    if not spans: return L.esc(cmd)
    mg = []
    for a_, b_ in sorted(spans):
        if mg and a_ <= mg[-1][1]: mg[-1] = (mg[-1][0], max(mg[-1][1], b_))
        else: mg.append((a_, b_))
    out, k = [], 0
    for a_, b_ in mg:
        out.append(L.esc(cmd[k:a_])); out.append(f'<mark class="thit" style="background:#23394A;color:#E6EDF3;font-weight:700;border-radius:3px;padding:0 2px">{L.esc(cmd[a_:b_])}</mark>'); k = b_
    return ''.join(out) + L.esc(cmd[k:])
def wh_rows(lines, unattr):
    """3b-r11h 1a: one row per process group (r11c grouping: >= 3 processes with the identical branch set; rows in first-start order);
    each row: one line per branch with tactic, phrase and TRIGGER (distinct extended match spans of the group's commands, '-' for activity / image branches)"""
    groups = []
    for x in lines:
        g_ = next((g for g in groups if g['branches'] == x['branches']), None)
        if g_: g_['items'].append(x)
        else: groups.append(dict(branches=x['branches'], items=[x]))
    ents = []
    for g_ in groups:
        if len(g_['items']) >= 3: ents.append(('group', g_))
        else: ents += [('one', x) for x in g_['items']]
    order_ = {x['guid']: i for i, x in enumerate(lines)}
    ents.sort(key=lambda e: order_[e[1]['items'][0]['guid']] if e[0] == 'group' else order_[e[1]['guid']])
    R_t = ref()['tactics']; rows = []
    for kind, e in ents:
        it = e['items'] if kind == 'group' else [e]; names = list(dict.fromkeys(x['process'] for x in it)); br = []
        for b in it[0]['branches']:
            t = AM.branch_tactic(b); sps = [(x['command'], trigger_span(b, x['command'])) for x in it]   # 3b-r12: the DISPLAYED tactic (v20.1)
            sn = [snippet(c, sp) for c, sp in sps if sp]; txt, full = join_snippets(sn) if sn else ('-', '-')
            br.append(dict(branch=b, tactic=t, phrase=R_t[t]['activities'][b], snippets=sn, trigger=txt, trigger_full=full, activity=b in ACT_BRANCHES))
        nc = {}
        for x in it: nc[x['process']] = nc.get(x['process'], 0) + 1      # L3 4c: one count per program name, first-start order (display only)
        rows.append(dict(kind=kind, guids=[x['guid'] for x in it], names=names, n=len(it), branches=br, name_counts=list(nc.items())))
    for t in unattr_tactics(unattr):                                       # 3b-r12: mapped (expected never: Defense Evasion always has a de_* branch)
        rows.append(dict(kind='session', guids=[], names=[], n=0, branches=[dict(branch='', tactic=t, phrase='matched by the session as a whole', snippets=[], trigger='-', trigger_full='-', activity=True)]))
    return ents, rows
WH_LAYOUT = 3                                                              # 3b-r11i 1: 3 columns (TACTIC | WHAT IT DID | PROCESS), TRIGGER on a line under its phrase
def tactic_chip(t):
    sv = AM.display_severity(t); c = L.SEVCOL.get(sv, '#C3CFDA')                # 3b-r12: Stealth / Defense Impairment are not in explain.SEVERITY
    return (f'<span class="wh-chip" data-sev="{L.esc(sv)}" style="display:inline-flex;align-items:center;font-family:{L.MONO};font-size:11px;font-weight:500;color:#C3CFDA;'
            f'background:#0F1922;border:1px solid #23394A;border-left:3px solid {c};border-radius:4px;padding:2px 8px;white-space:nowrap">{L.esc(t)}</span>')
def wh_lines(r):
    """3b-r11i 2/3: a row's display lines - branches with the same phrase merged into one line (their chips side by side); each line's
    trigger = the distinct triggers of its pattern branches (None for activity / image-name branches); when every trigger-bearing line
    of the row has the identical trigger it is printed once, under the row's last line"""
    out = []
    for b in r['branches']:
        ln = next((x for x in out if x['phrase'] == b['phrase']), None)
        if ln is None: ln = dict(phrase=b['phrase'], tactics=[], branches=[], trig=[]); out.append(ln)
        if b['tactic'] not in ln['tactics']: ln['tactics'].append(b['tactic'])
        ln['branches'].append(b['branch'])
        if b['trigger'] != '-' and (b['trigger'], b['trigger_full']) not in ln['trig']: ln['trig'].append((b['trigger'], b['trigger_full']))
    for x in out: x['trigger'] = x['trig'] or None
    tb = [x for x in out if x['trigger']]
    if len(tb) > 1 and all(x['trigger'] == tb[0]['trigger'] for x in tb):  # identical on every trigger-bearing line: once, under the last line
        t_ = tb[0]['trigger']
        for x in out: x['trigger'] = None
        out[-1]['trigger'] = t_
    return out
def wh_html(rows, layout=None):
    """the WHAT HAPPENED table (3b-r11i): TACTIC | WHAT IT DID | PROCESS on one CSS grid; one line per distinct phrase (chips side by side),
    the TRIGGER on a line under its phrase in the process-tree highlight style, no line for branches without a trigger"""
    trig = lambda t, full: (f'<mark class="wh-trig" title="{L.esc(full)}" style="font-family:{L.MONO};font-size:12px;overflow-wrap:anywhere;color:#E6EDF3;'   # = the tree's search-hit mark
                            f'font-weight:700;background:#23394A;border-radius:3px;padding:0 2px;box-decoration-break:clone;-webkit-box-decoration-break:clone">{L.esc(t)}</mark>')
    head = ['TACTIC', 'WHAT IT DID', 'PROCESS']
    cells = [f'<span class="wh-head" style="font-family:{L.MONO};font-size:11px;color:#8FA3B5;letter-spacing:0.08em;padding:0 16px 6px 0">{h}</span>' for h in head]
    r0 = 2
    for i, r in enumerate(rows):
        ls = wh_lines(r); r['lines'] = ls; n = len(ls); top = 'border-top:1px solid #1E2A35;'
        nm = r['names']; pc = r.get('name_counts') or [(x, 1) for x in nm]; ptxt = name_counts(pc)          # L3 4c: "cmd.exe (3) · reg.exe (3)"
        for j, x in enumerate(ls):
            pt = f'padding-top:{10 if j == 0 else 4}px;padding-bottom:{10 if j == n - 1 else 0}px;padding-right:16px;' + (top if j == 0 else '')
            cells.append(f'<span class="wh-tac" data-row="{i}" style="{pt}display:flex;flex-wrap:wrap;gap:4px;align-content:flex-start">{"".join(tactic_chip(t) for t in x["tactics"])}</span>')
            tl = ''.join(f'<span class="wh-tcell" style="line-height:1.45">{trig(t, full)}</span>' for t, full in (x['trigger'] or []))
            cells.append(f'<span class="wh-what" data-row="{i}" style="{pt}display:flex;flex-direction:column;gap:2px">'
                         f'<span class="wh-phrase" style="font-size:13px;color:#C3CFDA;line-height:1.45">{L.esc(x["phrase"])}</span>{tl}</span>')
            if j == 0:
                cells.append(f'<span class="wh-proc" data-row="{i}" title="{L.esc(name_counts(pc, k=None))}" style="grid-row:{r0} / span {n};grid-column:3;padding:10px 0;{top}font-family:{L.MONO};font-size:12px;color:#E6EDF3;overflow-wrap:anywhere">'
                             + (name_counts_html(pc) if nm else '<span style="color:#8FA3B5">-</span>') + '</span>')
            r0 += 1
    # TACTIC column capped at 200 px: merged chips sit side by side when they fit and wrap inside the cell otherwise, so the phrases keep one line
    return f'<div class="wh-table" style="display:grid;grid-template-columns:fit-content(200px) minmax(0,1fr) fit-content(170px);column-gap:0;align-items:stretch">{"".join(cells)}</div>'
def name_counts(pairs, k=4):
    """L3 4c: [(name, count)] -> "cmd.exe (3) · reg.exe (3)" (no "(1)"); more than k names -> the first k + " +N more" (N names); k=None: all"""
    pairs = list(pairs); sh = pairs if k is None else pairs[:k]
    return ' · '.join(f'{n} ({c})' if c > 1 else str(n) for n, c in sh) + (f' +{len(pairs) - k} more' if (k is not None and len(pairs) > k) else '')
def name_counts_html(pairs, k=4):
    """L3b 2: the same text as name_counts, HTML-escaped, each "name (N)" in its own white-space:nowrap span, so a line breaks only at " · "
    (a name never separates from its count)"""
    pairs = list(pairs); sh = pairs if k is None else pairs[:k]
    nb = lambda t: f'<span class="pn" style="white-space:nowrap">{L.esc(t)}</span>'
    return ' · '.join(nb(f'{n} ({c})' if c > 1 else str(n)) for n, c in sh) + (' ' + nb(f'+{len(pairs) - k} more') if (k is not None and len(pairs) > k) else '')
def what_to_check(card, mt=None):
    """D2c.3 / D2c.6d - facts only, in this order: (1) rarest program(s) and rarest command line(s) with their benign counts (first two
    items, each cut at 160 characters, then "+N more"), (2) each matched tactic with its D2.9 evidence, (3) M6's explained process:
    name, path, account, integrity. The M6 plain-language sentences stay under the M6 panel only. Empty values are skipped.
    Returns [(label, text, sub-items)]."""
    out = []
    for k, lab in (('rarest_program', 'RAREST PROGRAM'), ('rarest_command', 'RAREST COMMAND LINE')):
        toks = [t for t in card[k]['tokens'] if str(t).strip()]
        cut = [t if len(t) <= 160 else t[:159] + '…' for t in map(str, toks[:2])]
        note = NOTE_N if (k == 'rarest_command' and any('<n>' in t for t in cut)) else ''          # PG.3
        if toks: out.append((lab, ', '.join(cut) + (f' +{len(toks) - 2} more' if len(toks) > 2 else '') + f' — {_tail(card[k]["benign_count"])}' + note, []))
    for x in (mt if mt is not None else card_attack(card, [], count=False)):   # 3b-r12: ATT&CK v20.1 tactic and ID, explain's evidence
        if x['evidence']: out.append((f'{x["attack_id"]} {x["tactic"]}'.strip().upper() + ('' if card['tier'] else ' (INDICATOR MATCHED, NO ALERT)'), x['evidence'], []))
    m = card['M6_explained']; parts = [str(m[k]) for k in ('name', 'path', 'account') if str(m.get(k) or '').strip()]
    if str(m.get('integrity') or '').strip(): parts.append(f'integrity {m["integrity"]}')
    if parts: out.append(("M6'S EXPLAINED PROCESS", ' · '.join(parts), []))
    return out
def start_line(view, d, fired):
    """L3 4d: B's starting value (explainer baseline) is at or above its threshold -> one line saying what it is and how B decides; '' otherwise (M6)"""
    b, thr, s = float(view['baseline']), float(d['threshold']), float(view['score'])
    if b < thr: return ''
    return (f"Starting value {b:.3f} = B's average over its balanced training data (not the alert line). B fires when its score is above {thr:.4f}; "   # L3b 1
            f"this session scored {s:.3f}, so it {'fired' if fired else 'did not fire'}"
            + (', even though its features pulled it below the starting value' if (fired and s < b) else '') + '.')
def caption(view, full):
    """'top k explain p%': p = sum |SHAP| of the shown features / sum |SHAP| of all features of that model for this row"""
    if 'error' in view or 'error' in full: return None, None
    tot = sum(abs(r['shap']) for r in full['shown']); sh = sum(abs(r['shap']) for r in view['shown'])
    return len(view['shown']), (sh / tot if tot > 0 else 0.0)
# ------------------------------------------------------------------ drawing (canvas)
BARCOL = {'B': '#5EE6F5', 'M6': '#FF8A3D'}
def _bar(name, d, fired, m, warm=False):
    s, t = d['score'], d['threshold']
    return (f'<div style="padding:16px;border-radius:8px;background:#0A1118;border:1px solid #1E2A35;display:flex;flex-direction:column;gap:10px">'
            f'<div style="display:flex;justify-content:space-between;font-family:{L.MONO};font-size:12px"><span style="color:#A9B8C6">{name}</span>'
            f'{L.score(s, t, m, warm=warm, size=13)}</div><div style="position:relative;height:10px;border-radius:5px;background:#1A2733">'
            f'<div style="width:{min(max(s, 0), 1) * 100:.2f}%;height:10px;border-radius:5px;background:{BARCOL[m] if (fired and not warm) else "#4B6272"}"></div>'
            f'<div style="position:absolute;left:{t * 100:.2f}%;top:-4px;width:2px;height:18px;background:#E6EDF3"></div></div>'
            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px"><span style="font-size:12px;color:#8FA3B5">frozen threshold {t:.4f} (rule W, W080, fold D)</span>'
            f'{L.warm_chip(11, "3px 8px", "WARM-UP: NEVER ALERTS") if warm else L.fired_chip(fired, m)}</div></div>')
def disp_value(r):
    """3b-r11b 2: the rarity features carry -log1p(benign count); the table shows the count ("never seen" / "703 times"); SHAP unchanged"""
    v = r['value']
    if r['feature'] in ('F_rare_image_max', 'F_rare_template_max') and v is not None and not (isinstance(v, float) and np.isnan(v)):
        c = xp._n(np.expm1(-float(v))); return 'never seen' if c == 0 else f'{c:,} time{"s" if c != 1 else ""}'
    return L.num(v)
def prevalence(card):
    """3b-r11b 5 / 3b-r11c 3: rarest program(s) named on one line as in B's plain words (up to 3 in full, more -> first two + "+N more");
    rarest command line(s) one per line (cut at 160, up to 3, then "+N more"); the benign count and the <n> note close the item.
    Returns [(label, text)]; a command item's text is its lines joined by newlines."""
    out = []
    for k, lab in (('rarest_program', 'RAREST PROGRAM'), ('rarest_command', 'RAREST COMMAND LINE')):
        toks = [str(t) for t in card[k]['tokens'] if str(t).strip()]
        if not toks: continue
        shown = [_cut(t) for t in (toks if len(toks) <= 3 else toks[:3])]; more = len(toks) - len(shown); tail = _tail(card[k]["benign_count"])
        if k == 'rarest_program':
            out.append((lab, f'{_names(toks)} — {tail}'))
        else:
            out.append((lab, '\n'.join(shown + [(f'+{more} more — ' if more else '— ') + tail + (NOTE_N if any('<n>' in t for t in shown) else '')])))
    return out
def history_note(data):
    """3b-r11b 1: what normal activity holds, read from the bundle and this dataset (deployment terms, no dataset name)"""
    n_train = int(L.bundle()['novelty_base']['n_training_benign_sessions'])
    S = data['res']['sessions']; n_warm = int(S.warmup.sum()) if 'warmup' in S else 0
    if data['mode'] != 'LIVE': return f'({n_train:,} training sessions; no warm-up in replay)'
    return f'({n_train:,} training sessions + {n_warm:,} warm-up session{"s" if n_warm != 1 else ""} from this environment)'
def shap_rows(view, m):
    b, s_ = shap_parts(view, m); return b + s_
def shap_parts(view, m):
    """(header + feature rows + other features, sum line) of one SHAP view"""
    pos, tpos = COL[m]; mx = max([abs(r['shap']) for r in view['shown']] + [1e-12]); g = 'minmax(0,1fr) 96px 120px 72px'
    head = (f'<div class="shap-thead" style="display:grid;grid-template-columns:{g};gap:10px;font-family:{L.MONO};font-size:10px;color:#8FA3B5;letter-spacing:0.08em">'
            f'<span>FEATURE</span><span>{"THIS SESSION" if m == "B" else "THIS PROCESS"}</span><span>EFFECT</span><span style="text-align:right">SHAP</span></div>')
    rows = ''.join(
        f'<div style="display:grid;grid-template-columns:{g};gap:10px;align-items:center"><span style="font-size:13px;color:#C3CFDA;line-height:1.35">{L.esc(label(r["name"]))}</span>'
        f'<span style="font-family:{L.MONO};font-size:12px;color:#E6EDF3;overflow-wrap:anywhere">{L.esc(disp_value(r))}</span>'
        f'<div style="height:8px;border-radius:4px;background:#1A2733"><div style="height:8px;border-radius:4px;width:{max(3.0, 100 * abs(r["shap"]) / mx):.1f}%;'
        f'background:{pos if r["shap"] >= 0 else NEG[0]}"></div></div><span style="font-family:{L.MONO};font-size:12px;text-align:right;'
        f'color:{tpos if r["shap"] >= 0 else NEG[1]}">{"+" if r["shap"] >= 0 else "−"}{abs(r["shap"]):.4f}</span></div>' for r in view['shown'])
    sh = sum(r['shap'] for r in view['shown']); tot = view['baseline'] + sh + view['other_net']; z = lambda x: f'{x:.6f}'.replace('-0.000000', '0.000000')
    no = view['n_features'] - len(view['shown'])
    other = (f'<div class="shap-other" style="display:grid;grid-template-columns:minmax(0,1fr) 72px;gap:10px;align-items:center;padding-top:10px;border-top:1px dashed #23394A;font-size:13px;color:#8FA3B5">'
             f'<span>{no} other features (net)</span><span style="font-family:{L.MONO};font-size:12px;text-align:right">{"+" if view["other_net"] >= 0 else "−"}{abs(view["other_net"]):.4f}</span></div>')
    zs = lambda x: f'{x:+.6f}'.replace('-0.000000', '+0.000000')          # 3b-r7d: one line, same numbers, shorter words
    sumline = (f'<div class="shap-sumline" style="font-family:{L.MONO};font-size:12px;color:#E6EDF3;white-space:nowrap">baseline {view["baseline"]:.6f} + shown {zs(sh)} '
               f'+ {no} others {zs(view["other_net"])} = <b style="font-weight:600">{z(tot)}</b></div><span style="font-family:{L.MONO};font-size:11px;color:{"#6EE7B7" if view["sum_check"] else "#FF9A85"}">'
               f'score {view["score"]:.6f} · ' + ('sum check passed (&le; 1e-6)' if view['sum_check'] else 'SUM CHECK FAILED') + '</span>')
    return head + rows + other, sumline
PW_CMDS = 3                                                               # L3 4b: command lines listed under the bullet before "+N more"
def pw_cmds_html(cmds):
    """L3 4b: up to PW_CMDS command lines (as logged, cut at 120 with "...", full text in the tooltip); the rest behind an inline "+N more"
    toggle in the "How rare it is" style (opened label "hide")"""
    li = lambda c: (f'<li class="pw-cmd" title="{L.esc(c)}" style="font-family:{L.MONO};font-size:12px;color:#E6EDF3;overflow-wrap:anywhere">{L.esc(_cut120(c))}</li>')
    ul = lambda xs: f'<ul class="pw-cmds" style="margin:4px 0 0 0;padding-left:18px;display:flex;flex-direction:column;gap:2px">{"".join(li(c) for c in xs)}</ul>'
    rest = cmds[PW_CMDS:]
    tog = (f'<details class="prev-more pw-more"><summary style="cursor:pointer;font-size:12px;color:#5EE6F5;list-style-position:inside">'
           f'<span class="lab-more">+{len(rest)} more</span><span class="lab-hide">hide</span></summary>{ul(rest)}</details>') if rest else ''
    return ul(cmds[:PW_CMDS]) + tog
PW_CSS = '<style>.pw-more .lab-hide{display:none}.pw-more[open] .lab-more{display:none}.pw-more[open] .lab-hide{display:inline}.pw-more summary::marker{color:#5EE6F5}</style>'
def plain_html(plain, m, pull='', note='', cmds=None):
    col = COL[m][1]; lab = 'Session model (B)' if m == 'B' else 'Process model (M6)'; cmds = cmds or {}
    sub = lambda i: pw_cmds_html(cmds['cmds']) if (cmds.get('idx') == i and cmds.get('cmds')) else ''
    body = ((f'<div class="pw-note" style="font-size:13px;color:#A9B8C6">{L.esc(note)}</div>' if note else '')                      # r11: M6 did not fire
            + f'<div class="pw-head" style="font-size:13px;color:#8FA3B5">{L.esc(PW_HEAD[m])}</div>') + (('<ul style="margin:0;padding-left:18px;display:flex;flex-direction:column;gap:6px">' + ''.join(f'<li>{L.esc(s)}{sub(i)}</li>' for i, s in enumerate(plain)) + '</ul>') if plain else
           '<span style="color:#8FA3B5">no single feature both raised the score and is supported by this session\'s values</span>')
    return (f'<div class="plain-box" style="padding:16px 18px;border:1px solid #23394A;border-radius:10px;background:#0A1620;display:flex;flex-direction:column;gap:8px;font-size:14px;color:#D5DEE6;line-height:1.55">'
            f'<div style="display:flex;align-items:center;gap:10px">{L.INFO_ICON}<span style="font-family:{L.DISP};font-size:16px;font-weight:600;color:#E6EDF3">In Plain Words</span>'
            f'<b style="color:{col};font-size:13px">{lab}</b></div>{body}'
            + (f'<div class="pull-down" style="font-size:13px;color:#A9B8C6;line-height:1.5;padding-top:8px;border-top:1px dashed #23394A">{L.esc(pull)}</div>' if pull else '')   # PG.8
            + '</div>' + (PW_CSS if len(cmds.get('cmds') or []) > PW_CMDS and cmds.get('idx') is not None else ''))
def tie_names(names, k=4):
    """3b-r11c 9 / L3 4c: distinct names in first-seen order with one count each ("reg.exe (3)", no "(1)"), the first k names, then "+N more" (N names)"""
    cnt = {}
    for n in names: cnt[n] = cnt.get(n, 0) + 1
    return name_counts(cnt.items(), k)
def tie_names_html(names, k=4):
    """L3b 2: tie_names as HTML - no line break inside a "name (N)" item"""
    cnt = {}
    for n in names: cnt[n] = cnt.get(n, 0) + 1
    return name_counts_html(cnt.items(), k)
TREE_MAX = 12                                                            # D2c.6c / D2c.6f
def tree_subset(P, explained, ties, limit=TREE_MAX, matched=None):
    """D2c.6f / 3b-r11c 1 / 3b-r11e: `limit` processes chosen as (1) the explained process, (2) the tied processes in start order, (3) the
    processes the activity matcher attributes (`matched`: guid -> tactics), highest severity of their tactics first (explain.SEVERITY /
    SEV_RANK, Critical first), then start order, (4) the other processes in start order; then (3b-r11e) every in-session ancestor of those
    is added, even beyond `limit`; always SHOWN in start order.
    Returns (shown rows, number of tied processes cut)."""
    if len(P) <= limit: return P, 0
    ts = set(ties); head = ([explained] if explained is not None else []) + [g for g in P.guid if g in ts and g != explained]
    mt = matched or {}; pos = {g: i for i, g in enumerate(P.guid)}
    rk = lambda g: max(xp.SEV_RANK[AM.display_severity(t)] for t in mt[g])   # 3b-r12: explain labels or mapped names alike, never a KeyError
    att = sorted([g for g in P.guid if g in mt and g not in head], key=lambda g: (-rk(g), pos[g]))
    order = head + att + [g for g in P.guid if g not in set(head) | set(att)]
    keep = set(order[:limit]); keep |= ancestors(P, keep)                  # 3b-r11e: plus every in-session ancestor (structural context, may exceed `limit`)
    return P[P.guid.isin(keep)], len(ts - keep)
def ancestors(P, guids):
    """3b-r11e: every ancestor in this session of the given processes (parent links followed up to the session's root; cycle-safe)"""
    if 'pguid' not in P: return set()                                     # no parent links -> no ancestors
    par = dict(zip(P.guid, P.pguid)); gs = set(P.guid); out = set()
    for g in guids:
        seen = {g}; p = par.get(g)
        while p in gs and p not in seen and p != g:
            out.add(p); seen.add(p); p = par.get(p)
    return out - set(guids)
IND, GUT, DOTY = 26, 18, 22                                             # indent per level, gutter width, dot centre (px from the row top)
def tree_html(P, explained, ties, show=None, act=None, alarm=True, badges=None, spans=None):
    """the canvas process tree: cards in start order, indented by depth in the session's parent-child chain (depth from all processes).
    D2f.8 connector: for each shown parent with shown children, a vertical line at the parent's dot x from the parent's dot down to its
    last shown child's dot, drawn only in the indentation gutter (on rows whose box starts right of the line; a row whose box would
    reach the line interrupts it), plus a short elbow to each child's dot. It never crosses a process box."""
    gs = set(P.guid); par = dict(zip(P.guid, P.pguid)); dep = {}
    def depth(g, seen=()):
        if g in dep: return dep[g]
        p = par.get(g); d = 0 if (p not in gs or p == g or p in seen) else depth(p, seen + (g,)) + 1; dep[g] = d; return d
    V = (P if show is None else show).reset_index(drop=True); D = [min(depth(g), 8) for g in V.guid]; idx = {g: i for i, g in enumerate(V.guid)}
    segs = {i: [] for i in range(len(V))}                                 # row -> [(x, top, bottom|None, kind)]
    for j, g in enumerate(V.guid):
        kids = [i for i, (k, pg) in enumerate(zip(V.guid, V.pguid)) if pg == g and k != g and i > j]
        if not kids: continue
        x = IND * D[j] + GUT // 2 - 1; last = max(kids)
        segs[j].append((x, DOTY + 7, 0, 'v'))                               # from below the parent's dot to the row bottom
        for i in range(j + 1, last + 1):
            if D[i] <= D[j]: continue                                       # a row not below the parent in the tree (its dot / box would meet the line): interrupt
            segs[i].append((x, 0, None if i == last else 0, 'v'))           # through the row (last child: down to its dot)
            if i in kids: segs[i].append((x, DOTY, IND * D[i] + GUT // 2 - 7 - x, 'h'))   # elbow to the child's dot
    out = []
    for i, r in V.iterrows():
        d = D[i]; ex = r.guid == explained; tie = (r.guid in ties) and not ex and alarm   # D2e.2: ties marked only when M6 fired
        dot = (f'<span class="tnode-dot" style="width:12px;height:12px;border-radius:50%;background:{"#FF6B4A" if alarm else "#8FA3B5"};margin-top:16px"></span>' if ex else
               f'<span class="tnode-dot" style="width:12px;height:12px;border-radius:50%;border:2px solid {"#FF8A3D" if tie else "#5EE6F5"};margin-top:16px;box-sizing:border-box"></span>')
        con = ''.join((f'<span class="tconn" style="position:absolute;left:{x}px;width:2px;top:{t}px;' + (f'height:{DOTY - t}px;' if b is None else f'bottom:{b}px;') + 'background:#2A4A5C"></span>')
                      if k == 'v' else f'<span class="tconn" style="position:absolute;left:{x}px;top:{t}px;width:{max(b, 0)}px;height:2px;background:#2A4A5C"></span>'
                      for x, t, b, k in segs[i])
        bd, bg = (('#FF6B4A', '#160D0B') if alarm else ('#3A4A58', '#0D151D')) if ex else (('#FF8A3D', '#140F0A') if tie else ('#1E2A35', '#0A1118'))
        chips = ((L.chip('EXPLAINED BY M6', '#1A0905', '#FF6B4A', '#FF6B4A', size=11, pad='2px 8px') if alarm else
                  L.chip("M6'S HIGHEST-SCORING PROCESS", '#C3CFDA', '#3A4A58', size=11, weight=500, pad='2px 8px')) if ex else '') + \
                (L.chip('TIED AT THE TOP', '#FFC58A', '#2A1E10', '#2A1E10', size=11, pad='2px 8px') if tie else '')
        if badges and badges.get(r.guid):                                    # r11 2b: tactic / "first seen" badges (neutral colours, D2e.2), at most 3 per box
            room = 3 - int(bool(ex)) - int(bool(tie)); bx = badges[r.guid]
            bx = bx if len(bx) <= room else bx[:max(room - 1, 0)] + [f'+{len(bx) - max(room - 1, 0)}']
            chips += ''.join(f'<span class="tbadge">{L.chip(x, "#A9B8C6" if x != "FIRST SEEN" else "#E6EDF3", "#2A3A48" if x != "FIRST SEEN" else "#4B6272", size=11, weight=500, pad="2px 8px")}</span>' for x in bx)
        out.append(f'<div class="pnode" style="position:relative;display:flex;gap:14px;padding-left:{IND * d}px">{con}<div style="display:flex;flex-direction:column;align-items:center;width:{GUT}px;flex:none">{dot}</div>'
                   f'<div class="pbox" style="flex:1;min-width:0;padding:12px 14px;margin-bottom:12px;border:1px solid {bd};border-radius:8px;background:{bg};display:flex;flex-direction:column;gap:6px">'
                   f'<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center"><span style="font-family:{L.MONO};font-size:14px;font-weight:600">{L.esc(imp.base(r.image))}</span>{chips}'
                   f'<span style="margin-left:auto;font-family:{L.MONO};font-size:11px;color:#8FA3B5">{L.esc(L.fmt_time(r.ts))}</span></div>'
                   f'<code style="font-family:{L.MONO};font-size:12px;color:#A9B8C6;overflow-wrap:anywhere">{L.esc(r.image)}</code>'
                   f'<code class="tcmd" style="font-family:{L.MONO};font-size:12px;color:#E6EDF3;overflow-wrap:anywhere;line-height:1.6">{hl_cmd(r.cmd, (spans or {}).get(r.guid))}</code>'   # 3b-r11h 1b
                   + (f'<span class="pact" style="font-family:{L.MONO};font-size:12px;color:#A5F3FC">activity: {L.esc(act[r.guid])}</span>' if act and act.get(r.guid) else '')
                   + f'<span style="font-family:{L.MONO};font-size:11px;color:#8FA3B5">{L.esc(r.user)} · integrity {L.esc(r.integrity)} · M6 {L.esc(L.num(r.M6_score))}</span></div></div>')
    return ''.join(out)
# ------------------------------------------------------------------ D2d.3 JSON export of the card
def _js(o):
    if isinstance(o, dict): return {str(k): _js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)): return [_js(v) for v in o]
    if isinstance(o, (pd.Timestamp, dt.datetime)): return pd.Timestamp(o).isoformat()
    if isinstance(o, np.generic): o = o.item()
    if isinstance(o, float) and np.isnan(o): return None
    return o
def card_json(data, card, hl, wtc, V, P, cut, act, actc, expl, ties, shown, titles, status, alert, warm=False, smry=None, lines=(), unattr=(), wg=None, pv_=None, mt=None):
    """the card's content as shown: headline, decision strip, tier, tactics + evidence, severity, priority, What to check facts, the process
    tree rows shown (with activity), both SHAP views as shown, analyst status, dataset id, export time (UTC)"""
    dec, fired = card['decision'], card['fired']; ts = set(ties)
    strip = {k: dict(score=dec[k]['score'], threshold=dec[k]['threshold'], fired=fired[k], status='WARM-UP (not applied)' if warm else ('FIRED' if fired[k] else 'DID NOT FIRE')) for k in ('B', 'M6')}
    strip['AND-M6'] = dict(outcome=('alert, tier ' + card['tier']) if alert else ('WARM-UP (never alerts; novelty base)' if warm else 'NO ALERT'), tier=card['tier'] or None,
                           severity=card['severity'] if alert else None, priority=card['priority'] if alert else None)
    rows = [dict(start=L.fmt_time(r['ts'], year=True), start_utc=r['ts'], program=imp.base(r['image']), image=r['image'], command_line=r['cmd'], user=r['user'],
                 integrity=r['integrity'], M6_score=r['M6_score'], explained_by_M6=bool(r['guid'] == expl), tied_at_top=bool((r['guid'] in ts) and r['guid'] != expl),
                 M6_highest_score=bool(r['guid'] in ts or r['guid'] == expl),
                 activity=act.get(r['guid'], ''), activity_counts=actc.get(r['guid'], {})) for r in V.to_dict('records')]
    sh = {}
    for m_ in ('B', 'M6'):
        k, v = shown[m_]; t = titles.get(m_, ('', '', ''))
        body = {'error': v['error']} if 'error' in v else dict(score=v['score'], baseline=v['baseline'], features=[dict(name=r['name'], label=label(r['name']), value=r['value'], shap=r['shap']) for r in v['shown']],
                                                              other_features_net=v['other_net'], n_features=v['n_features'], sum_check_passed=v['sum_check'])
        sh[m_] = dict(title=t[0], subtitle=t[1], caption=t[2], view={None: 'all', 5: 'top 5', 10: 'top 10'}.get(k, str(k)), fired=fired[m_], **body, plain_words_header=PW_HEAD[m_], **({'plain_words_note': m6_note(card) or None} if m_ == 'M6' else {}), plain_words=plain_display(card, m_, detail=(pdx_ := {})), **({'pulling_down': pull_line(card) or None, 'never_seen_command_lines': pdx_.get('cmds') or None,
                     'starting_value_note': (start_line(v, card['decision']['B'], fired['B']) or None) if 'error' not in v else None} if m_ == 'B' else {}))
    out = dict(dataset_id=data['id'], mode=data['mode'], export_time_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'), host=card['host'], session=card['sid'],
               start_utc=card['start'], alert=alert, warm_up=warm, headline=hl, summary=smry, tier=('warm-up' if warm else (card['tier'] or 'no alert')), severity=card['severity'] if alert else None,
               priority=card['priority'] if alert else None, decision_strip=strip, B_calibrated=card['B_calibrated'],
               attack_version=AM.attack_version(),                            # 3b-r12: explain's label kept as "indicator"
               tactics=[dict(indicator=x['indicator'], attack_tactic=x['tactic'], attack_id=x['attack_id'], evidence=str(x['evidence']), **({} if alert else {'note': 'indicator matched (no alert)'}))
                        for x in (mt if mt is not None else card_attack(card, lines, count=False))],
               what_to_check=[dict(label=lb, text=tx) for lb, tx, _ in wtc], process_tree=dict(processes_in_session=len(P), rows_shown=len(V), tied_not_shown=cut, rows=rows),
               M6_explained_process={k: card['M6_explained'].get(k) for k in ('name', 'path', 'command', 'account', 'integrity', 'score')}, shap=sh, analyst_status=status,
               matched_activities=[dict(process=a['process'], command=a['command'], branches=list(a['branches']), tactics=line_tactics(a)) for a in lines]
               + [dict(process=None, command=None, branches=[], tactics=[t], note='matched by the session as a whole') for t in unattr_tactics(unattr)],
               what_the_models_weighed=wg, indicator_ref_sha256=_REF.get('sha'),
               prevalence=dict(benign_history=pv_[0], items=[dict(label=a, text=b) for a, b in pv_[1]]) if pv_ else None)
    return json.dumps(_js(out), indent=2, ensure_ascii=False)
# ------------------------------------------------------------------ screen
def render(data, row, back):
    ss = st.session_state; ex, card = get_card(data, row); X = L.explainer(); S = data['res']['sessions']
    warm = bool('warmup' in S and bool(S.loc[int(row), 'warmup'])); ss['last_card_warm'] = warm               # D2e.6: LIVE warm-up session
    SP = get_procs(data, row); lines, unattr = attributed(card, SP); mt = card_attack(card, lines); ss['last_attack'] = mt   # 3b-r12: v20.1 tactics
    hl = headline(card, warm, mt); wtc = what_to_check(card, mt); smry, ss['last_summary_dropped'] = None, False; ss['last_summary'] = smry; ss['last_card'] = card; ss['last_card_key'] = (data['id'], int(row)); ss['last_headline'] = hl; ss['last_wtc'] = wtc   # 3b-r11c 4: no summary line
    P = card['process_tree']; fired = card['fired']; dec = card['decision']; m = card['M6_explained']; ties = m['tied_at_top']; expl = ties[0] if ties else None
    alert = bool(card['tier']) and not warm; ss['last_card_alert'] = alert                    # D2d.1: False = a session without an alert
    alarm = bool(fired['M6']) and not warm; ss['last_card_alarm'] = alarm                      # D2e.2: alarm colours only when M6 fired
    act = {g: activity_label(r) for g, r in zip(SP.guid, SP.to_dict('records'))}
    actc = {g: activity_counts(r) for g, r in zip(SP.guid, SP.to_dict('records'))}; ss['last_activity'] = act
    c = st.columns([5.6, 1.4], vertical_alignment='center'); dl = c[1].container()
    blab = ('← Host Timeline · ' + ('All sessions' if ss.get('_tlv') == 'All sessions' else 'Alerts')) if ss.get('card_from') == 'timeline' else '← Alert Console'
    ss['last_back_label'] = blab
    with c[0]:
        with st.container(horizontal=True, vertical_alignment='center', gap=None, key='card_crumb'):   # 3b-r11c 12: breadcrumb right after the back button
            if st.button(blab, key='card_back'): back()
            st.markdown(f'<span class="crumb" style="padding-left:8px;font-family:{L.MONO};font-size:13px;color:#4B6272">/</span> <span style="font-family:{L.MONO};font-size:13px;color:#C3CFDA">'
                        f'{L.esc(card["host"])} · session {L.esc(card["sid"])}</span>', unsafe_allow_html=True)
    try: R_ = ref()                                                                # r11: static reference text, hash-checked
    except Exception as e: st.error(str(e)); st.stop()
    ss['last_matched'] = (lines, unattr); wg = weighed(card, warm); ss['last_weighed'] = wg
    bd, bg = {'HIGH': ('#4A2018', '#130E0D'), 'MEDIUM': ('#4A3A18', '#13110B')}.get(card['tier'], ('#2A3A48', '#0D141B'))
    tac = ''.join(L.chip(f'{x["attack_id"]} {x["tactic"]}'.strip(), '#C3CFDA', '#23394A', size=13, weight=400, pad='6px 12px') for x in mt)   # 3b-r12
    if not alert and tac: tac = (f'<span class="ind-noalert" style="font-family:{L.MONO};font-size:11px;color:#8FA3B5;letter-spacing:0.06em">INDICATORS MATCHED (NO ALERT)</span>{tac}')
    lab = ''
    if data['mode'] == 'REPLAY' and data.get('label') is not None:
        lv = np.asarray(data['label'])[int(row)]; lab = f'<span>REPLAY LABEL <b style="color:{L.LABCOL.get(lv, "#E6EDF3")}">{L.esc(lv)}</b></span>'
    if alert:                                                                  # r11 1: priority, severity, tier with its meaning, tactics
        tchip = L.tier_chip(card['tier'], f'CONFIDENCE {card["tier"]} · {L.TIERS.get(card["tier"], "")}'.upper(), size=13, pad='6px 12px')   # 3b-r11c 5
        pchip = L.chip(card['priority'] + ' · ' + L.PMEAN.get(card['priority'], '').upper(), L.PCOL.get(card['priority'], '#A9B8C6'), size=13, pad='6px 12px')
        head_chips = f'{pchip}{L.sev_chip(card["severity"])}{tchip}'            # 3b-r11c 5: no tactic chips (headline + About name them)
        outcome = (f'{L.tier_chip(card["tier"], size=13, pad="3px 8px")}<span style="color:#8FA3B5">× severity {L.esc(card["severity"])} →</span>{L.prio_chip(card["priority"], size=13)}')
    elif warm:                                                                                 # D2e.6: no priority, severity or decision
        head_chips = L.warm_chip(13, '6px 12px', 'WARM-UP') + tac
        outcome = L.warm_chip(13, '3px 8px', 'WARM-UP (never alerts; novelty base)')
    else:                                                                                      # D2d.1: no priority chip, no severity x priority
        head_chips = L.chip('NO ALERT', '#C3CFDA', '#3A4A58', '#121B24', size=13, pad='6px 12px') + tac
        outcome = L.chip('NO ALERT', '#C3CFDA', '#3A4A58', '#121B24', size=13, pad='3px 8px')
    mk = lambda k: f'threshold {dec[k]["threshold"]:.4f}'                      # 3b-r11c 6: the score appears once (top right of the box)
    cb = L.chip(mk('B'), '#A5F3FC', '#12303A', '#12303A', size=13, weight=500) if fired['B'] else L.chip(mk('B'), '#A9B8C6', '#1A2733', '#1A2733', size=13, weight=500)
    cm = L.chip(mk('M6'), '#FFC58A', '#2A1E10', '#2A1E10', size=13, weight=500) if fired['M6'] else L.chip(mk('M6'), '#A9B8C6', '#1A2733', '#1A2733', size=13, weight=500)
    calnote = (f' <span class="cal-note" style="font-family:{L.BODY};font-size:12px;color:#8FA3B5">(isotonic, calibrated on AInception; it can be low while B fires, because B\'s '
               f'threshold comes from the precision rule, not from a 50% probability)</span>') if (fired['B'] and card['B_calibrated'] < 0.5) else ''   # D2e.3
    ss['last_cal_note'] = bool(calnote)
    Qd = data['queue']; oq = Qd[(Qd.host.astype(str) == str(card['host'])) & (Qd.row != int(row))]               # r11: other alerts on this host (all tiers, P4 too)
    pc = oq.priority.value_counts(); ctx = (f'{len(oq)} (' + ', '.join(f'{p} × {int(pc[p])}' for p in ('P1', 'P2', 'P3', 'P4') if p in pc) + ')') if len(oq) else 'none'
    ss['last_host_context'] = ctx
    tl_href = '?' + urllib.parse.urlencode({'page': 'timeline', 'ds': ss.get('ds', 'REPLAY'), 'tl': str(card['host'])})
    half = lambda k, nm, chip_: (f'<div class="det-half" style="flex:1 1 300px;min-width:0;display:flex;flex-direction:column;gap:9px;padding:12px 14px;border-radius:8px;background:#0D141B;border:1px solid #1E2A35">'
                                 f'<div style="display:flex;justify-content:space-between;font-family:{L.MONO};font-size:12px"><span style="color:#A9B8C6">{nm}</span>{L.score(dec[k]["score"], dec[k]["threshold"], k, warm=warm, size=13)}</div>'
                                 f'<div style="position:relative;height:10px;border-radius:5px;background:#1A2733"><div style="width:{min(max(dec[k]["score"], 0), 1) * 100:.2f}%;height:10px;border-radius:5px;background:{BARCOL[k] if (fired[k] and not warm) else "#4B6272"}"></div>'
                                 f'<div style="position:absolute;left:{dec[k]["threshold"] * 100:.2f}%;top:-4px;width:2px;height:18px;background:#E6EDF3"></div></div>'
                                 f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">{chip_}'
                                 f'{L.warm_chip(11, "3px 8px", "WARM-UP: NEVER ALERTS") if warm else L.fired_chip(fired[k], k)}</div></div>')
    L.html(f'<style>.st-key-cardhead{{padding:26px;border:1px solid {bd};border-radius:12px;background:{bg};margin:4px 0 22px 0;gap:14px}}'
           f'.st-key-cardhead [data-testid="stExpander"] details{{border-color:#23394A;background:#0A1118}}'
           f'.st-key-about{{padding:22px;border:1px solid #1E2A35;border-radius:10px;background:#0D141B;margin-bottom:16px;gap:10px}}</style>')   # r11: one style block (keeps both columns top-aligned)
    with st.container(key='cardhead'):                                        # r11 1: one header panel (chips, headline, summary, meta, ONE detection row)
        L.html(f'<div id="card-chips" style="display:flex;flex-wrap:wrap;gap:10px;align-items:center">{head_chips}</div>'
               f'<h1 style="margin:14px 0 6px 0;padding:0;font-family:{L.DISP};font-size:30px;font-weight:600;line-height:1.25;color:#E6EDF3">{L.esc(hl)}</h1>'
               )                                                              # 3b-r11c 4: the PG.7 summary line is removed
        L.links(f'<div class="card-meta" style="margin-top:6px;display:flex;flex-wrap:wrap;gap:8px 22px;align-items:baseline;font-family:{L.MONO};font-size:13px;color:#A9B8C6"><span>HOST <b style="color:#E6EDF3">{L.esc(card["host"])}</b></span>'
                f'<span>ACCOUNT <b style="color:#E6EDF3">{L.esc(m["account"])}</b></span><span>START <b style="color:#E6EDF3">{L.esc(L.fmt_time(card["start"], year=True))}</b></span>'
                f'<span>PROCESSES <b style="color:#E6EDF3">{len(P)}</b></span>{lab}'
                f'<a class="host-ctx" href="{L.esc(tl_href)}" style="margin-left:auto;font-family:{L.BODY};font-size:13px;color:#5EE6F5;text-decoration:none">Other alerts on this host: {L.esc(ctx)} → Host Timeline</a></div>')
        L.html(f'<div class="det-row" style="display:flex;flex-wrap:wrap;align-items:stretch;gap:12px;padding:14px 16px;border-radius:8px;border:1px solid #23394A;background:#0A1118;font-family:{L.MONO};font-size:13px">'
               f'<span style="flex-basis:100%;font-size:11px;color:#8FA3B5;letter-spacing:0.08em">DETECTION DECISION</span>'
               f'{half("B", "B · SESSION MODEL", cb)}{half("M6", "M6 · PROCESS MODEL (session MAX)", cm)}'
               f'<div class="det-out" style="flex:0 0 auto;display:flex;align-items:center;gap:10px;padding:0 6px"><span style="color:#8FA3B5">→ {"confidence" if alert else ""}</span>{outcome}</div></div>')
        with st.expander('Technical details', expanded=False):              # r11: moved here, texts unchanged
            L.html(f'<div style="display:flex;flex-direction:column;gap:8px;font-size:12px;color:#8FA3B5">'
                   f'<span style="font-family:{L.MONO};font-size:13px;color:#A9B8C6">B CALIBRATED <b style="color:#E6EDF3">{card["B_calibrated"]:.3f}</b>{calnote}</span>'
                   f'<span class="thr-cap">B · threshold {dec["B"]["threshold"]:.4f}</span><span class="thr-cap">M6 · threshold {dec["M6"]["threshold"]:.4f}</span>'
                   f'<span>AND-M6 is a decision rule, not a model: it has no score and no SHAP of its own. Each model\'s explanation is shown separately below.</span></div>')
    # ---- r11 2: left (why this alert was raised + process tree) | 3: right (about this detection + analyst decision)
    a, b = st.columns([1.62, 1], gap='medium')
    with a:
        ents, whr = wh_rows(lines, unattr); ss['last_ma_entries'] = ents; ss['last_wh_rows'] = whr     # 3b-r11h 1a: one row per process group
        ma = wh_html(whr) if card['tactics'] else '<span class="ma-none" style="font-size:13px;color:#C3CFDA">No indicator rule matched.</span>'
        pv = prevalence(card); bn = history_note(data); ss['last_prevalence'] = (bn, pv)
        KW = 150                                                               # same label column in (b) and (c)
        kv = lambda k, v, cls='': (f'<div class="kv-row{(" " + cls) if cls else ""}" style="display:grid;grid-template-columns:{KW}px minmax(0,1fr);gap:12px;align-items:baseline">'
                                   f'<span class="kv-key" style="font-size:13px;color:#8FA3B5">{L.esc(k)}</span><div class="kv-val" style="min-width:0">{v}</div></div>')
        pl = lambda ln: f'<span class="prev-line" style="display:block;font-family:{L.MONO};font-size:13px;color:{"#8FA3B5" if ln.startswith(("+", "— ")) else "#E6EDF3"};overflow-wrap:anywhere">{L.esc(ln)}</span>'
        def cmd_prev():                                                        # 3b-r11h 2: the first rarest command line, the rest behind "+N more ..." (opened label "hide")
            toks = [str(t) for t in card['rarest_command']['tokens'] if str(t).strip()]; c = card['rarest_command']['benign_count']
            if not toks: return ''
            tail = f'— {_tail(c)}'                                             # L10 2c: the <n> wording moved to the row label (PAT_LABEL)
            rest = ''.join(pl(_cut(t)) for t in toks[1:])
            tog = (f'<details class="prev-more"><summary style="cursor:pointer;font-size:12px;color:#5EE6F5;list-style-position:inside">'
                   f'<span class="lab-more">+{len(toks) - 1} more {_count(c)}</span><span class="lab-hide">hide</span></summary>'
                   f'<div style="display:flex;flex-direction:column;gap:2px;margin-top:4px">{rest}</div></details>') if len(toks) > 1 else ''
            return pl(_cut(toks[0])) + pl(tail) + tog
        prev = ''.join(kv('Programs', ''.join(pl(ln) for ln in tx.split('\n'))) for lb, tx in pv if lb == 'RAREST PROGRAM')
        if any(lb == 'RAREST COMMAND LINE' for lb, _ in pv):
            prev += kv(PAT_LABEL, cmd_prev())                                  # L10 2c: "Rarest command-line pattern (numbers shown as <n>)" wherever the pattern is shown (was "Command lines")
        wr = weighed_rows(card); ss['last_weighed_rows'] = wr
        why = ''.join(kv(k, f'<span class="wg-val" style="font-size:13px;color:#C3CFDA;line-height:1.5">{L.esc(v)}</span>', 'wg-row') for k, v in wr)
        sec = lambda t, body, first=False, tip='': ((f'' if first else '<div class="why-div" style="height:1px;background:#1E2A35;margin:4px 0"></div>')
                                            + f'<div class="why-sec" style="display:flex;flex-direction:column;gap:10px"><span class="why-title"{f" title={chr(34)}{L.esc(tip)}{chr(34)}" if tip else ""} style="font-family:{L.MONO};font-size:12px;color:#C3CFDA;letter-spacing:0.08em;font-weight:600">{t}</span>{body}</div>')
        wtitle = 'Why This Alert Was Raised' if alert else ('Why It Never Alerts (Warm-Up)' if warm else 'Why It Did Not Alert')
        aib = __import__('llm_summary').gui_box(card, whr, mt) if (alert and ss.get('ai_summary')) else ''   # L1: the ONE guarded hook (switch OFF: '' -> no trace on the page)
        L.html(L.panel(L.h2(wtitle) + aib + '<div class="why-panel" style="display:flex;flex-direction:column;gap:12px">'       # 3b-r11f 3: three sections, thin dividers
                       + sec('WHAT HAPPENED', ma, True)
                       + sec('HOW RARE IT IS', f'<span class="prev-base" style="font-size:12px;color:#8FA3B5">prevalence in normal activity {L.esc(bn)}</span>'
                                               f'<div id="prevalence" style="display:flex;flex-direction:column;gap:8px">{prev}</div>', tip=history_def())   # L3 4a: the definition as the header tooltip
                       + sec('WHY THE MODELS FLAGGED IT', f'<div style="display:flex;flex-direction:column;gap:6px">{why}</div>') + '</div>', 'margin-bottom:16px'))
        box = st.container()
        mtc = {}
        for x in lines: mtc.setdefault(x['guid'], []).extend(x['tactics'])
        V0, cut0 = tree_subset(P, expl, ties, matched=mtc)                    # 3b-r11e: the collapsed view (selection + ancestors)
        show_all = st.toggle(f'Show all {len(P)} processes', key='tree_all') if len(V0) < len(P) else True   # nothing hidden -> no toggle, no caption
        V, cut = (P, 0) if show_all else (V0, cut0); ss['last_tree_shown'] = list(V.guid); ss['last_tree_cut'] = cut
        note = '' if len(V) == len(P) else (f'<span class="tree-note" style="font-size:12px;color:#8FA3B5">showing {len(V)} of {len(P)} processes (explained, tied and rule-matched '
                                             f'processes first, plus their parent processes; shown in start order)</span>')     # 3b-r11e
        more = ((f'<span class="tree-more" style="font-size:13px;color:#FFC58A;padding-left:32px">+{cut} more tied processes</span>' if alarm else
                 f'<span class="tree-more" style="font-size:13px;color:#8FA3B5;padding-left:32px">+{cut} more processes with the highest M6 score</span>') if cut else '')
        tline = ''                                                             # 3b-r11c 8: the tie line above the tree is removed (badges + M6 panel show it)
        fs = {str(t).lower() for t in card['rarest_program']['tokens']} if int(card['rarest_program']['benign_count']) == 0 else set()
        bdg = {}
        for x in lines: bdg.setdefault(x['guid'], []).extend(line_tactics(x))  # 3b-r12: v20.1 badges
        for g_, im in zip(P.guid, P.image):
            if imp.base(im).lower() in fs: bdg.setdefault(g_, []).append('FIRST SEEN')
        ss['last_badges'] = bdg; tsp = tree_spans(lines, P); ss['last_tree_spans'] = tsp      # 3b-r11h 1b: the TRIGGER spans, highlighted in each box
        with box: L.html(L.panel(L.h2('Process Tree', 'Sysmon EID 1 · in start order · indented by parent → child') + note + tline
                                 + f'<div style="display:flex;flex-direction:column">{tree_html(P, expl, set(ties), V, act, alarm, bdg, tsp)}</div>{more}', 'margin-bottom:8px'))
    with b:
        # 3b-r11b B: analyst decision first, then About This Detection
        hist = L.read_decisions(); hist = hist[(hist.dataset == data['id']) & (hist.host == str(card['host'])) & (hist.sid == str(card['sid']))]
        status = (hist.decision.iloc[-1] if len(hist) else 'open') if alert else ('warm-up (never alerts; no analyst decision)' if warm else 'no alert (no analyst decision)')
        if warm:
            L.html(L.panel(f'<span style="font-family:{L.MONO};font-size:11px;color:#8FA3B5;letter-spacing:0.08em">WARM-UP</span>'
                           f'<div style="font-size:13px;color:#A9B8C6;margin-top:4px">A warm-up session never alerts by design, whatever its scores: it is part of the host\'s '
                           f'novelty base. No priority, no severity and no analyst decision.</div>'))
        elif not alert:
            L.html(L.panel(f'<span style="font-family:{L.MONO};font-size:11px;color:#8FA3B5;letter-spacing:0.08em">NO ALERT</span>'
                           f'<div style="font-size:13px;color:#A9B8C6;margin-top:4px">AND-M6 did not alert on this session (B and M6 both below their thresholds), '   # L11 4b
                           f'so there is no priority and no analyst decision.</div>'))
        else:
            with st.container(key='decide'):
                L.html(f'<span style="font-family:{L.MONO};font-size:11px;color:#8FA3B5;letter-spacing:0.08em">ANALYST DECISION</span>'
                       f'<div class="dec-status" style="font-size:13px;color:#8FA3B5;margin-top:4px">Status: <b style="color:#E6EDF3">' + (L.esc(hist.decision.iloc[-1]) if len(hist) else 'open') + '</b></div>')   # 3b-r11c 10
                note = st.text_input('Note (optional)', key='dec_note', placeholder='optional note stored with the decision')
                cc = st.columns(3)
                for i, (lab_, k_) in enumerate((('Confirm', 'dec_confirm'), ('False alarm', 'dec_fa'), ('Escalate', 'dec_esc'))):
                    if cc[i].button(lab_, key=k_, width='stretch'):
                        L.add_decision(data['mode'], data['id'], card['host'], card['sid'], lab_, note); st.toast(f'{lab_} stored'); st.rerun()
                if len(hist): L.html('<div style="font-family:' + L.MONO + ';font-size:11px;color:#8FA3B5;margin-top:6px">' + '<br>'.join(
                    f'{L.esc(L.fmt_time(t, year=True))} · {L.esc(d)}' + (f' · {L.esc(n)}' if n else '') for t, d, n in zip(hist.time, hist.decision, hist.note)) + '</div>')
        if card['tactics'] or alert:                                           # r11 3a: static reference text per matched tactic
            with st.container(key='about'):
                L.html('<div class="about-head" style="padding-bottom:16px">' + L.h2('About This Detection', 'static reference · MITRE ATT&CK Enterprise v20.1') + '</div>')   # 3b-r12 4; L1 item 0: 16 px below = Streamlit's -16 px markdown margin, so the wrapped caption clears the first expander
                names = [x['tactic'] for x in mt] or ['Unclassified']                     # 3b-r12: map_tactics order
                names = [p for t in names for p in ([t] if t in R_['tactics'] else [q for q in t.split(' / ') if q in R_['tactics']] or ['Unclassified'])]   # "_unattributed": both entries
                names = list(dict.fromkeys(names)); ss['last_about'] = names
                for i_, t in enumerate(names):
                    e_ = R_['tactics'][t]
                    with st.expander(f'{t} · {e_["id"]}' if e_['id'] else t, expanded=(i_ == 0)):
                        sec = lambda h, body: (f'<div style="display:flex;flex-direction:column;gap:4px"><span style="font-family:{L.MONO};font-size:11px;color:#8FA3B5;letter-spacing:0.08em">{h}</span>{body}</div>')
                        L.html(f'<div class="about-body" style="display:flex;flex-direction:column;gap:12px;font-size:13px;color:#C3CFDA;line-height:1.55">'
                               + sec('DETECTS', f'<span>{L.esc(nw(e_["detects"]))}</span>') + sec('WHY IT MATTERS', f'<span>{L.esc(nw(e_["why"]))}</span>')
                               + (sec('ATT&amp;CK', '<ul style="margin:0;padding-left:18px">' + ''.join(f'<li>{L.esc(nw(x))}</li>' for x in e_['techniques']) + '</ul>') if e_['techniques'] else '')
                               + sec('COMMON BENIGN CAUSES', f'<span>{L.esc(nw(e_["benign"]))}</span>')
                               + sec('TRIAGE STEPS', '<ol style="margin:0;padding-left:20px">' + ''.join(f'<li>{L.esc(nw(x))}</li>' for x in e_['triage']) + '</ol>') + '</div>')
    # ---- two SHAP panels, always both, side by side (canvas bars). D2f.3: the view selector sits in each panel's header; the panels are three
    #      aligned rows (header + bars | sum line | In Plain Words) whose columns stretch, so both panels have equal height
    L.html(f'<h2 class="shap-section" style="margin:22px 0 4px 0;font-family:{L.DISP};font-size:20px;font-weight:600;color:#E6EDF3">Model Explanation (SHAP)</h2>')   # r11 4
    cap = {}; shown = {}; titles = {}; parts = {}
    with st.container(key='shapgrid'):
        R1 = st.columns(2, gap='medium')                                     # 3b-r7c: one panel per column, rows top-aligned
        for i_, m_ in enumerate(('B', 'M6')):
            with R1[i_]:
                with st.container(key=f'shapA_{m_}'):
                    with st.container(key=f'shaphd_{m_}', horizontal=True, vertical_alignment='top', gap='small'):
                        left = st.container(width='stretch')
                        with st.container(width='content', key=f'shapsel_{m_}'):
                            L.html(f'<div style="display:flex;justify-content:flex-end">{L.warm_chip(11, "3px 8px", "WARM-UP") if warm else L.fired_chip(fired[m_], m_)}</div>')
                            k = VIEWS[st.radio(f'{m_} view', list(VIEWS), horizontal=True, key=f'view_{m_}', label_visibility='collapsed')]
                    v = card[f'{m_}_view'] if k == 5 else X.view(ex, m_, 0, k); full = X.view(ex, m_, 0, None); kk, p = caption(v, full); cap[m_] = (kk, p); shown[m_] = (k, v)
                    if m_ == 'B':
                        t1 = ('B · Why the Whole Session Scored as It Did' if (alert or fired['B'] or warm) else 'B · Why It Did Not Alert')
                        t2 = (f'Session-level features over all {len(P)} processes' if len(P) != 1 else 'Session-level features over its 1 process') + ' · SHAP on B\'s positive-class probability'; extra = ''
                    else:
                        t1 = ('M6 · Why This One Process Scored as It Did' if (alert or fired['M6'] or warm) else 'M6 · Why It Did Not Alert')
                        t2 = 'The highest-scoring of the session\'s processes sets M6\'s session score'
                        name_of = dict(zip(P.guid, P.image.map(imp.base)))
                        tie = (f'<span class="tie-note" style="color:{"#FFC58A" if alarm else "#A9B8C6"};font-size:13px">{len(ties)} '
                               + ('processes tied at the top: ' if alarm else 'processes share the highest M6 score: ') + tie_names_html([name_of.get(g, g) for g in ties]) + '</span>') if len(ties) > 1 else ''   # 3b-r11c 9: repeated names collapsed (reg.exe ×3)
                        bdx = '#FF6B4A' if fired['M6'] else '#23394A'; bgx = '#160D0B' if fired['M6'] else '#0A1118'
                        extra = (f'<div style="display:grid;grid-template-columns:110px minmax(0,1fr);gap:6px 12px;padding:12px 14px;border-radius:8px;border:1px solid {bdx};background:{bgx};font-size:13px">'
                                 f'<span style="color:#8FA3B5">Process</span><span style="font-family:{L.MONO};font-weight:600">{L.esc(m["name"])}</span>'
                                 f'<span style="color:#8FA3B5">Path</span><span style="font-family:{L.MONO};overflow-wrap:anywhere">{L.esc(m["path"])}</span>'
                                 f'<span style="color:#8FA3B5">Command line</span><span style="font-family:{L.MONO};overflow-wrap:anywhere">{L.esc(m["command"])}</span>'
                                 f'<span style="color:#8FA3B5">Account</span><span style="font-family:{L.MONO}">{L.esc(m["account"])} · integrity {L.esc(m["integrity"])}</span>'
                                 f'<span style="color:#8FA3B5">Score</span><span style="font-family:{L.MONO}">{m["score"]:.6f} (the session\'s highest-scoring process)</span></div>{tie}')
                    capt = (f'From the model\'s starting value ({v["baseline"]:.3f}) to this one ({v["score"]:.3f}) · '
                            + f'top {kk} explain {p:.0%}') if (kk is not None and 'error' not in v) else ''
                    sv_ = start_line(v, dec[m_], fired[m_]) if (m_ == 'B' and 'error' not in v) else ''; ss.setdefault('last_start_line', {})[m_] = sv_   # L3 4d
                    if 'error' in v: body, sline = f'<div class="err" style="color:#FF9A85;border:1px solid #5A2020;background:#170D0E;border-radius:6px;padding:10px 12px">{L.esc(v["error"])}</div>', ''
                    else: body, sline = shap_parts(v, m_)
                    titles[m_] = (t1, t2, capt); parts[m_] = sline
                    with left: L.html(f'<div class="shap-head"><h2 style="margin:0;font-family:{L.DISP};font-size:18px;font-weight:600;color:#E6EDF3">{t1}</h2></div>')
                    # 3b-r7d: the two caption lines sit below the header row at full panel width, 14 px above the feature table
                    cap_html = (f'<div class="shap-cap" style="display:flex;flex-direction:column;gap:4px"><span class="shap-sub" style="font-size:13px;color:#A9B8C6">{t2}</span>'
                                f'<span class="shap-caption" style="font-size:13px;color:#8FA3B5">{capt}</span>'
                                + (f'<span class="shap-start" style="font-size:13px;color:#8FA3B5;line-height:1.5">{L.esc(sv_)}</span>' if sv_ else '') + '</div>')
                    L.html(f'<div class="shap-body" style="display:flex;flex-direction:column;gap:14px;padding-bottom:16px">{cap_html}{extra}{body}'
                           + (f'<div class="shap-sum" style="display:flex;flex-direction:column;gap:6px;margin-top:4px">{parts[m_]}</div>' if parts[m_] else '') + '</div>')
                    pw_, pu_, pc_ = _pl(card, m_); L.links(plain_html(pw_, m_, pu_, m6_note(card) if m_ == 'M6' else '', pc_))                 # st.html keeps the SVG icon (1.67); spare height stays below it
    ss['last_caption'] = cap
    # ---- D2d.3 "Download alert (JSON)": the card's own content, built in memory (nothing is written to disk)
    js = card_json(data, card, hl, wtc, V, P, cut, act, actc, expl, ties, shown, titles, status, alert, warm, smry, lines, unattr, wg, ss.get('last_prevalence'), mt)
    ss['last_card_json'] = js
    with dl: st.download_button('Download alert (JSON)', js, file_name=f'sieve_{data["id"]}_{card["host"]}_{card["sid"]}.json'.replace(' ', '_'),
                                mime='application/json', key='card_json', on_click='ignore', width='stretch')
