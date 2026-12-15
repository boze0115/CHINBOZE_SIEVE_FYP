"""SIEVE Stage L9 - prompt "v4.3": the v4.2 "Why" lines (Gemini, no program names, code labels "<Tactic> (<programs>)", W1-W3 / L2-L5 / L8,
per-line fallback to the library) + NATURAL activity sentences ("{P1} deleted Volume Shadow Copies (command: {T1}).") checked per line with
role rules AC1-AC4; a failing activity line falls back to its CODE line, the summary stays usable. Reply level as v4.2, with the hedge rule
(v2 rule 8 on why_suspicious) made consistent with L2: can / could / may / might ("can write" not counted) - a v4.3 replacement of rule 8
here, llm_summary.verify unchanged. Reuses llm_v42 / llm_v4 / llm_v32 / llm_v3 (not copied). Prompt gui/llm_prompt_v43.txt pinned in
llm_summary.PROMPTS["v4.3"]."""
import re, json, datetime as dt
import llm_summary as LS, llm_v3 as V3, llm_v32 as V32, llm_v4 as V4, llm_v42 as V42
VERSION = 'v4.3'
# ------------------------------------------------------------------ AC rule constants (reported in the L9 delivery)
AC3_MIN_LETTERS = 4                      # a content word has at least 4 letters ...
AC3_STEM = 5                             # ... and is compared by its first 5 letters (deletes / deleted -> "delet")
AC3_THRESHOLD = 0.6                      # at least 60% of the phrase's content stems must occur in the sentence
AC3_STOP = frozenset(['about', 'after', 'also', 'another', 'been', 'before', 'from', 'have', 'inside', 'into', 'its', 'only', 'onto', 'other', 'over',
                      'such', 'than', 'that', 'their', 'them', 'then', 'there', 'these', 'they', 'this', 'those', 'under', 'very', 'were', 'what', 'when',
                      'where', 'which', 'while', 'will', 'with', 'within', 'without'])
WORDS_ACT = (5, 35)
SUBJ_RX = re.compile(r'^\s*(\{P\d+\})(?:\s+and\s+(\{P\d+\}))?(?=[\s,.])')
SESSION_SUBJ_RX = re.compile(r'^\s*The session as a whole\b', re.I)
CMD_RX = re.compile(r'\(command:\s*(\{T\d+\})\)')
LABEL_PH_RX = re.compile(r'\b(?:process|processes|trigger)\s+\{', re.I)
# ------------------------------------------------------------------ slot plan / request (= v4.2)
slot_plan, sent_plan, schema, label = V42.slot_plan, V42.sent_plan, V42.schema, V42.label
def user_message(f, plan=None): return V42.user_message(f, plan)
def request_payload(client, f, prompt_):
    plan = slot_plan(f); um = user_message(f, plan)
    if hasattr(client, 'body'): return json.dumps(client.body(um, prompt_, schema(plan)))
    return prompt_ + '\n' + um
# ------------------------------------------------------------------ activity lines
def stems(text):
    """content-word stems: words of >= 4 letters (letters only), minus AC3_STOP, first 5 letters, lower case"""
    return {w[:AC3_STEM] for w in re.findall(r'[a-z]+', (text or '').lower()) if len(w) >= AC3_MIN_LETTERS and w not in AC3_STOP}
def code_line(f, s):
    """the CODE activity line (fallback): "<first {P} of the row> <phrase>" + " (command: {T})" + "." (session row: "The session as a whole <phrase>.")"""
    a = f['activities'][s['activity'] - 1]; x = a['lines'][s['line'] - 1]
    subj = 'The session as a whole' if a['scope'] == 'session' else (a.get('processes') or ['{P?}'])[0]
    return f'{subj} {x["phrase"]}' + (f' (command: {x["trigger"]})' if x.get('trigger') else '') + '.'
def activity_rules(f, s, text):
    """reasons why the AI activity sentence of slot s cannot be shown (empty = accepted): AC1-AC4"""
    rs, t, sid = [], (text or '').strip(), s['id']; a = f['activities'][s['activity'] - 1]; x = a['lines'][s['line'] - 1]
    row_p = [p for p in (a.get('processes') or []) if p]; trig = x.get('trigger'); sess = a['scope'] == 'session'
    m = SUBJ_RX.match(t); ms = SESSION_SUBJ_RX.match(t); subj = []
    if sess and not ms and not (m and all(p in row_p for p in m.groups() if p)): rs.append(f'AC1 (subject): {sid} does not start with "The session as a whole"')
    elif not sess:
        if not m: rs.append(f'AC1 (subject): {sid} does not start with a process placeholder of its row')
        elif not all(p in row_p for p in m.groups() if p): rs.append(f'AC1 (subject): {sid} starts with {" and ".join(p for p in m.groups() if p)}, not (only) its row\'s processes')
        else: subj = [p for p in m.groups() if p]
    if m and all(p in row_p for p in m.groups() if p): subj = [p for p in m.groups() if p]; body = t[m.end():]
    elif ms: body = t[ms.end():]
    else: body = t
    cmds = [c for c in CMD_RX.findall(body)]; rest = CMD_RX.sub(' ', body)
    for c in cmds:
        if c != trig: rs.append(f'AC2 (placeholder): {sid} brackets {c}, not its line\'s trigger')
    for p in dict.fromkeys(LS.PH_RX.findall(rest)):
        if p == trig: rs.append(f'AC2 (placeholder): {sid} uses its trigger {p} outside "(command: {p})"')
        elif p in row_p: rs.append(f'AC2 (placeholder): {sid} uses {p} outside the opening subject')
        else: rs.append(f'AC2 (placeholder): {sid} uses {p}, not a process / trigger of its row and line')
    ph, st = stems(x['phrase']), stems(rest)
    if ph and len(ph & st) / len(ph) < AC3_THRESHOLD: rs.append(f'AC3 (action): {sid} keeps {len(ph & st)} of {len(ph)} content words of its phrase (needs {AC3_THRESHOLD:.0%})')
    others = set()
    for i, a2 in enumerate(f['activities']):
        for j, x2 in enumerate(a2['lines']):
            if (i + 1, j + 1) != (s['activity'], s['line']): others |= stems(x2['phrase'])
    sw = sorted((others - ph) & st)
    if sw: rs.append(f'AC3 (action): {sid} uses "{sw[0]}..." from another line\'s action')
    m2 = LABEL_PH_RX.search(t)
    if m2: rs.append(f'AC4 (wording): {sid} writes "{m2.group(0)[:-1].strip()}" before a placeholder')
    ss = [y for y in V4.SENT_RX.split(t) if y.strip()]
    if len(ss) != 1: rs.append(f'AC4 (sentences): {sid} has {len(ss)} sentences (allowed 1)')
    n = len(t.split())
    if not WORDS_ACT[0] <= n <= WORDS_ACT[1]: rs.append(f'AC4 (length): {sid} has {n} words (allowed {WORDS_ACT[0]}-{WORDS_ACT[1]})')
    mb = LS.BANNED_RX.search(t.lower())
    if mb: rs.append(f'AC4 (wording): {sid} banned word "{mb.group(0)}"')
    mr = V32.R2_RX.search(t)
    if mr: rs.append(f'AC4 (wording): {sid} awkward phrase "{mr.group(0).lower()}"')
    for y in dict.fromkeys(V4.FIELD_RX.findall(t)): rs.append(f'AC4 (wording): {sid} field name "{y}"')
    for k, rx in LS.RAW:
        mm = rx.search(LS.PH_RX.sub(' ', t))
        if mm: rs.append(f'AC4 (wording): {sid} raw {k} "{mm.group(0)}"')
    return rs
# ------------------------------------------------------------------ reply level (rule 8 made consistent with L2)
def reply_rules(f, wh, wy):
    """v2 rules 2-10 (rule 1 dropped; rule 8's hedge part replaced: can / could / may / might, "can write" not counted), R1, R2, V5"""
    _, r2 = LS.verify(f, json.dumps({'what_happened': wh, 'why_suspicious': wy}, ensure_ascii=False), 'v2')
    rs = [r for r in r2 if not r.startswith('rule 1 ') and not r.startswith('rule 8 (hedging): why_suspicious has no hedge')]
    if not V42.HEDGE_RX.search(wy): rs.append('rule 8 (hedging, v4.3): why_suspicious has no hedge (can / could / may / might)')
    m1 = V32.m1_v32(f)
    for m in f['alert']['models_fired']:
        if not V3.MODEL_WORD[m].search(m1): rs.append(f'V5 (models): the models sentence does not name {m}')
    for x in dict.fromkeys(V4.FIELD_RX.findall(wh + '\n' + wy)): rs.append(f'R1 (field name): "{x}" in the summary')
    for x in dict.fromkeys(m.group(0).lower() for m in V32.R2_RX.finditer(wh + '\n' + wy)): rs.append(f'R2 (awkward phrase): "{x}" in the summary')
    return rs
def assemble(f, plan, slots):
    """(what_happened, why_suspicious, activity_lines, why_lines): every activity line = the AI sentence if it passes AC1-AC4, else its CODE
    line; then m1_v32; the "Why" lines exactly as v4.2 (labels, line rules, library fallback)"""
    acts = []
    for s in plan:
        if s['kind'] != 'activity': continue
        rs = activity_rules(f, s, slots[s['id']])
        acts.append(dict(id=s['id'], activity=s['activity'], line=s['line'], text=code_line(f, s) if rs else slots[s['id']].strip(), source='code' if rs else 'ai', reasons=rs, code=code_line(f, s)))
    _, wy, lines = V42.assemble(f, plan, slots)
    wh = ' '.join([a['text'] for a in acts] + [V32.m1_v32(f)])
    return wh, wy, acts, lines
def verify_v43(f, text, plan=None):
    plan = plan if plan is not None else slot_plan(f); ids = [s['id'] for s in plan]
    none = dict(slots=None, what_happened=None, why_suspicious=None, activity_lines=[], lines=[])
    o = LS.parse(text)
    if o is None: return dict(none, ok=False, reasons=['V1 (JSON): not a valid JSON object'])
    rs = [f'V1 (JSON): slot {i} missing' for i in ids if i not in o] + [f'V1 (JSON): extra key {k!r}' for k in o if k not in ids] + \
         [f'V1 (JSON): slot {i} is not a string' for i in ids if i in o and not isinstance(o[i], str)]
    if rs: return dict(none, ok=False, reasons=rs)
    slots = {i: o[i] for i in ids}; wh, wy, acts, lines = assemble(f, plan, slots); rs = reply_rules(f, wh, wy)
    return dict(ok=not rs, reasons=rs, slots=slots, what_happened=wh, why_suspicious=wy, activity_lines=acts, lines=lines)
def template_v43(f): return V42.template_v42(f)                              # reply rejected -> template_v42 (labels on its "Why" lines)
# ------------------------------------------------------------------ entries and the call
def _entry(f, v, meta):
    ls, ac = v['lines'], v['activity_lines']
    return dict(what_happened=v['what_happened'], why_suspicious=v['why_suspicious'], why_lines=ls, activity_lines=ac, ok=v['ok'], reasons=v['reasons'], slots=v['slots'],
                m1_code=V32.m1_v32(f), why_line_count=len(ls), ai_lines=sum(l['source'] == 'ai' for l in ls), fallback_lines=sum(l['source'] == 'library' for l in ls),
                activity_line_count=len(ac), ai_activity_lines=sum(a['source'] == 'ai' for a in ac), code_activity_lines=sum(a['source'] == 'code' for a in ac),
                library_sha256=V32.LIB_SHA256, library_missing=v.get('missing', []), prompt_version=VERSION, prompt_hash=LS.PROMPTS[VERSION][1], **meta)
def code_only(f): return V32.code_only(f)
def code_entry(f): return V32.code_entry(f)
def entry_from_reply(f, txt, meta): return _entry(f, verify_v43(f, txt), dict(meta, fence_stripped=LS.parse_info(txt)[1]))
def run_v43(f, client, prompt_=None):
    """one call -> (entry, raw); code_only -> the v3.2 code entry, no call; a missing library entry -> no call (as v4 / v4.2)"""
    if code_only(f): return code_entry(f), ''
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    try: plan = slot_plan(f)
    except V32.LibraryMissing as ex:
        return _entry(f, dict(ok=False, reasons=[f'library: {ex}'], slots=None, what_happened=None, why_suspicious=None, activity_lines=[], lines=[], missing=[ex.tactic]),
                      dict(model_id=None, model_digest=None, provider=client.provider, latency_s=0.0, thinking_stripped=False, options={}, created=now, fence_stripped=False)), ''
    pt = prompt_ if prompt_ is not None else LS.prompt(VERSION); client.last_stripped = False
    txt, mid, lat = client.generate(user_message(f, plan), pt, schema=schema(plan))
    return entry_from_reply(f, txt, dict(model_id=mid, model_digest=client.digest, provider=client.provider, latency_s=round(lat, 3),
                                         thinking_stripped=bool(getattr(client, 'last_stripped', False)), options=client.effective_options(), created=now)), txt
