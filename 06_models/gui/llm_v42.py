"""SIEVE Stage L8 - prompt "v4.2": Gemini writes every "Why" sentence again, but WITHOUT program names. The program is shown by CODE in
the line label "<Tactic> (<programs>)" (the process placeholders of the line's own rows), so a role can never be stated wrongly (the v4
failure: 11/30 lines put the right program in the wrong role). Each why slot sends the reviewed library text ("explain", as v4) and the
observed phrases of its rows ("context", no placeholders); "activities" stays in the plan for code only. Line rules W1-W3 + L2-L5 + L8
(a failing line -> its library text, as v4); reply level, assembly, fallback, template, code_only, completeness as v4. Reuses llm_v4 /
llm_v32 (not copied). Prompt gui/llm_prompt_v42.txt pinned in llm_summary.PROMPTS["v4.2"]."""
import re, json, datetime as dt
import llm_summary as LS, llm_v3 as V3, llm_v32 as V32, llm_v4 as V4
VERSION = 'v4.2'
HEDGE_RX = re.compile(r'\b(?:could|may|might|can)\b(?!\s+write\b)', re.I)           # L2 (v4.2 adds "might"); "can write" is not a hedge
W3_TERMS = ['it', 'its', 'itself', 'the program', 'this program', 'that program', 'the process', 'this process', 'that process']
def _w3_rx(term): return re.compile(r'\b' + r'\s+'.join(map(re.escape, term.split())) + r'\b', re.I)
# ------------------------------------------------------------------ 1 + 2. slot plan (with context) and labels
def _context(f, s):
    """the phrases (verbatim, facts order, de-duplicated) of every line of the slot's rows whose tactics include its tactic"""
    out = []
    for n in s['activities']:
        for x in f['activities'][n - 1]['lines']:
            if s['tactic'] in V4._line_tactics(x) and x['phrase'] not in out: out.append(x['phrase'])
    return out
def slot_plan(f):
    """the v4 plan; every why slot also gets "context" (its rows' phrases for its tactic). The plan keeps "activities" for code;
    sent_plan() drops it from the why slots sent to the model."""
    return [dict(s, context=_context(f, s)) if s['kind'] == 'why' else s for s in V4.slot_plan(f)]
def sent_plan(plan):
    return [{k: s[k] for k in ('id', 'kind', 'tactic', 'explain', 'context')} if s['kind'] == 'why' else s for s in plan]
def programs(f, rows):
    """the label's program list: process placeholders of the rows (scope "process"), de-duplicated, facts order; 1-3 joined "a" / "a, b" /
    "a, b and c", more than 3: the first three + " and others"; a session-scope row adds "the session" """
    ps, sess = [], False
    for n in rows:
        a = f['activities'][n - 1]
        if a['scope'] == 'session': sess = True; continue
        for p in a.get('processes') or []:
            if p and p not in ps: ps.append(p)
    txt = (', '.join(ps[:3]) + ' and others') if len(ps) > 3 else (', '.join(ps[:2]) + ' and ' + ps[2]) if len(ps) == 3 else ', '.join(ps)
    if sess: txt = (txt + ' and the session') if txt else 'the session'
    return txt
def label(f, s):
    p = programs(f, s['activities']); return f'{s["tactic"]} ({p})' if p else s['tactic']
def user_message(f, plan=None): return V3.user_message(f, sent_plan(plan if plan is not None else slot_plan(f)))
def schema(plan): return V3.schema(plan)
def request_payload(client, f, prompt_):
    plan = slot_plan(f); um = user_message(f, plan)
    if hasattr(client, 'body'): return json.dumps(client.body(um, prompt_, schema(plan)))
    return prompt_ + '\n' + um
# ------------------------------------------------------------------ 3. line rules v4.2
def _sentences(t): return [x for x in V4.SENT_RX.split((t or '').strip()) if x.strip()]
def line_rules(f, s, text, items):
    """reasons why the AI sentence of why slot s cannot be shown (empty = accepted)"""
    rs, t = [], (text or '').strip(); n = LS._norm(t); sid = s['id']; ex = s['explain']
    ss = _sentences(t); mx = min(2, max(1, len(_sentences(ex))))
    if not 1 <= len(ss) <= mx: rs.append(f'W1 (sentences): {sid} has {len(ss)} sentences (allowed {"1" if mx == 1 else "1-2"})')
    for x in ss:
        w = len(x.split())
        if not V4.LINE_WORDS[0] <= w <= V4.LINE_WORDS[1]: rs.append(f'W1 (length): {sid} has a sentence of {w} words (allowed {V4.LINE_WORDS[0]}-{V4.LINE_WORDS[1]})')
    for p in dict.fromkeys(LS.PH_RX.findall(t)): rs.append(f'W2 (no program): {sid} uses the placeholder {p} (the program is shown by code in the label)')
    for k, rx in LS.RAW:
        m = rx.search(t)
        if m: rs.append(f'W2 (no program): {sid} raw {k} "{m.group(0)}"')
    for term in W3_TERMS:
        m = _w3_rx(term).search(t)
        if m and not _w3_rx(term).search(ex): rs.append(f'W3 (role word): {sid} uses "{m.group(0)}" (not in its explain text)')
    if not HEDGE_RX.search(t): rs.append(f'L2 (hedge): {sid} has no real hedge (can / could / may / might)')
    m = LS.HARM_RX.search(n)
    if m: rs.append(f'L3 (harm): {sid} definitive harm claim "{m.group(0)}"')
    corpus = LS._norm(' '.join(f['significance'][i]['why'] for i in items) + ' ' + ex + ' ' + s['tactic'] + ' ' + ' '.join(s.get('context') or []))
    for st in LS.LEXICON_V2:
        if re.search(r'\b' + st, n) and not re.search(r'\b' + st, corpus): rs.append(f'L4 (grounding): {sid} impact term "{st}..." not in its significance items / explain / tactic / context')
    for name in LS.TACTICS15:
        if LS._tac(name).search(t) and not LS._tac(name).search(ex): rs.append(f'L5 (tactic name): {sid} names "{name}" (the label is added by code)')
    for name in LS.INVENTED_TACTICS:
        if LS._tac(name, re.I).search(t): rs.append(f'L5 (tactic name): {sid} names "{name}" (not an ATT&CK v20.1 tactic)')
    m = LS.BANNED_RX.search(t.lower())
    if m: rs.append(f'L8 (wording): {sid} banned word "{m.group(0)}"')
    m = V32.R2_RX.search(t)
    if m: rs.append(f'L8 (wording): {sid} awkward phrase "{m.group(0).lower()}"')
    for x in dict.fromkeys(V4.FIELD_RX.findall(t)): rs.append(f'L8 (wording): {sid} field name "{x}"')
    return rs
# ------------------------------------------------------------------ assembly, verify, template
def assemble(f, plan, slots):
    """(what_happened, why_suspicious, lines): as v4, every "Why" line "<label>: <AI sentence or library text>" """
    items_by = [l['items'] for l in V32.why_lines(f)] if not f['unclassified'] else []
    wh = ' '.join([slots[s['id']].strip() for s in plan if s['kind'] == 'activity'] + [V32.m1_v32(f)]); lines = []
    for s, it in zip([s for s in plan if s['kind'] == 'why'], items_by):
        rs = line_rules(f, s, slots[s['id']], it)
        lines.append(dict(tactic=s['tactic'], label=label(f, s), text=s['explain'] if rs else slots[s['id']].strip(), source='library' if rs else 'ai', reasons=rs,
                          items=it, explain=s['explain'], context=s['context']))
    wy = V3.UNCLASSIFIED_WHY if f['unclassified'] else '\n'.join(f'{l["label"]}: {l["text"]}' for l in lines)
    return wh, wy, lines
def verify_v42(f, text, plan=None):
    """as llm_v4.verify_v4 (V1, activity V1 length + V2, reply rules on the assembled text) with the v4.2 line rules and labels"""
    plan = plan if plan is not None else slot_plan(f); ids = [s['id'] for s in plan]
    none = dict(slots=None, what_happened=None, why_suspicious=None, lines=[])
    o = LS.parse(text)
    if o is None: return dict(none, ok=False, reasons=['V1 (JSON): not a valid JSON object'])
    rs = [f'V1 (JSON): slot {i} missing' for i in ids if i not in o] + [f'V1 (JSON): extra key {k!r}' for k in o if k not in ids] + \
         [f'V1 (JSON): slot {i} is not a string' for i in ids if i in o and not isinstance(o[i], str)]
    if rs: return dict(none, ok=False, reasons=rs)
    slots = {i: o[i] for i in ids}
    for s in plan:
        if s['kind'] != 'activity': continue
        lo, hi = V3.WORDS_V3['activity']; n = len(slots[s['id']].split())
        if not lo <= n <= hi: rs.append(f'V1 (length): {s["id"]} has {n} words (allowed {lo}-{hi})')
        if not V3.line_slot_ok(f, s, slots[s['id']]): rs.append(f'V2 (activity): {s["id"]} (row {s["activity"]}, line {s["line"]}) names none of its row\'s processes (session row: "session")')
    wh, wy, lines = assemble(f, plan, slots)
    rs += V4.reply_rules(f, wh, wy)
    return dict(ok=not rs, reasons=rs, slots=slots, what_happened=wh, why_suspicious=wy, lines=lines)
def template_v42(f):
    """(what_happened, why_suspicious, lines, missing): template_v32 with the item-2 labels on its "Why" lines; a missing library entry ->
    template_v32's original v1 sentence, no lines"""
    wh, wy, lines, miss = V32.template_v32(f)
    if miss or f['unclassified']: return wh, wy, [], miss
    ws = [s for s in slot_plan(f) if s['kind'] == 'why']
    ls = [dict(tactic=s['tactic'], label=label(f, s), text=l['text'], source='library', reasons=[], items=l['items']) for s, l in zip(ws, lines)]
    return wh, '\n'.join(f'{l["label"]}: {l["text"]}' for l in ls), ls, []
# ------------------------------------------------------------------ entries and the call
def _entry(f, v, meta):
    ls = v['lines']
    return dict(what_happened=v['what_happened'], why_suspicious=v['why_suspicious'], why_lines=ls, ok=v['ok'], reasons=v['reasons'], slots=v['slots'],
                m1_code=V32.m1_v32(f), why_line_count=len(ls), ai_lines=sum(l['source'] == 'ai' for l in ls), fallback_lines=sum(l['source'] == 'library' for l in ls),
                library_sha256=V32.LIB_SHA256, library_missing=v.get('missing', []), prompt_version=VERSION, prompt_hash=LS.PROMPTS[VERSION][1], **meta)
def code_only(f): return V32.code_only(f)
def code_entry(f): return V32.code_entry(f)                                   # the v3.2 code entry, unchanged
def entry_from_reply(f, txt, meta): return _entry(f, verify_v42(f, txt), dict(meta, fence_stripped=LS.parse_info(txt)[1]))
def run_v42(f, client, prompt_=None):
    """one call -> (entry, raw text); code_only -> the v3.2 code entry and no call; a missing library entry -> no call (as v4)"""
    if code_only(f): return code_entry(f), ''
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    try: plan = slot_plan(f)
    except V32.LibraryMissing as ex:
        return _entry(f, dict(ok=False, reasons=[f'library: {ex}'], slots=None, what_happened=None, why_suspicious=None, lines=[], missing=[ex.tactic]),
                      dict(model_id=None, model_digest=None, provider=client.provider, latency_s=0.0, thinking_stripped=False, options={}, created=now, fence_stripped=False)), ''
    pt = prompt_ if prompt_ is not None else LS.prompt(VERSION); client.last_stripped = False
    txt, mid, lat = client.generate(user_message(f, plan), pt, schema=schema(plan))
    return entry_from_reply(f, txt, dict(model_id=mid, model_digest=client.digest, provider=client.provider, latency_s=round(lat, 3),
                                         thinking_stripped=bool(getattr(client, 'last_stripped', False)), options=client.effective_options(), created=now)), txt
