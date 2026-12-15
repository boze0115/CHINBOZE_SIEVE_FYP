"""SIEVE Stage L7 - prompt "v4" ("option 2"): CODE picks the reviewed library sentence for each "Why" line (as v3.2, llm_v32.why_lines);
the AI rewrites each one so that it names THIS alert's programs / triggers; every rewritten line is checked on its own (line rules L1-L8) and a
line that fails falls back to its library text, so one weak line never costs the whole summary. The activity sentences are AI-worded as in
v3; the models sentence is code (llm_v32.m1_v32); an Unclassified alert with no activity row makes no call (the v3.2 code entry, unchanged).
Prompt gui/llm_prompt_v4.txt (SHA-256 pinned in llm_summary.PROMPTS["v4"]). Decided after the v3.2 evaluation; reported as such.
L7b (design amendment before any real v4 output): L5 accepts a Title Case tactic name that occurs (same regex) in the slot's own "explain"
text - e.g. "Discovery tools" - and still rejects every other tactic name and every invented tactic (any case)."""
import re, json, datetime as dt
import llm_summary as LS, llm_v3 as V3, llm_v32 as V32
VERSION = 'v4'
FIELD_RX = re.compile(r'[A-Za-z0-9]+_[A-Za-z0-9_]+')
SENT_RX = re.compile(r'(?<=[.!?])\s+(?=[A-Z{])')
LINE_WORDS = (8, 30)
# ------------------------------------------------------------------ 1. slot plan (a pure function of the facts)
def _row_tactics(a): return {t['tactic'] if isinstance(t, dict) else t for x in a['lines'] for t in (x.get('tactics') or [])}
def _line_tactics(x): return {t['tactic'] if isinstance(t, dict) else t for t in (x.get('tactics') or [])}
def slot_plan(f):
    """activity slots a1..ak exactly as v3 (one per LINE); then one "why" slot per v3.2 "Why" line (llm_v32.why_lines, same order):
    {"id": "w<n>", "kind": "why", "tactic", "explain": the line's library text, "activities": 1-based rows with a line carrying that tactic}.
    No models slot. Raises llm_v32.LibraryMissing like llm_v32.why_lines."""
    plan = [s for s in V3.slot_plan(f) if s['kind'] == 'activity']
    if not f['unclassified']:
        for n, ln in enumerate(V32.why_lines(f)):
            rows = [i + 1 for i, a in enumerate(f['activities']) if ln['tactic'] in _row_tactics(a)]
            plan.append({'id': f'w{n + 1}', 'kind': 'why', 'tactic': ln['tactic'], 'explain': ln['text'], 'activities': rows})
    return plan
def user_message(f, plan=None): return V3.user_message(f, plan if plan is not None else slot_plan(f))      # {"facts", "slots"}, serialized like v3
def schema(plan): return V3.schema(plan)                                                                    # type / properties / required over the slot ids
def request_payload(client, f, prompt_):
    """the exact text the client puts in its request (Gemini / Ollama: the JSON body; stub: prompt + newline + user message)"""
    plan = slot_plan(f); um = user_message(f, plan)
    if hasattr(client, 'body'): return json.dumps(client.body(um, prompt_, schema(plan)))
    return prompt_ + '\n' + um
# ------------------------------------------------------------------ 3. line rules (a failing line -> its library text)
def allowed(f, s):
    """(placeholders a why line may use, session allowed?): the {P} of its rows and the {T} of their lines that carry its tactic"""
    ph, sess = set(), False
    for n in s['activities']:
        a = f['activities'][n - 1]; sess |= a['scope'] == 'session'
        ph |= {p for p in (a.get('processes') or []) if p}
        ph |= {x['trigger'] for x in a['lines'] if x.get('trigger') and s['tactic'] in _line_tactics(x)}
    return ph, sess
def line_rules(f, s, text, items):
    """reasons why the AI text of why slot s cannot be shown (empty = accepted); items = the line's facts.significance indices"""
    rs, t = [], (text or '').strip(); n = LS._norm(t); sid = s['id']
    ss = [x for x in SENT_RX.split(t) if x.strip()]
    if not 1 <= len(ss) <= 2: rs.append(f'L1 (sentences): {sid} has {len(ss)} sentences (allowed 1-2)')
    for x in ss:
        w = len(x.split())
        if not LINE_WORDS[0] <= w <= LINE_WORDS[1]: rs.append(f'L1 (length): {sid} has a sentence of {w} words (allowed {LINE_WORDS[0]}-{LINE_WORDS[1]})')
    if not V32.REAL_HEDGE_RX.search(t): rs.append(f'L2 (hedge): {sid} has no real hedge (can / could / may)')
    m = LS.HARM_RX.search(n)
    if m: rs.append(f'L3 (harm): {sid} definitive harm claim "{m.group(0)}"')
    corpus = LS._norm(' '.join(f['significance'][i]['why'] for i in items) + ' ' + s['explain'] + ' ' + s['tactic'])
    for st in LS.LEXICON_V2:
        if re.search(r'\b' + st, n) and not re.search(r'\b' + st, corpus): rs.append(f'L4 (grounding): {sid} impact term "{st}..." not in its significance items / explain text / tactic')
    for name in LS.TACTICS15:
        if LS._tac(name).search(t) and not LS._tac(name).search(s['explain']): rs.append(f'L5 (tactic name): {sid} names "{name}" (the label is added by code)')
    for name in LS.INVENTED_TACTICS:
        if LS._tac(name, re.I).search(t): rs.append(f'L5 (tactic name): {sid} names "{name}" (not an ATT&CK v20.1 tactic)')
    ok_ph, sess = allowed(f, s); used = LS.PH_RX.findall(t)
    for p in dict.fromkeys(used):
        if p not in ok_ph: rs.append(f'L6 (placeholder): {sid} uses {p}, not a process / trigger of its own rows')
    if not any(p in ok_ph for p in used) and not (sess and V3.SESSION_RX.search(t)): rs.append(f'L7 (this alert): {sid} names none of its rows\' processes / triggers')
    m = LS.BANNED_RX.search(t.lower())
    if m: rs.append(f'L8 (wording): {sid} banned word "{m.group(0)}"')
    m = V32.R2_RX.search(t)
    if m: rs.append(f'L8 (wording): {sid} awkward phrase "{m.group(0).lower()}"')
    for x in dict.fromkeys(FIELD_RX.findall(t)): rs.append(f'L8 (wording): {sid} field name "{x}"')
    return rs
# ------------------------------------------------------------------ 2 + 3. assembly and verify_v4
def assemble(f, plan, slots, items_by=None):
    """(what_happened, why_suspicious, lines): activity slots (facts order) + m1_v32; one line per why slot "<Tactic>: <text>" where <text> = the
    AI slot if it passes the line rules, else the slot's explain (library). lines = [{tactic, text, source "ai" | "library", reasons, items, explain}]"""
    items_by = items_by if items_by is not None else [l['items'] for l in V32.why_lines(f)] if not f['unclassified'] else []
    wh = ' '.join([slots[s['id']].strip() for s in plan if s['kind'] == 'activity'] + [V32.m1_v32(f)]); lines = []
    for s, it in zip([s for s in plan if s['kind'] == 'why'], items_by):
        rs = line_rules(f, s, slots[s['id']], it)
        lines.append(dict(tactic=s['tactic'], text=s['explain'] if rs else slots[s['id']].strip(), source='library' if rs else 'ai', reasons=rs, items=it, explain=s['explain']))
    wy = V3.UNCLASSIFIED_WHY if f['unclassified'] else '\n'.join(f'{l["tactic"]}: {l["text"]}' for l in lines)
    return wh, wy, lines
def reply_rules(f, wh, wy):
    """the reply-level rules on the assembled text: v2 rules 2-10 (rule 1 dropped), R1, R2, V5 on m1_v32"""
    _, r2 = LS.verify(f, json.dumps({'what_happened': wh, 'why_suspicious': wy}, ensure_ascii=False), 'v2')
    rs = [r for r in r2 if not r.startswith('rule 1 ')]
    m1 = V32.m1_v32(f)
    for m in f['alert']['models_fired']:
        if not V3.MODEL_WORD[m].search(m1): rs.append(f'V5 (models): the models sentence does not name {m}')
    for x in dict.fromkeys(FIELD_RX.findall(wh + '\n' + wy)): rs.append(f'R1 (field name): "{x}" in the summary')
    for x in dict.fromkeys(m.group(0).lower() for m in V32.R2_RX.finditer(wh + '\n' + wy)): rs.append(f'R2 (awkward phrase): "{x}" in the summary')
    return rs
def verify_v4(f, text, plan=None):
    """dict(ok, reasons, slots, what_happened, why_suspicious, lines). Reply level (fail -> template_v32): V1 JSON with exactly the slot ids,
    every value a string; activity slots V1 length 5-35 and V2; reply_rules on the text assembled WITH the line fallbacks. Line level
    (L1-L8, line_rules): a failing why line shows its library text and the reply stays usable."""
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
    rs += reply_rules(f, wh, wy)
    return dict(ok=not rs, reasons=rs, slots=slots, what_happened=wh, why_suspicious=wy, lines=lines)
# ------------------------------------------------------------------ entries and the call
def _entry(f, v, meta):
    ls = v['lines']
    return dict(what_happened=v['what_happened'], why_suspicious=v['why_suspicious'], why_lines=ls, ok=v['ok'], reasons=v['reasons'], slots=v['slots'],
                m1_code=V32.m1_v32(f), why_line_count=len(ls), ai_lines=sum(l['source'] == 'ai' for l in ls), fallback_lines=sum(l['source'] == 'library' for l in ls),
                library_sha256=V32.LIB_SHA256, library_missing=v.get('missing', []), prompt_version=VERSION, prompt_hash=LS.PROMPTS[VERSION][1], **meta)
def code_only(f): return V32.code_only(f)
def code_entry(f): return V32.code_entry(f)                                   # the v3.2 code entry, unchanged
def entry_from_reply(f, txt, meta):
    """the v4 entry for one model reply (run_v4, the evaluation, the seeding)"""
    return _entry(f, verify_v4(f, txt), dict(meta, fence_stripped=LS.parse_info(txt)[1]))
def library_missing_entry(f, ex, meta):
    """a significance item the library does not know: no slot plan can be built - no call; the GUI shows template_v32 with the library note"""
    return _entry(f, dict(ok=False, reasons=[f'library: {ex}'], slots=None, what_happened=None, why_suspicious=None, lines=[], missing=[ex.tactic]), dict(meta, fence_stripped=False))
def run_v4(f, client, prompt_=None):
    """one call -> (entry, raw text); code_only -> the v3.2 code entry and no call"""
    if code_only(f): return code_entry(f), ''
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    try: plan = slot_plan(f)
    except V32.LibraryMissing as ex:
        return library_missing_entry(f, ex, dict(model_id=None, model_digest=None, provider=client.provider, latency_s=0.0, thinking_stripped=False, options={}, created=now)), ''
    pt = prompt_ if prompt_ is not None else LS.prompt(VERSION); client.last_stripped = False
    txt, mid, lat = client.generate(user_message(f, plan), pt, schema=schema(plan))
    return entry_from_reply(f, txt, dict(model_id=mid, model_digest=client.digest, provider=client.provider, latency_s=round(lat, 3),
                                         thinking_stripped=bool(getattr(client, 'last_stripped', False)), options=client.effective_options(), created=now)), txt
