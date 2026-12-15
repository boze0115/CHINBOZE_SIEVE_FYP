"""SIEVE Stage L4 - prompt v3: complete-by-construction summaries by slot filling (evaluation only in L4; the GUI stays on prompt v2).
The CODE decides what must be said - one "activity" slot per LINE of each facts.activities row (L4b), one "tactic" slot per item of facts.significance
(none when the alert is Unclassified), one "models" slot - and the LLM only words each slot. A per-alert JSON schema makes every slot
required; the code assembles the slots in the facts' order:
  what_happened  = a1 ... ak (row order, then line order), then m1 (single spaces)
  why_suspicious = t1 ... tm (single spaces), or, for an Unclassified alert, the fixed sentence UNCLASSIFIED_WHY (inserted by code).
Verifier v3 = verifier v2 rules 2-10 on the ASSEMBLED text (rule 1 lengths do not apply; rules 5 and 9 hold by construction and are kept as
checks) + V1-V5 on the slots (see verify_v3). A failed reply -> the v2 template (llm_summary.template, complete by construction). One call
per run, no retry. completeness() is the same measure for v2 and v3 outputs. Nothing here changes facts(): the slot plan is a pure function
of the facts, so the cache key stays cache_key(facts_json(f), model, prompt-v3 hash)."""
import re, json, datetime as dt
import llm_summary as LS
VERSION = 'v3'
UNCLASSIFIED_WHY = "No indicator rule matched; the alert rests on the models' scores, which can flag behaviour that no rule describes."
WORDS_V3 = {'activity': (5, 35), 'tactic': (6, 40), 'models': (4, 30)}
MODEL_WORD = {'B': re.compile(r'(?<![A-Za-z0-9])B(?![A-Za-z0-9])'), 'M6': re.compile(r'(?<![A-Za-z0-9])M6(?![A-Za-z0-9])')}
SESSION_RX = re.compile(r'\bsession\b', re.I)
# ------------------------------------------------------------------ 2. slot plan (deterministic from the facts)
def slot_plan(f):
    """ordered slots: a1..ak (L4b: one per LINE - row order, then line order within the row; "activity" = 1-based row, "line" = 1-based line in
    that row), t1..tm (one per facts.significance ITEM, its order; none when Unclassified), m1"""
    lines = [(n + 1, j + 1) for n, a in enumerate(f['activities']) for j in range(len(a['lines']))]
    plan = [{'id': f'a{i + 1}', 'kind': 'activity', 'activity': n, 'line': j} for i, (n, j) in enumerate(lines)]
    if not f['unclassified']:
        plan += [{'id': f't{i + 1}', 'kind': 'tactic', 'item': i + 1, 'tactic': s['tactic']} for i, s in enumerate(f['significance'])]
    return plan + [{'id': 'm1', 'kind': 'models'}]
def user_message(f, plan=None):
    """the v3 user message: {"facts": f, "slots": plan}, serialized like facts_json (same separators, ensure_ascii False)"""
    return json.dumps({'facts': f, 'slots': plan if plan is not None else slot_plan(f)}, ensure_ascii=False, separators=(',', ':'))
# ------------------------------------------------------------------ 3. per-alert schema
def schema(plan):
    """only type / properties / required (the features verified on the live Gemini API in L1c); every slot required"""
    return {'type': 'object', 'properties': {s['id']: {'type': 'string'} for s in plan}, 'required': [s['id'] for s in plan]}
# ------------------------------------------------------------------ 4. assembly (code, no rewording)
def assemble(f, plan, slots):
    """(what_happened, why_suspicious) from the slot texts, in the plan's (= the facts') order"""
    wh = ' '.join([slots[s['id']].strip() for s in plan if s['kind'] == 'activity'] + [slots['m1'].strip()])
    wy = UNCLASSIFIED_WHY if f['unclassified'] else ' '.join(slots[s['id']].strip() for s in plan if s['kind'] == 'tactic')
    return wh, wy
# ------------------------------------------------------------------ 5. verifier v3
def _procs(a): return [p for p in (a.get('processes') or []) if p]
def verify_v3(f, text, plan=None):
    """(ok, reasons, slots or None, (what_happened, why_suspicious) or (None, None)).
    V1 JSON: a JSON object whose keys are EXACTLY the slot ids, every value a string; words per slot: activity 5-35, tactic 6-40, models 4-30.
    v2 rules 2, 3, 4, 5, 6, 7, 8, 9, 10 on the assembled text (llm_summary.verify(..., 'v2'), its rule-1 length checks dropped).
    V2 activity (line) slot a_k names >= 1 process placeholder of ITS ROW (scope "session": the word "session").
    V3 tactic slot t_n names its own tactic (any case, whole phrase) and no OTHER ATT&CK tactic written in Title Case ("Defense Evasion" in any case).
    V4 tactic slot t_n has a hedge and no definitive-harm phrase; its impact stems are grounded in ITS OWN significance item (why + tactic).
    V5 m1 names every model in alert.models_fired ("B" / "M6" as whole words)."""
    plan = plan if plan is not None else slot_plan(f); ids = [s['id'] for s in plan]
    o = LS.parse(text)
    if o is None: return False, ['V1 (JSON): not a valid JSON object'], None, (None, None)
    rs = [f'V1 (JSON): slot {i} missing' for i in ids if i not in o] + [f'V1 (JSON): extra key {k!r}' for k in o if k not in ids] + \
         [f'V1 (JSON): slot {i} is not a string' for i in ids if i in o and not isinstance(o[i], str)]
    if rs: return False, rs, None, (None, None)
    slots = {i: o[i] for i in ids}
    for s in plan:
        lo, hi = WORDS_V3[s['kind']]; n = len(slots[s['id']].split())
        if not lo <= n <= hi: rs.append(f'V1 (length): {s["id"]} has {n} words (allowed {lo}-{hi})')
    wh, wy = assemble(f, plan, slots)
    _, r2 = LS.verify(f, json.dumps({'what_happened': wh, 'why_suspicious': wy}, ensure_ascii=False), 'v2')
    rs += [r for r in r2 if not r.startswith('rule 1 ')]
    for s in plan:
        t = slots[s['id']]
        if s['kind'] == 'activity':
            a = f['activities'][s['activity'] - 1]
            if a['scope'] == 'session':
                if not SESSION_RX.search(t): rs.append(f'V2 (activity): {s["id"]} (row {s["activity"]}, line {s["line"]}) does not say that the session as a whole did it')
            elif not any(p in t for p in _procs(a)): rs.append(f'V2 (activity): {s["id"]} (row {s["activity"]}, line {s["line"]}) names none of its row\'s processes ({", ".join(_procs(a))})')
        elif s['kind'] == 'tactic':
            own, it = s['tactic'], f['significance'][s['item'] - 1]
            if not LS._tac(own, re.I).search(t): rs.append(f'V3 (tactic): {s["id"]} does not name its tactic "{own}"')
            for name in LS.TACTICS15:
                if name != own and LS._tac(name).search(t): rs.append(f'V3 (tactic): {s["id"]} names another tactic "{name}"')
            for name in LS.INVENTED_TACTICS:
                if LS._tac(name, re.I).search(t): rs.append(f'V3 (tactic): {s["id"]} names "{name}" (not an ATT&CK v20.1 tactic)')
            n = LS._norm(t); corpus = LS._norm(it['why'] + ' ' + it['tactic'])
            if not LS.HEDGE_RX.search(n): rs.append(f'V4 (hedging): {s["id"]} has no hedge (could / may / can / consistent with / potential / possible)')
            m = LS.HARM_RX.search(n)
            if m: rs.append(f'V4 (hedging): {s["id"]} definitive harm claim "{m.group(0)}"')
            for st in LS.LEXICON_V2:
                if re.search(r'\b' + st, n) and not re.search(r'\b' + st, corpus): rs.append(f'V4 (grounding): {s["id"]} impact term "{st}..." is not in its own significance item ({s["item"]})')
        else:
            for m in f['alert']['models_fired']:
                if not MODEL_WORD[m].search(t): rs.append(f'V5 (models): m1 does not name {m}')
    return (not rs), rs, slots, (wh, wy)
def line_slot_ok(f, s, text):
    """L4b: V2 for one activity (line) slot - the text names >= 1 process placeholder of its row (session row: "session")"""
    a = f['activities'][s['activity'] - 1]
    return bool(SESSION_RX.search(text)) if a['scope'] == 'session' else any(p in text for p in _procs(a))
def line_slots(f, plan, slots):
    """(line_slots k, line_slots_ok = line slots that pass V2); no assembled slots -> 0 ok"""
    act = [s for s in plan if s['kind'] == 'activity']
    return len(act), (sum(line_slot_ok(f, s, slots[s['id']]) for s in act) if isinstance(slots, dict) and all(isinstance(slots.get(s['id']), str) for s in act) else 0)
def rules_report():
    """verifier v3, as written into the v3 evaluation summary"""
    return dict(verifier='v3', base=LS.rules_report('v2'), v2_rules_applied=['rule 2', 'rule 3', 'rule 4', 'rule 5 (by construction)', 'rule 6', 'rule 7', 'rule 8', 'rule 9 (fixed sentence)', 'rule 10'],
                words_per_slot=WORDS_V3, unclassified_why=UNCLASSIFIED_WHY,
                slot_rules=['V1 JSON: keys exactly the slot ids, every value a string, words per slot kind', 'V2 activity slot (one per LINE) names >= 1 process placeholder of its row (session row: "session")',
                            'V3 tactic slot names its own tactic (any case) and no other tactic in Title Case ("Defense Evasion" in any case)',
                            'V4 tactic slot: hedge, no definitive harm, impact stems grounded in its own significance item', 'V5 m1 names every fired model (B / M6, whole words)'])
# ------------------------------------------------------------------ 6. completeness (the same measure for v2 and v3 outputs)
def completeness(f, what_happened, why_suspicious):
    """tactics_named / tactics (distinct significance tactics, Unclassified excluded, named in any case), rows_covered / rows (activity rows
    with >= 1 of their process placeholders, or the word "session" for a session row), models_named / models_fired (B / M6 as whole words);
    complete = all three full (an empty set counts as full)"""
    t = (what_happened or '') + '\n' + (why_suspicious or '')
    tac = list(dict.fromkeys(s['tactic'] for s in f['significance'] if s['tactic'] != 'Unclassified'))
    tn = sum(bool(LS._tac(x, re.I).search(t)) for x in tac)
    rows = f['activities']; rc = sum(bool(SESSION_RX.search(t)) if a['scope'] == 'session' else any(p in t for p in _procs(a)) for a in rows)
    mf = f['alert']['models_fired']; mn = sum(bool(MODEL_WORD[m].search(t)) for m in mf)
    return dict(tactics_named=tn, tactics=len(tac), rows_covered=rc, rows=len(rows), models_named=mn, models_fired=len(mf),
                complete=tn == len(tac) and rc == len(rows) and mn == len(mf))
def words(what_happened, why_suspicious): return len((what_happened or '').split()) + len((why_suspicious or '').split())
# ------------------------------------------------------------------ one v3 call (= llm_summary.run for version "v3")
def request_payload(client, f, prompt_):
    """the exact text the client puts in its request for this alert (the injection check reads THIS): the JSON request body for clients that
    build one (Gemini / Ollama), else prompt + newline + the v3 user message (stub)"""
    plan = slot_plan(f); um = user_message(f, plan)
    if hasattr(client, 'body'): return json.dumps(client.body(um, prompt_, schema(plan)))      # = the bytes GeminiClient / OllamaClient send (json.dumps of the body)
    return prompt_ + '\n' + um
def run_v3(f, client, prompt_=None):
    """one call: (cache entry, raw text). The entry keeps the assembled two fields (None when the reply cannot be assembled), the verdict, the
    reasons and "slots": {id: text}; the same metadata as llm_summary.run"""
    pt = prompt_ if prompt_ is not None else LS.prompt(VERSION); plan = slot_plan(f); um = user_message(f, plan); client.last_stripped = False
    txt, mid, lat = client.generate(um, pt, schema=schema(plan)); ok, rs, slots, (wh, wy) = verify_v3(f, txt, plan)
    return dict(what_happened=wh, why_suspicious=wy, ok=ok, reasons=rs, slots=slots, model_id=mid, model_digest=client.digest, provider=client.provider,
                prompt_version=VERSION, prompt_hash=LS.PROMPTS[VERSION][1], latency_s=round(lat, 3), thinking_stripped=bool(getattr(client, 'last_stripped', False)),
                fence_stripped=LS.parse_info(txt)[1], options=client.effective_options(), created=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')), txt
