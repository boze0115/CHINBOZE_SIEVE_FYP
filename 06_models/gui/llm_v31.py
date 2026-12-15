"""SIEVE Stage L5 - prompt "v3.1" for the GUI: prompt v3 (slot filling, llm_v3.py) with the "models" sentence written by CODE.
The LLM call is EXACTLY v3 (same prompt file and hash 40a5cba8398e, same user message, same per-alert schema INCLUDING m1, so the request
bytes equal llm_v3.request_payload); the LLM's m1 is kept as "m1_llm" for audit only and is never displayed or assembled. In its place
m1_code(f) - fired models + the rarity counts, from the facts only. An Unclassified alert with NO activity row needs no model call at all:
its entry is m1_code + llm_v3.UNCLASSIFIED_WHY (provider "code"). This change was decided after the v3 blind review (Q5 readability:
22 of 23 unreadable summaries came from field names copied into m1) and is reported as such; every activity / tactic slot keeps its
evaluated behaviour."""
import re, json, datetime as dt
import llm_summary as LS, llm_v3 as V3
VERSION = 'v3.1'
FIELD_RX = re.compile(r'[A-Za-z0-9]+_[A-Za-z0-9_]+')                    # R1: an identifier with an underscore = a copied field name
def m1_code(f):
    """the models sentence from the facts only: "Flagged by B and M6. Never seen before in normal activity: 2 programs, 1 command line." """
    mf = [m for m in ('B', 'M6') if m in f['alert']['models_fired']]
    p, c = int(f['rarity']['never_seen_programs']), int(f['rarity']['never_seen_command_lines'])
    s = ('Flagged by ' + ' and '.join(mf) + '. Never seen before in normal activity: ' + f'{p} program' + ('' if p == 1 else 's') + ', '
         + f'{c} command line' + ('' if c == 1 else 's') + '.')
    assert mf and 'session' not in s.lower() and '_' not in s and '{' not in s and '}' not in s and \
        not any(LS._tac(t, re.I).search(s) for t in LS.TACTICS15 + LS.INVENTED_TACTICS), s
    return s
def code_only(f):
    """an Unclassified alert with no activity row: nothing for the LLM to word - no model call"""
    return bool(f['unclassified']) and not f['activities']
def assemble_v31(f, plan, slots):
    """llm_v3.assemble with slots["m1"] replaced by m1_code(f)"""
    return V3.assemble(f, plan, dict(slots, m1=m1_code(f)))
def verify_v31(f, text, plan=None):
    """(ok, reasons, slots or None, (what_happened, why_suspicious) or (None, None)).
    V1 keys / string types for ALL slot ids incl. m1 (a missing m1 still fails); the V1 length check is NOT applied to the discarded LLM m1;
    v2 rules 2-10 and V2-V4 on the text assembled with m1_code, V5 on m1_code (llm_v3.verify_v3 on the reply with m1 := m1_code);
    R1: the assembled text (placeholders not yet substituted) contains no identifier with an underscore."""
    plan = plan if plan is not None else V3.slot_plan(f); ids = [s['id'] for s in plan]
    o = LS.parse(text)
    if o is None: return False, ['V1 (JSON): not a valid JSON object'], None, (None, None)
    rs = [f'V1 (JSON): slot {i} missing' for i in ids if i not in o] + [f'V1 (JSON): extra key {k!r}' for k in o if k not in ids] + \
         [f'V1 (JSON): slot {i} is not a string' for i in ids if i in o and not isinstance(o[i], str)]
    if rs: return False, rs, None, (None, None)
    ok, rs, slots, (wh, wy) = V3.verify_v3(f, json.dumps(dict({i: o[i] for i in ids}, m1=m1_code(f)), ensure_ascii=False), plan)
    if wh is not None:
        for m in dict.fromkeys(FIELD_RX.findall(wh + '\n' + wy)): rs.append(f'R1 (field name): "{m}" in the summary')
    return (not rs), rs, {i: o[i] for i in ids}, (wh, wy)
def code_entry(f):
    """the entry of an Unclassified alert with no activity row (no client, no key, no cache needed)"""
    plan = V3.slot_plan(f); m = m1_code(f); ok, rs, _, (wh, wy) = verify_v31(f, json.dumps({'m1': m}), plan)
    return dict(what_happened=wh, why_suspicious=wy, ok=ok, reasons=rs, slots=None, m1_llm=None, m1_code=m, model_id=None, model_digest=None, provider='code',
                prompt_version=VERSION, prompt_hash=None, latency_s=0.0, thinking_stripped=False, fence_stripped=False, options={},
                created=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))
def entry_from_reply(f, txt, meta):
    """the v3.1 entry for one model reply (used by run_v31 and by the offline re-check / seeding on stored v3 replies); meta = model_id,
    model_digest, provider, latency_s, thinking_stripped, options, created"""
    ok, rs, slots, (wh, wy) = verify_v31(f, txt)
    return dict(what_happened=wh, why_suspicious=wy, ok=ok, reasons=rs, slots=slots, m1_llm=(slots or {}).get('m1'), m1_code=m1_code(f),
                prompt_version=VERSION, prompt_hash=LS.PROMPTS[VERSION][1], fence_stripped=LS.parse_info(txt)[1], **meta)
def run_v31(f, client, prompt_=None):
    """one call: (cache entry, raw text) like llm_v3.run_v3; Unclassified without rows -> the code entry and no call ("" as raw text)"""
    if code_only(f): return code_entry(f), ''
    pt = prompt_ if prompt_ is not None else LS.prompt(VERSION); plan = V3.slot_plan(f); client.last_stripped = False
    txt, mid, lat = client.generate(V3.user_message(f, plan), pt, schema=V3.schema(plan))
    return entry_from_reply(f, txt, dict(model_id=mid, model_digest=client.digest, provider=client.provider, latency_s=round(lat, 3),
                                         thinking_stripped=bool(getattr(client, 'last_stripped', False)), options=client.effective_options(),
                                         created=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))), txt
