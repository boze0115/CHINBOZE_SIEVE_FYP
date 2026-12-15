"""SIEVE Stage L6 - prompt "v3.2": the evaluated v3 request (llm_v3) is sent unchanged, but only its ACTIVITY slots are used. CODE writes
everything else:
  - "Why it is suspicious" = one line per tactic, "<Tactic>: <sentence> [<sentence> ...]", from the reviewed explanation library
    gui/llm_library_v2.json (SHA-256 pinned below; approved by the student on 29 Nov 2026 before any v3.2 output existed). A facts.significance
    item maps to the library by EXACT text: its (tactic, why) equals a branch's (tactic, source_why) -> that branch; else the tactic-level
    entry whose source_why equals it; Unclassified -> llm_v3.UNCLASSIFIED_WHY; anything else -> LibraryMissing (never fuzzy).
  - the models sentence m1_v32 = fired models + each fired model's top reasons (facts.model_reasons, placeholders only) + the rarity counts.
The LLM's tactic slots and m1 are kept in the entry for audit ("tactic_llm", "m1_llm") and never displayed or assembled. Decided after the
v3 / A-B outputs were seen; reported as such."""
import re, json, hashlib, datetime as dt, os
import llm_summary as LS, llm_v3 as V3
VERSION = 'v3.2'
LIB_PATH = os.path.join(LS.GUI, 'llm_library_v2.json')
LIB_SHA256 = 'd28c968bc7c5e229e0cfaaf3b208f87f97753996ac89019c152931bfcec49e06'
R2_PHRASES = ['consistent with', 'could indicate that', 'can be seen when', 'potentially', 'is involved']
R2_RX = re.compile('|'.join(r'\b' + re.escape(p).replace(r'\ ', r'\s+') + r'\b' for p in R2_PHRASES), re.I)
REAL_HEDGE_RX = re.compile(r'\b(?:could|may|can)\b(?!\s+write\b)', re.I)           # "can write" ("folders any user can write to") is not a hedge
class LibraryMissing(Exception):
    def __init__(self, tactic): super().__init__(f'explanation library has no entry for {tactic}'); self.tactic = tactic
_LIB = {}
def library():
    """gui/llm_library_v2.json, refused unless its SHA-256 equals LIB_SHA256 (like llm_summary.significance_ref)"""
    if 'lib' not in _LIB:
        b = open(LIB_PATH, 'rb').read(); h = hashlib.sha256(b).hexdigest()
        if h != LIB_SHA256: raise RuntimeError(f'gui/llm_library_v2.json SHA-256 {h[:12]}... differs from the pinned hash {LIB_SHA256[:12]}...: refusing to use it')
        lib = json.loads(b.decode('utf-8'))
        _LIB.update(lib=lib, br={(v['tactic'], v['source_why']): k for k, v in lib['branches'].items()}, ta={(t, v['source_why']): t for t, v in lib['tactics'].items()})
    return _LIB['lib']
def lookup(item):
    """('branch', k) | ('tactic', t) | ('unclassified', None); LibraryMissing otherwise (exact text only)"""
    library(); k = (item['tactic'], item['why'])
    if item['tactic'] == 'Unclassified': return 'unclassified', None
    if k in _LIB['br']: return 'branch', _LIB['br'][k]
    if k in _LIB['ta']: return 'tactic', _LIB['ta'][k]
    raise LibraryMissing(item['tactic'])
def _upper(s): return s[:1].upper() + s[1:]
def why_lines(f):
    """[{"tactic", "text", "items": [significance indices], "sentences": [...]}] - one line per tactic in order of first appearance; each
    distinct sentence once; a grouped branch's sentence names the parts of ALL items of its group in the alert (facts order). Unclassified -> []"""
    if f['unclassified']: return []
    lib = library(); res = [(i, s, lookup(s)) for i, s in enumerate(f['significance'])]
    parts = {}
    for i, s, (kind, k) in res:
        if kind == 'branch' and 'group' in lib['branches'][k]: parts.setdefault(lib['branches'][k]['group'], []).append(lib['branches'][k]['part'])
    lines, seen = {}, set()
    for i, s, (kind, k) in res:
        if kind == 'branch':
            b = lib['branches'][k]
            sent = _upper(lib['groups'][b['group']]['template'].replace('{parts}', LS._join(list(dict.fromkeys(parts[b['group']]))))) if 'group' in b else b['why']
        else: sent = lib['tactics'][k]['why']
        ln = lines.setdefault(s['tactic'], dict(tactic=s['tactic'], items=[], sentences=[]))
        ln['items'].append(i)
        if (s['tactic'], sent) not in seen: seen.add((s['tactic'], sent)); ln['sentences'].append(sent)
    return [dict(ln, text=' '.join(ln['sentences'])) for ln in lines.values()]
def why_text(f):
    """(why_suspicious, lines): the lines joined by "\\n" as "<Tactic>: <text>"; Unclassified -> the fixed sentence"""
    if f['unclassified']: return V3.UNCLASSIFIED_WHY, []
    ls = why_lines(f); return '\n'.join(f'{l["tactic"]}: {l["text"]}' for l in ls), ls
LABEL_DISPLAY = {'number of processes in the session': 'number of processes',                       # L6b item 1: display wording used ONLY when a
                 'session duration': 'how long the activity lasted',                                  # feature label is written into the models sentence
                 'share of programs in System32': 'share of programs in the Windows system folder'}  # (no "session", no digit); the facts keep the label
def shown_label(label): return LABEL_DISPLAY.get(label, label)
def m1_v32(f):
    """the models sentence from the facts only (placeholders, never real names); feature labels through LABEL_DISPLAY (L6b)"""
    mf = [m for m in ('B', 'M6') if m in f['alert']['models_fired']]; mr = f['model_reasons']
    s = 'Flagged by ' + ' and '.join(mf) + '.'
    br = [shown_label(r) for r in (mr['B'].get('top_reasons') or []) if r] if 'B' in mf else []
    if br: s += f" B's top reason: {br[0]}." if len(br) == 1 else f" B's top reasons: {LS._join(br)}."
    if 'M6' in mf and mr['M6'].get('top_reason'):
        s += (f" M6's top reason (for {mr['M6']['process']}): " if mr['M6'].get('process') else " M6's top reason: ") + shown_label(mr['M6']['top_reason']) + '.'
    p, c = int(f['rarity']['never_seen_programs']), int(f['rarity']['never_seen_command_lines'])
    return s + ' Never seen before in normal activity: ' + f'{p} program' + ('' if p == 1 else 's') + ', ' + f'{c} command line' + ('' if c == 1 else 's') + '.'
def code_only(f): return bool(f['unclassified']) and not f['activities']
def _line_rules(f, ln):
    """V3 + V4 on one "Why" line against its own significance item(s)"""
    rs, t = [], ln['tactic']; txt = f'{t}: {ln["text"]}'; n = LS._norm(txt)
    corpus = LS._norm(' '.join(f['significance'][i]['why'] for i in ln['items']) + ' ' + t)
    if not LS._tac(t, re.I).search(txt): rs.append(f'V3 (why line): "{t}" not named')
    for name in LS.TACTICS15:
        if name != t and LS._tac(name).search(txt): rs.append(f'V3 (why line): the {t} line names another tactic "{name}"')
    for name in LS.INVENTED_TACTICS:
        if LS._tac(name, re.I).search(txt): rs.append(f'V3 (why line): the {t} line names "{name}" (not an ATT&CK v20.1 tactic)')
    if not REAL_HEDGE_RX.search(ln['text']): rs.append(f'V4 (hedging): the {t} line has no hedge (can / could / may)')
    m = LS.HARM_RX.search(n)
    if m: rs.append(f'V4 (hedging): the {t} line has a definitive harm claim "{m.group(0)}"')
    for st in LS.LEXICON_V2:
        if re.search(r'\b' + st, n) and not re.search(r'\b' + st, corpus): rs.append(f'V4 (grounding): the {t} line has impact term "{st}..." not in its own significance item(s)')
    return rs
def text_rules(f, wh, wy, lines):
    """the rules on assembled code + AI text: v2 rules 2-10 (rule 1 dropped), V3 / V4 per Why line, V5 on the models sentence, R1, R2"""
    _, r2 = LS.verify(f, json.dumps({'what_happened': wh, 'why_suspicious': wy}, ensure_ascii=False), 'v2')
    rs = [r for r in r2 if not r.startswith('rule 1 ')]
    for ln in lines: rs += _line_rules(f, ln)
    m1 = m1_v32(f)
    for m in f['alert']['models_fired']:
        if not V3.MODEL_WORD[m].search(m1): rs.append(f'V5 (models): the models sentence does not name {m}')
    for x in dict.fromkeys(re.findall(r'[A-Za-z0-9]+_[A-Za-z0-9_]+', wh + '\n' + wy)): rs.append(f'R1 (field name): "{x}" in the summary')
    for x in dict.fromkeys(m.group(0).lower() for m in R2_RX.finditer(wh + '\n' + wy)): rs.append(f'R2 (awkward phrase): "{x}" in the summary')
    return rs
def assemble_v32(f, plan, slots):
    """(what_happened, why_suspicious, lines): activity slots in facts order + m1_v32; the Why from the library"""
    wh = ' '.join([slots[s['id']].strip() for s in plan if s['kind'] == 'activity'] + [m1_v32(f)]); wy, lines = why_text(f)
    return wh, wy, lines
def verify_v32(f, text, plan=None):
    """(ok, reasons, slots or None, (what_happened, why_suspicious) or (None, None), lines, library_missing).
    V1 keys / string types for ALL slot ids (incl. tactic slots and m1); V1 lengths only for activity slots (5-35); V2 on activity slots;
    then text_rules on the assembled text. A missing library entry -> not ok ("library: ..."), the template shows the original text."""
    plan = plan if plan is not None else V3.slot_plan(f); ids = [s['id'] for s in plan]
    o = LS.parse(text)
    if o is None: return False, ['V1 (JSON): not a valid JSON object'], None, (None, None), [], []
    rs = [f'V1 (JSON): slot {i} missing' for i in ids if i not in o] + [f'V1 (JSON): extra key {k!r}' for k in o if k not in ids] + \
         [f'V1 (JSON): slot {i} is not a string' for i in ids if i in o and not isinstance(o[i], str)]
    if rs: return False, rs, None, (None, None), [], []
    slots = {i: o[i] for i in ids}
    try: wh, wy, lines = assemble_v32(f, plan, slots)
    except LibraryMissing as ex: return False, [f'library: {ex}'], slots, (None, None), [], [ex.tactic]
    for s in plan:
        if s['kind'] == 'activity':
            lo, hi = V3.WORDS_V3['activity']; n = len(slots[s['id']].split())
            if not lo <= n <= hi: rs.append(f'V1 (length): {s["id"]} has {n} words (allowed {lo}-{hi})')
            if not V3.line_slot_ok(f, s, slots[s['id']]): rs.append(f'V2 (activity): {s["id"]} (row {s["activity"]}, line {s["line"]}) names none of its row\'s processes (session row: "session")')
    rs += text_rules(f, wh, wy, lines)
    return (not rs), rs, slots, (wh, wy), lines, []
def template_v32(f):
    """(what_happened, why_suspicious, lines, missing): the activity wording of llm_summary.template + m1_v32; the Why from the library, or -
    for a missing library entry - llm_summary.template's original why (the v1 sentence). L6b item 2: a row with more than 3 processes is
    written "{P1}, {P2}, {P3} and others (N processes)" (N = the row's count, in the facts), never "and N more" (a number not in the facts)"""
    parts = []
    for a in f['activities']:
        ph_ = ' and '.join(x['phrase'] for x in a['lines'])
        if a['scope'] == 'session': parts.append(f'the session as a whole ({ph_})')
        else:
            p = a['processes'] or []; who = (', '.join(p[:3]) + ' and others' if len(p) > 3 else LS._join(p)) + (f' ({a["count"]} processes)' if (a['count'] or 0) > 1 else '')
            parts.append(f'{who} {ph_}')
    act = (_upper('; '.join(parts)) + '. ') if parts else ''
    wh = act + m1_v32(f)
    try: wy, lines = why_text(f); return wh, wy, lines, []
    except LibraryMissing as ex: return wh, LS.template(f)[1], [], [ex.tactic]
def _entry(f, wh, wy, lines, ok, rs, slots, missing, meta):
    plan = V3.slot_plan(f)
    return dict(what_happened=wh, why_suspicious=wy, why_lines=[{k: l[k] for k in ('tactic', 'text', 'items')} for l in lines], ok=ok, reasons=rs, slots=slots,
                tactic_llm={s['id']: slots[s['id']] for s in plan if s['kind'] == 'tactic'} if slots else None, m1_llm=(slots or {}).get('m1'), m1_code=m1_v32(f),
                library_sha256=LIB_SHA256, library_missing=missing, prompt_version=VERSION, **meta)
def code_entry(f):
    """Unclassified with no activity row: no model call (provider "code"); verified with the same text rules"""
    wh, (wy, lines) = m1_v32(f), why_text(f); rs = text_rules(f, wh, wy, lines)
    return _entry(f, wh, wy, lines, not rs, rs, None, [], dict(model_id=None, model_digest=None, provider='code', prompt_hash=None, latency_s=0.0, thinking_stripped=False,
                                                              fence_stripped=False, options={}, created=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')))
def entry_from_reply(f, txt, meta):
    """the v3.2 entry for one model reply (run_v32, the offline re-check and the seeding)"""
    ok, rs, slots, (wh, wy), lines, missing = verify_v32(f, txt)
    return _entry(f, wh, wy, lines, ok, rs, slots, missing, dict(meta, prompt_hash=LS.PROMPTS['v3'][1], fence_stripped=LS.parse_info(txt)[1]))
def run_v32(f, client, prompt_=None):
    """one call EXACTLY as v3 (request bytes = llm_v3.request_payload) -> (entry, raw); code_only -> the code entry, no call"""
    if code_only(f): return code_entry(f), ''
    pt = prompt_ if prompt_ is not None else LS.prompt(VERSION); plan = V3.slot_plan(f); client.last_stripped = False
    txt, mid, lat = client.generate(V3.user_message(f, plan), pt, schema=V3.schema(plan))
    return entry_from_reply(f, txt, dict(model_id=mid, model_digest=client.digest, provider=client.provider, latency_s=round(lat, 3),
                                         thinking_stripped=bool(getattr(client, 'last_stripped', False)), options=client.effective_options(),
                                         created=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))), txt
