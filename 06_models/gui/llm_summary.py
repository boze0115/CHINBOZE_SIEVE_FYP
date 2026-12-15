"""SIEVE Stage L1 - grounded LLM summary (optional, OFF by default; display only, never used for detection, scoring or ranking).
facts(card, rows, mt) builds a sanitized facts JSON from values already on the R12 card (tactics in ATT&CK v20.1 through attack_map):
every attacker- or machine-controlled string (process names, trigger snippets, host, account) is replaced by a placeholder ({P1}..,
{T1}.., {H}, {A}); the placeholder -> text map stays in this process and is never sent. A client (Ollama on 127.0.0.1 by default;
Gemini for the evaluation comparison only; a stub in the tests) receives ONLY the prompt (gui/llm_prompt_v1.txt, SHA-256 pinned below)
and the facts JSON. verify(facts, text) applies rules 1-10 (STAGE_L1 D); a rejected output is replaced by a deterministic template.
L1b: significance per matched rule branch (gui/llm_significance_v1.json, SHA-256 pinned); thinking text without an opening tag stripped.
L2: two pinned prompts (v1, v2 = gui/llm_prompt_v2.txt); llm_config.json "prompt" picks one (default v1); each prompt version is judged by
its own verifier version (verify(f, text, version)); v1 rules unchanged.
L3: the GUI provider is set in llm_config.json ("gemini" since L3: only placeholder facts are sent; the key comes from GEMINI_API_KEY in the
GUI process, timeout 20 s, no retry, no throttle; every failure maps by class / HTTP status to a fixed "not available" text and is never
cached). "ai_default" (llm_config.json) can start the switch ON. facts() keeps its own frozen copy of the r11 feature-label wording.
Results are cached in gui/llm_cache/summaries_v1.json (SIEVE_LLM_CACHE_DIR overrides the folder) keyed by
sha256(facts JSON + model id + prompt hash). The GUI box (gui_box) is called by one guarded hook in app_card.py only when the
"AI-assisted summary" switch on the Model Card (labelled for the configured provider: "cloud LLM, placeholder facts only" or "local LLM";
URL ai=1) is ON.
L4: prompt v3 (slot filling) lives in llm_v3.py; run(..., version="v3") hands over to llm_v3.run_v3. The clients take an optional per-call
JSON schema (v3 only); without it the v1 / v2 request bodies are byte-identical to L3.
L5: the GUI runs "v3.1" (llm_v31.py) - the v3 request unchanged, the models sentence m1 written by code; an Unclassified alert with no
activity row gets a fixed code entry ("fixed" box, no AI call, no key, no cache). v3.1 cache keys use cache_tag("v3.1") = the v3 hash +
"|v3.1", so they never collide with v3; v1 / v2 / v3 keys are unchanged.
L6: "v3.2" (llm_v32.py) - the v3 request unchanged; only its activity slots are used; the models sentence (with each fired model's top
reasons) and "Why it is suspicious" (one line per tactic, from the reviewed library gui/llm_library_v2.json, SHA-256 pinned in llm_v32.py)
are written by code. cache_tag("v3.2") = the v3 hash + "|v3.2|" + the first 12 hex of the library hash; v1 / v2 / v3 / v3.1 unchanged.
L6b: the v3.2 box caption says which parts are AI-worded and which are code (box_html; other versions' captions unchanged).
L7: prompt "v4" (llm_v4.py, gui/llm_prompt_v4.txt pinned): code picks the library sentence per "Why" line, the AI adapts it to THIS alert,
each line is checked on its own and falls back to the library text; cache_tag("v4") = prompt_hash("v4") + "|" + the first 12 hex of the
library hash; the v4 box shows one bold tactic label per line and a caption saying which parts are AI-worded. v1 - v3.2 unchanged.
L7b: prompt v4 replaced before any real v4 output (57205715aa11; 9bc04bfa463d withdrawn): tactic words already in "explain" may stay.
L8: prompt "v4.2" (llm_v42.py, gui/llm_prompt_v42.txt pinned): Gemini writes each "Why" sentence WITHOUT program names; code shows the
programs in the bold line label "<Tactic> (<programs>)"; cache_tag("v4.2") = prompt_hash("v4.2") + "|" + library hash[:12]; box and
captions as v4 with "prompt v4.2". v1 - v4 unchanged.
L12: ON by default when ai_default is true, even without a key (ai_default_active no longer needs can_run). v4.3: wherever the box
was "unavailable" for an alert that needs a call (no key, any Gemini / Ollama failure), it shows the template's fixed text (code entry + library
"Why") with chip "fixed text", caption "Fixed text (AI not available) · check the evidence below" and one note "The AI service is not available
right now (<reason>), so fixed text is shown." (<reason> = the existing short reason; never the key or an error message); nothing is cached.
A facts error stays "unavailable" (no facts -> no fixed text can be built). v1 - v4.2 unchanged.
L12b: _fallback is guarded - if the template / render step raises, the old "unavailable" box with its old note is shown (never an exception).
L11b: v4.3 template after a library miss -> "Fixed text (no explanation available for this tactic) · check the evidence below".
L11: the v4.3 box reads as product text (captions "AI-assisted · Google Gemini ...", "Fixed text (...)", chip "fixed text"); display only.
L9: prompt "v4.3" (llm_v43.py, gui/llm_prompt_v43.txt pinned): the v4.2 "Why" lines + natural AI activity sentences checked per line (AC1-AC4,
code-line fallback); cache_tag("v4.3") = prompt_hash("v4.3") + "|" + library hash[:12]; box as v4.2, the verified caption counts AI lines of
both kinds. v1 - v4.2 unchanged."""
import os, re, json, time, html, socket, hashlib, threading, datetime as dt, urllib.request, urllib.parse, urllib.error
import app_lib as L, app_card as C, attack_map as AM
GUI = os.path.dirname(os.path.abspath(__file__))
PROMPTS = {'v1': ('llm_prompt_v1.txt', '0204f9f244bab7421b0a53ce5e87bdfe4bf1c62fbca0f1ae6c958ff9e5081000'),    # pinned prompt texts; any edit = a new version
           'v2': ('llm_prompt_v2.txt', 'e292e66dd8314b0ad31df0efccd0d1afe77ac144669c0d1aebf6e7c8090de951'),    # L2: the ONE revision after the v1 evaluation
           'v3': ('llm_prompt_v3.txt', '40a5cba8398e775788ce6699417bdd2859ef3650bde566b882f567f35f3d02af'),    # L4b: slot filling, one activity slot per LINE (llm_v3.py); evaluation only in L4 (e0a561d77a29 withdrawn before any output)
           'v3.1': ('llm_prompt_v3.txt', '40a5cba8398e775788ce6699417bdd2859ef3650bde566b882f567f35f3d02af'),   # L5: the SAME prompt; the models sentence is written by code (llm_v31.py)
           'v3.2': ('llm_prompt_v3.txt', '40a5cba8398e775788ce6699417bdd2859ef3650bde566b882f567f35f3d02af'),   # L6: the SAME prompt; models sentence + "Why" by code (llm_v32.py)
           'v4': ('llm_prompt_v4.txt', '57205715aa11750274e55883644c283d2513f844c34b3495f5bac665bce3eee2'),
           'v4.2': ('llm_prompt_v42.txt', '95e0c5ffe664fa721bc247e73e37be4709e95cd05e1fecec52e8f62322c3c9a6'),  # L8: Gemini writes "Why" without program names (llm_v42.py)
           'v4.3': ('llm_prompt_v43.txt', '3d25a2c81c7a39228d5455bf47bbbd157efcad7d21678f7e3e5e0bf6710f3514')}  # L9: + natural activity sentences with role checks (llm_v43.py)    # L7: the AI adapts each library "Why" line to the alert (llm_v4.py)
DEFAULT_PROMPT = 'v1'                                                         # llm_config.json without "prompt" -> v1 (v1 stays reproducible)
def __getattr__(name):
    """PROMPT_VERSION / PROMPT_SHA256 = the version configured in llm_config.json "prompt" (read on every access)"""
    if name == 'PROMPT_VERSION': return prompt_version()
    if name == 'PROMPT_SHA256': return PROMPTS[prompt_version()][1]
    raise AttributeError(name)
CONFIG_PATH = os.path.join(GUI, 'llm_config.json')
SIG_PATH = os.path.join(GUI, 'llm_significance_v1.json')                     # L1b: one "why" sentence per indicator_ref rule branch
SIG_SHA256 = 'd83328c60653254292d609e320cadd820692aba0de158b502a36dcd7a8b443e8'
def cache_path(): return os.path.join(os.environ.get('SIEVE_LLM_CACHE_DIR') or os.path.join(GUI, 'llm_cache'), 'summaries_v1.json')
SCHEMA = {'type': 'object', 'properties': {'what_happened': {'type': 'string'}, 'why_suspicious': {'type': 'string'}}, 'required': ['what_happened', 'why_suspicious']}
NOT_AVAILABLE = 'AI summary not available (local model not running)'
# ------------------------------------------------------------------ the verifier's lists (one place; reported with the results)
TACTICS15 = ['Reconnaissance', 'Resource Development', 'Initial Access', 'Execution', 'Persistence', 'Privilege Escalation', 'Stealth', 'Defense Impairment',
             'Credential Access', 'Discovery', 'Lateral Movement', 'Collection', 'Command and Control', 'Exfiltration', 'Impact']   # MITRE ATT&CK Enterprise v20.1
INVENTED_TACTICS = ['Defense Evasion']                                   # retired in ATT&CK v19: counts as an invented tactic
LEXICON = ['password', 'hash', 'credential', 'secret', 'backup', 'recover', 'restor', 'reboot', 'restart', 'logon', 'persist', 'encrypt', 'ransomware', 'wip',
           'destroy', 'spread', 'lateral', 'download', 'payload', 'privilege', 'rights', 'firewall', 'defense', 'impair', 'hide', 'disguis', 'stealth', 'archiv',
           'bundl', 'survey', 'discover', 'encod', 'hidden']              # impact-lexicon stems, matched at the START of a word (\b<stem>); L1b: + encod, hidden
LEXICON_V2 = [('hid' if s == 'hide' else s) for s in LEXICON if s != 'hidden']   # L2 verifier v2: "hide" + "hidden" -> ONE stem "hid" (32 stems)
HEDGES = ['could', 'may', 'can', 'consistent with', 'potential', 'possible']
HARM = ['has stolen', 'were stolen', 'stole', 'was exfiltrated', 'exfiltrated', 'has encrypted', 'encrypted the', 'has compromised', 'succeeded', 'gained access']
BANNED = ['malware', 'attacker', 'hacker', 'confirmed', 'anomaly', 'anomalous', 'injected', 'compromised', 'virus', 'definitely', 'certainly']
WORDS = {'what_happened': (10, 60), 'why_suspicious': (8, 50)}
PH_RX = re.compile(r'\{[^{}]*\}'); PH_OK = re.compile(r'\{(?:P\d+|T\d+|H|A)\}')
ID_RX = re.compile(r'\bT(?:A\d{4}|\d{4}(?:\.\d{3})?)\b'); NUM_RX = re.compile(r'\d+(?:\.\d+)?'); MODEL_RX = re.compile(r'\bM6\b')
NO_IND = re.compile(r'\bno\s+(?:[a-z-]+\s+){0,2}indicators?\b', re.I)
NO_RULE = re.compile(r'\bno\s+(?:indicator\s+)?rules?\b', re.I)                # L2 verifier v2: "no rule matched" also accepted
def _no_ind(t, version): return bool(NO_IND.search(t) or (version != 'v1' and NO_RULE.search(t)))
RAW = [('program', re.compile(r'\b\w+\.exe\b', re.I)), ('path', re.compile(r'\\')), ('IP address', re.compile(r'\b\d{1,3}(?:\.\d{1,3}){3}\b')), ('URL', re.compile(r'https?://', re.I))]
_w = lambda xs: re.compile(r'\b(?:' + '|'.join(re.escape(x).replace(r'\ ', r'\s+') for x in xs) + r')\b')
HEDGE_RX, HARM_RX = _w(HEDGES), _w(HARM)
BANNED_RX = re.compile(r'\b(?:malware|attackers?|hackers?|confirmed|anomal(?:y|ies|ous)|injected|compromised|virus(?:es)?|definitely|certainly)\b')
def rules_report(version='v1'):
    """the verifier's lists (of the given verifier version), as written into every evaluation summary"""
    return dict(verifier=version, tactics_v20_1=TACTICS15, invented=INVENTED_TACTICS, lexicon=LEXICON if version == 'v1' else LEXICON_V2, hedges=HEDGES, harm=HARM, banned=BANNED, words=WORDS,
                no_indicator=NO_IND.pattern if version == 'v1' else [NO_IND.pattern, NO_RULE.pattern],
                tactic_case_rule5='Title Case' if version == 'v1' else 'any case', invented_case='Title Case' if version == 'v1' else 'any case',
                raw=[(k, r.pattern) for k, r in RAW])
# ------------------------------------------------------------------ prompt, config
def prompt_version(): return config()['prompt']
def prompt(version=None):
    """the prompt text of the given (default: configured) version; refused unless its SHA-256 equals the pinned hash"""
    v = version or prompt_version(); fn, want = PROMPTS[v]
    b = open(os.path.join(GUI, fn), 'rb').read(); h = hashlib.sha256(b).hexdigest()
    if h != want: raise RuntimeError(f'gui/{fn} SHA-256 {h[:12]}... differs from the pinned {v} hash: refusing to use it')
    return b.decode('utf-8')
def prompt_hash(version=None): v = version or prompt_version(); prompt(v); return PROMPTS[v][1]
def cache_tag(version=None):
    """L5: the prompt part of the cache key - prompt_hash(v) for v1 / v2 / v3 (every existing key unchanged); v3.1 shares the v3 prompt,
    so its tag is prompt_hash("v3") + "|v3.1" (never collides with a v3 entry)"""
    v = version or prompt_version()
    if v == 'v3.2': import llm_v32; llm_v32.library(); return prompt_hash('v3') + '|v3.2|' + llm_v32.LIB_SHA256[:12]   # L6: a library change never serves a stale entry
    if v == 'v4': import llm_v32; llm_v32.library(); return prompt_hash('v4') + '|' + llm_v32.LIB_SHA256[:12]           # L7
    if v == 'v4.2': import llm_v32; llm_v32.library(); return prompt_hash('v4.2') + '|' + llm_v32.LIB_SHA256[:12]       # L8
    if v == 'v4.3': import llm_v32; llm_v32.library(); return prompt_hash('v4.3') + '|' + llm_v32.LIB_SHA256[:12]       # L9
    return prompt_hash('v3') + '|v3.1' if v == 'v3.1' else prompt_hash(v)
_SIG = {}
def significance_ref():
    """gui/llm_significance_v1.json (one sentence per rule branch), refused unless its SHA-256 equals SIG_SHA256"""
    if 'ref' not in _SIG:
        b = open(SIG_PATH, 'rb').read(); h = hashlib.sha256(b).hexdigest()
        if h != SIG_SHA256: raise RuntimeError(f'gui/llm_significance_v1.json SHA-256 {h[:12]}... differs from the pinned v1 hash: refusing to use it')
        _SIG['ref'] = json.loads(b.decode('utf-8'))
    return _SIG['ref']
def significance(rows):
    """L1b: one item per MATCHED rule branch behind the "What happened" lines (row, then line, then branch order): the branch's own sentence from
    llm_significance_v1.json (its tactic must equal attack_map.branch_tactic); a tactic with no attributed branch ("matched by the session as a
    whole") keeps the tactic-level indicator_ref why; same (tactic, why) merged; then ordered by display severity (Critical first, stable)"""
    SG = significance_ref()['branches']; R = AM.ref()['tactics']; items, seen = [], set()
    for r in rows:
        for x in C.wh_lines(r):
            for b in x['branches']:
                if b:
                    t, why = SG[b]['tactic'], SG[b]['why']
                    if t != AM.branch_tactic(b): raise RuntimeError(f'llm_significance_v1.json: branch {b} has tactic {t}, attack_map says {AM.branch_tactic(b)}')
                else: t = x['tactics'][0]; why = (R.get(t) or {}).get('why', '')
                if (t, why) in seen: continue
                seen.add((t, why)); items.append({'tactic': t, 'attack_id': AM.tactic_id(t), 'severity': AM.display_severity(t), 'why': why})
    rk = L.xp.SEV_RANK; return sorted(items, key=lambda s: -rk.get(s['severity'], 0))
CONFIG_OPTIONS = ('num_gpu',)                                                # L1b 6: the ONLY Ollama option the config may set
FIXED_OPTIONS = {'temperature': 0, 'seed': 42, 'num_ctx': 4096}              # fixed in code, never overridden
def config():
    """provider, model and the whitelisted options (absent key -> not sent); any other option in the file is ignored"""
    c = json.load(open(CONFIG_PATH, encoding='utf-8')); o = c.get('options') if isinstance(c.get('options'), dict) else {}
    p = str(c.get('prompt', DEFAULT_PROMPT))
    if p not in PROMPTS: raise ValueError(f'gui/llm_config.json: unknown prompt version {p!r} (known: {", ".join(PROMPTS)})')
    return dict(provider=str(c.get('provider', 'ollama')), model=str(c.get('model', 'qwen3:4b')), options={k: o[k] for k in CONFIG_OPTIONS if k in o}, prompt=p,
                ai_default=c.get('ai_default') is True)
def can_run(cfg=None):
    """L3 3: the configured provider can run in this GUI process (Ollama: yes - reachability is checked per card; Gemini: GEMINI_API_KEY set)"""
    cfg = cfg or config(); return cfg['provider'] == 'ollama' or (cfg['provider'] == 'gemini' and bool(os.environ.get('GEMINI_API_KEY')))
def ai_default_active():
    """L3 3 / L12: ai_default true -> the switch starts ON when the URL has no "ai" key (L12: even if the provider cannot run - v4.3 then shows
    fixed text); any config error -> False"""
    try: cfg = config(); return bool(cfg['ai_default'])
    except Exception: return False
# ------------------------------------------------------------------ B. facts (system-generated only) + placeholders
def _facts_label(name):
    """L3 6b: a FROZEN copy of the r11 display label (app_card.label / short_label as of L2): the facts keep this wording after the L3 display
    change ("benign history" -> "normal activity"), so facts_json - and with it the evaluation keys and the cache - stays byte-identical"""
    return re.sub(r'\s*\([^()]*\)$', '', str(name).replace('normal activity', 'benign history'))
def _labels(view, n):
    return [_facts_label(r['name']) for r in view.get('shown', []) if r['shap'] > 0][:n] if 'error' not in view else []    # = app_card.weighed_rows' selection
class _PH:
    def __init__(self): self.map = {}; self.inv = {}; self.n = {'P': 0, 'T': 0}
    def get(self, kind, text):
        text = '' if text is None else str(text)
        if (kind, text) in self.inv: return self.inv[(kind, text)]
        if kind in ('H', 'A'): k = '{' + kind + '}'
        else: self.n[kind] += 1; k = '{' + kind + str(self.n[kind]) + '}'
        self.inv[(kind, text)] = k; self.map[k] = text; return k
def facts(card, rows, mt):
    """(facts dict, placeholder -> real text). card = explain.evidence card; rows = app_card.wh_rows(...)[1] (the "What happened" rows); mt = app_card.card_attack(...)"""
    ph = _PH(); dec = card['decision']; f_ = card['fired']; R = AM.ref()
    host = ph.get('H', card['host']); acct = ph.get('A', card['M6_explained'].get('account'))
    acts = []
    for r in rows:
        names = [ph.get('P', n) for n in r['names']]
        lines = []
        for x in C.wh_lines(r):
            trig = [ph.get('T', t) for t, _ in (x['trigger'] or [])]
            lines.append(dict(tactics=[dict(tactic=t, attack_id=AM.tactic_id(t)) for t in x['tactics']], phrase=x['phrase'], trigger=(trig[0] if len(trig) == 1 else (trig or None))))
        acts.append(dict(processes=names or None, count=int(r['n']) if r['kind'] != 'session' else None, scope='session' if r['kind'] == 'session' else 'process', lines=lines))
    m6p = ph.get('P', card['M6_explained']['name'])
    nev = lambda k: len([t for t in card[k]['tokens'] if str(t).strip()]) if int(card[k]['benign_count']) == 0 else 0
    names = [x['tactic'] for x in mt]; rk = L.xp.SEV_RANK
    sig = significance(rows)                                               # L1b: per matched rule branch (was the tactic-level why)
    if not names: sig = [{'tactic': 'Unclassified', 'attack_id': '', 'severity': 'Unclassified', 'why': R['tactics']['Unclassified']['why']}]
    tier = card['tier'] or ''
    f = dict(alert=dict(priority=card['priority'] or None, severity=card['severity'], confidence_tier=tier or None, tier_meaning=L.TIERS.get(tier) or None, host=host, account=acct,
                        models_fired=[m for m in ('B', 'M6') if f_[m]],
                        models={m: dict(score=f'{float(dec[m]["score"]):.3f}', threshold=f'{float(dec[m]["threshold"]):.4f}', fired=bool(f_[m])) for m in ('B', 'M6')}),
             activities=acts,
             rarity=dict(never_seen_programs=nev('rarest_program'), never_seen_command_lines=nev('rarest_command')),
             model_reasons=dict(B=dict(fired=bool(f_['B']), top_reasons=_labels(card['B_view'], 2) if f_['B'] else []),
                                M6=dict(fired=bool(f_['M6']), process=m6p, top_reason=((_labels(card['M6_view'], 1) or [None])[0] if f_['M6'] else None))),
             unclassified=not names, significance=sig)
    assert_no_leak(f, ph.map)
    return f, dict(ph.map)
def facts_json(f): return json.dumps(f, ensure_ascii=False, separators=(',', ':'))
def _strings(o):
    if isinstance(o, dict): return [s for k, v in o.items() for s in [str(k)] + _strings(v)]
    if isinstance(o, list): return [s for v in o for s in _strings(v)]
    return [o] if isinstance(o, str) else []
def assert_no_leak(f, pmap):
    """the facts contain none of the real process names, triggers, host or account strings: checked on the serialized JSON and on every decoded
    string value (JSON escapes backslashes), as whole tokens (a host "dc" is not found inside another word)"""
    txt = facts_json(f) + '\n' + '\n'.join(_strings(f))
    bad = [k for k, v in pmap.items() if v.strip() and re.search(r'(?<![\w])' + re.escape(v.strip()) + r'(?![\w])', txt)]
    if bad: raise ValueError(f'facts not sanitized: real text of {", ".join(bad)} found in the facts JSON')
def render(text, pmap, escape=True):
    """placeholders -> real text in ONE pass (a real name that looks like a placeholder is never substituted again); HTML-escaped by default"""
    return PH_RX.sub(lambda m: (html.escape(pmap[m.group(0)]) if escape else pmap[m.group(0)]) if m.group(0) in pmap else m.group(0), html.escape(text) if escape else text)
# ------------------------------------------------------------------ D. verifier
def strip_think_info(t):
    """(text, stripped?): a reply that starts with "{" is never touched (a "</think>" inside a JSON string value stays); otherwise every
    <think>...</think> pair is removed and, L1b item 5, everything up to and including the LAST lone "</think>" (reasoning printed without an
    opening tag, seen with Ollama 0.40.17 / qwen3:4b --think=false); then trimmed"""
    s = (t or '').strip()
    if s.startswith('{'): return s, False
    u = re.sub(r'<think>.*?</think>', '', s, flags=re.S)
    if '</think>' in u: u = u[u.rindex('</think>') + len('</think>'):]
    u = u.strip(); return u, u != s
def strip_think(t): return strip_think_info(t)[0]
def _norm(t):
    t = PH_RX.sub(' ', t); t = re.sub(r'\blog[\s-]+on\b', 'logon', t, flags=re.I); t = re.sub(r'defence', 'defense', t, flags=re.I); return t.lower()
def _tac(name, flags=0): return re.compile(r'(?<![A-Za-z])' + re.escape(name).replace(r'\ ', r'\s+') + r'(?![A-Za-z])', flags)
def _nums(t, ph=PH_RX): return set(NUM_RX.findall(MODEL_RX.sub(' ', ID_RX.sub(' ', ph.sub(' ', t)))))
def _scalars(o):
    if isinstance(o, dict): return [str(k) for k in o] + [s for v in o.values() for s in _scalars(v)]
    if isinstance(o, list): return [s for v in o for s in _scalars(v)]
    return [] if (o is None or isinstance(o, bool)) else [str(o)]
def facts_numbers(f):
    """every number in the facts' keys and values (as formatted there), placeholders / ATT&CK IDs / the model name M6 removed"""
    return _nums('\n'.join(_scalars(f)), PH_OK)
FENCE = re.compile(r'\A```[A-Za-z0-9_+-]*[ \t]*\n?(.*?)\s*```\Z', re.S)
def unfence(t):
    """L1c item 2: (text, fence stripped?) - ONE Markdown code fence wrapping the whole reply (```json ... ``` or ``` ... ```) is removed;
    nothing else is cleaned (text before or after a fence stays, so such a reply is still rule 1)"""
    m = FENCE.match((t or '').strip()); return (m.group(1).strip(), True) if m else (t, False)
def parse_info(text):
    """(JSON object or None, fence stripped?) after the item-5 think stripping"""
    t, fenced = unfence(strip_think(text))
    try: o = json.loads(t)
    except Exception: return None, fenced
    return (o if isinstance(o, dict) else None), fenced
def parse(text): return parse_info(text)[0]
def verify(f, text, version='v1'):
    """(ok, reasons): STAGE_L1 D rules 1-10; rules 1-6 on the original text, 7-10 on the normalised copy.
    version 'v1' = the L1 rules, unchanged; 'v2' (L2) differs ONLY in: rule 5 accepts a tactic name in any letter case; the invented "Defense
    Evasion" is detected in any case (rule 4); the no-indicator phrase also accepts "no (indicator) rule(s)" (rules 5, 9); lexicon "hide" +
    "hidden" -> "hid"; the rule-5 message lists each tactic once"""
    v2 = version != 'v1'; LEX = LEXICON_V2 if v2 else LEXICON
    rs = []; o = parse(text)
    if o is None: return False, ['rule 1 (JSON): not a valid JSON object']
    for k, (lo, hi) in WORDS.items():
        v = o.get(k)
        if not isinstance(v, str): rs.append(f'rule 1 (JSON): field {k} missing or not a string')
        elif not lo <= len(v.split()) <= hi: rs.append(f'rule 1 (length): {k} has {len(v.split())} words (allowed {lo}-{hi})')
    if rs and any('missing' in r for r in rs): return False, rs
    wh, wy = o['what_happened'], o['why_suspicious']; both = wh + '\n' + wy; fj = facts_json(f)
    valid = set(PH_OK.findall(fj))
    for t in PH_RX.findall(both):
        if t not in valid: rs.append(f'rule 2 (placeholder): {t} is not a placeholder of these facts')
    if '{' in PH_RX.sub('', both) or '}' in PH_RX.sub('', both): rs.append('rule 2 (placeholder): a brace outside a placeholder')
    fid = set(ID_RX.findall(fj))
    for i in ID_RX.findall(PH_RX.sub(' ', both)):
        if i not in fid: rs.append(f'rule 3 (ATT&CK ID): {i} is not in the facts')
    fn = facts_numbers(f)
    for n in sorted(_nums(both)):
        if n not in fn: rs.append(f'rule 3 (number): {n} is not in the facts')
    ft = {s['tactic'] for s in f['significance'] if s['tactic'] != 'Unclassified'}
    for name in TACTICS15 + INVENTED_TACTICS:
        if _tac(name, re.I if (v2 and name in INVENTED_TACTICS) else 0).search(both):
            if name not in TACTICS15: rs.append(f'rule 4 (tactic): "{name}" is not an ATT&CK v20.1 tactic')
            elif name not in ft: rs.append(f'rule 4 (tactic): "{name}" is not a tactic of this alert')
    if f['unclassified']:
        if not _no_ind(both, version): rs.append('rule 5 (max severity): an Unclassified alert must say that no indicator rule matched')
    else:
        top = f['significance'][0]['severity']; need = [s['tactic'] for s in f['significance'] if s['severity'] == top]
        if v2: need = list(dict.fromkeys(need))                                 # v2: each tactic once in the message
        if not any(_tac(t, re.I if v2 else 0).search(both) for t in need): rs.append(f'rule 5 (max severity): none of the {top} tactics ({", ".join(need)}) is named')
    for k, rx in RAW:
        m = rx.search(PH_RX.sub(' ', both))
        if m: rs.append(f'rule 6 (raw {k}): "{m.group(0)}" outside a placeholder')
    yn, hn = _norm(wy), _norm(wh); corpus = _norm(' '.join([s['why'] for s in f['significance']] + [s['tactic'] for s in f['significance']]))
    stems = [s for s in LEX if re.search(r'\b' + s, yn)]
    for s in stems:
        if not re.search(r'\b' + s, corpus): rs.append(f'rule 7 (grounding): impact term "{s}..." is not in this alert\'s significance texts')
    if not HEDGE_RX.search(yn): rs.append('rule 8 (hedging): why_suspicious has no hedge (could / may / can / consistent with / potential / possible)')
    m = HARM_RX.search(yn)
    if m: rs.append(f'rule 8 (hedging): definitive harm claim "{m.group(0)}"')
    if f['unclassified']:
        if not _no_ind(yn, version): rs.append('rule 9 (Unclassified): why_suspicious does not say that no indicator rule matched')
        if stems: rs.append(f'rule 9 (Unclassified): impact term "{stems[0]}..." on an Unclassified alert')
    m = BANNED_RX.search(hn + '\n' + yn)
    if m: rs.append(f'rule 10 (banned word): "{m.group(0)}"')
    return (not rs), rs
# ------------------------------------------------------------------ fallback template (fixed wording from the same facts)
def _join(xs): return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]
def template(f):
    """(what_happened, why_suspicious) with placeholders: the activities in order + who flagged it; why = the first sentence of the first significance item"""
    parts = []
    for a in f['activities']:
        ph_ = ' and '.join(x['phrase'] for x in a['lines'])
        if a['scope'] == 'session': parts.append(f'the session as a whole ({ph_})')
        else:
            p = a['processes'] or []; who = _join(p[:3]) + (f' and {len(p) - 3} more' if len(p) > 3 else '') + (f' ({a["count"]} processes)' if (a['count'] or 0) > 1 else '')
            parts.append(f'{who} {ph_}')
    fired = f['alert']['models_fired']; by = 'B and M6' if len(fired) == 2 else (fired[0] if fired else 'no model')
    wh = (('; '.join(parts)[0].upper() + '; '.join(parts)[1:] + '. ') if parts else 'No indicator rule matched. ') + f'Flagged by {by}.'
    w = f['significance'][0]['why']; m = re.match(r'(.+?[.!?])(\s|$)', w); return wh, (m.group(1) if m else w)
# ------------------------------------------------------------------ A. clients
class LLMClient:
    provider = 'base'; model = ''; digest = None; last_stripped = False
    def effective_options(self): return {}
    def generate(self, facts_json_, prompt_, schema=None):
        """-> (text, model_id, latency_s); sends ONLY the prompt and the sanitized facts JSON (v3: the {"facts", "slots"} user message);
        schema = the per-alert response schema (v3), None = the fixed two-field SCHEMA (v1 / v2)"""
        raise NotImplementedError
_NOPROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))          # 127.0.0.1 never goes through a proxy
class OllamaClient(LLMClient):
    provider = 'ollama'
    def __init__(self, model='qwen3:4b', base='http://127.0.0.1:11434', timeout=60, opener=None, options=None):
        u = urllib.parse.urlparse(base)
        if u.hostname != '127.0.0.1' or u.scheme != 'http': raise ValueError('OllamaClient: only http://127.0.0.1 is allowed')
        self.model, self.base, self.timeout, self._op = model, base.rstrip('/'), timeout, (opener or _NOPROXY); self.digest = None
        self.options = dict(FIXED_OPTIONS); self.options.update({k: (options or {})[k] for k in CONFIG_OPTIONS if k in (options or {})})   # L1b 6: whitelist only
    def effective_options(self): return dict(self.options)
    def _call(self, path, body=None, timeout=None):
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode('utf-8'), method='GET' if body is None else 'POST',
                                     headers={} if body is None else {'Content-Type': 'application/json'})
        with self._op.open(req, timeout=timeout or self.timeout) as r: return json.loads(r.read().decode('utf-8'))
    def tags(self, timeout=None): return self._call('/api/tags', timeout=timeout).get('models', [])
    def reachable(self, timeout=2):
        try: self._digest(timeout); return True
        except Exception: return False
    def _digest(self, timeout=None):
        for m in self.tags(timeout):
            if self.model in (m.get('name'), m.get('model')) or m.get('name') == self.model + ':latest': self.digest = m.get('digest'); break
        return self.digest
    def body(self, facts_json_, prompt_, schema=None):
        return {'model': self.model, 'messages': [{'role': 'system', 'content': prompt_}, {'role': 'user', 'content': facts_json_}], 'stream': False, 'think': False,
                'format': SCHEMA if schema is None else schema, 'options': dict(self.options)}       # L4: per-alert schema for v3 only
    def generate(self, facts_json_, prompt_, schema=None):
        if self.digest is None: self._digest()                                   # recorded with every result
        t0 = time.monotonic(); r = self._call('/api/chat', self.body(facts_json_, prompt_, schema)); lat = time.monotonic() - t0
        txt, self.last_stripped = strip_think_info((r.get('message') or {}).get('content', ''))    # message.thinking is ignored
        return txt, str(r.get('model') or self.model), lat
SAFE_KEY_LINE = '''$s = Read-Host "Paste Gemini key" -AsSecureString; $env:GEMINI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s)); Remove-Variable s'''   # L1c: never type the key itself (PSReadLine saves typed lines to ConsoleHost_history.txt)
class GeminiError(RuntimeError):
    """L3: status = the HTTP status (int) or None; the GUI maps by class and status only, never by the message text"""
    def __init__(self, msg='', status=None): super().__init__(msg); self.status = status
class GeminiFatal(GeminiError): pass                                          # HTTP 400 / 401 / 403: stop the evaluation run
class GeminiDailyQuota(GeminiError): pass                                     # HTTP 429 naming a per-day quota: stop, resume the next day
class GeminiKeyMissing(GeminiError): pass                                     # L3: GEMINI_API_KEY not set
class GeminiTimeout(GeminiError): pass                                        # L3: timeout while connecting or reading the reply
class GeminiUnreachable(GeminiError): pass                                    # L3: no network / DNS (URLError that is not a timeout)
PER_DAY = re.compile(r'per\s*day', re.I)
class GeminiClient(LLMClient):
    """the evaluation client (llm_eval: throttle + retries) and, since L3, the GUI's summary client (timeout 20 s, retries=0, no throttle); the key is
    read from GEMINI_API_KEY, sent only as the x-goog-api-key header and never shown, logged, cached or written anywhere"""
    provider = 'gemini'; URL = 'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    def __init__(self, model, rpm=8, retries=6, timeout=60, opener=None, sleep=time.sleep, clock=time.monotonic):
        if not model: raise ValueError('GeminiClient: the model name (--cloud-model) is required')
        k = os.environ.get('GEMINI_API_KEY', '')
        if not k: raise GeminiKeyMissing('GEMINI_API_KEY is not set in the environment. Set it without saving it to the PowerShell history: ' + SAFE_KEY_LINE)
        self.model, self.rpm, self.retries, self.timeout = model, float(rpm), int(retries), timeout
        self._k = k; self._op = opener or urllib.request.build_opener(); self._sleep, self._clock = sleep, clock; self._last = None; self.digest = None; self.n_requests = 0
    def __repr__(self): return f'GeminiClient(model={self.model!r}, rpm={self.rpm})'
    def effective_options(self): return {'temperature': 0}
    def _scrub(self, s): return str(s).replace(self._k, '***') if self._k else str(s)
    def body(self, facts_json_, prompt_, schema=None):
        return {'systemInstruction': {'parts': [{'text': prompt_}]}, 'contents': [{'role': 'user', 'parts': [{'text': facts_json_}]}],
                'generationConfig': {'temperature': 0, 'responseMimeType': 'application/json', 'responseJsonSchema': SCHEMA if schema is None else schema}}   # L1c: format verified on the live API (22 Nov 2026); L4: per-alert schema for v3 only
    def _throttle(self):
        gap = 60.0 / self.rpm if self.rpm > 0 else 0
        if self._last is not None and self._clock() - self._last < gap: self._sleep(gap - (self._clock() - self._last))
        self._last = self._clock()
    def generate(self, facts_json_, prompt_, schema=None):
        data = json.dumps(self.body(facts_json_, prompt_, schema)).encode('utf-8'); url = self.URL.format(model=urllib.parse.quote(self.model, safe='-._'))
        for i in range(self.retries + 1):
            self._throttle(); req = urllib.request.Request(url, data=data, method='POST', headers={'x-goog-api-key': self._k, 'Content-Type': 'application/json'})
            t0 = time.monotonic(); self.n_requests += 1
            try:
                with self._op.open(req, timeout=self.timeout) as r: o = json.loads(r.read().decode('utf-8'))
            except urllib.error.HTTPError as e:
                b = ''
                try: b = e.read().decode('utf-8', 'replace')
                except Exception: pass
                msg = self._scrub(f'HTTP {e.code} from the Gemini API: {b[:2000]}')
                if e.code == 429 and PER_DAY.search(b): raise GeminiDailyQuota(msg, status=429) from None   # L1b: per-day quota -> stop (no retry)
                if e.code == 429 and i < self.retries:                                                 # per-minute 429: retried
                    ra = e.headers.get('Retry-After') if e.headers else None
                    self._sleep(float(ra) if (ra and str(ra).replace('.', '', 1).isdigit()) else min(60.0, 5.0 * 2 ** i)); continue
                if e.code in (400, 401, 403): raise GeminiFatal(msg, status=e.code) from None
                raise GeminiError(msg, status=e.code) from None
            except urllib.error.URLError as e:
                if isinstance(e.reason, (TimeoutError, socket.timeout)): raise GeminiTimeout(self._scrub(f'Gemini API timeout: {e.reason}')) from None
                raise GeminiUnreachable(self._scrub(f'Gemini API not reachable: {e.reason}')) from None
            except (TimeoutError, socket.timeout) as e:                                                # L3: a read timeout no longer escapes unwrapped
                raise GeminiTimeout(self._scrub(f'Gemini API read timeout: {e}')) from None
            lat = time.monotonic() - t0
            try: txt = ''.join(p.get('text', '') for p in o['candidates'][0]['content']['parts'])
            except Exception: raise GeminiError(self._scrub(f'unexpected Gemini reply: {json.dumps(o)[:2000]}')) from None
            txt, self.last_stripped = strip_think_info(txt); return txt, str(o.get('modelVersion') or self.model), lat
        raise GeminiError('HTTP 429 from the Gemini API after all retries', status=429)
class StubClient(LLMClient):
    """tests: scripted outputs (a list used in order and then repeated, or a function of (facts_json, prompt)); every sent payload is recorded"""
    provider = 'stub'
    def __init__(self, script, model='stub-1'): self.script, self.model, self.calls, self.digest, self.schemas = script, model, [], 'sha256:stub', []
    def generate(self, facts_json_, prompt_, schema=None):
        self.calls.append((prompt_, facts_json_)); self.schemas.append(schema); s = self.script
        t = s(facts_json_, prompt_) if callable(s) else s[(len(self.calls) - 1) % len(s)]
        t, self.last_stripped = strip_think_info(t); return t, self.model, 0.001
# ------------------------------------------------------------------ E. cache
_LOCK = threading.Lock()
def cache_key(fj, model_id, ph): return hashlib.sha256((fj + model_id + ph).encode('utf-8')).hexdigest()
def _load():
    p = cache_path()
    try: return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else {}
    except Exception: return {}
def cache_get(key):
    with _LOCK: return _load().get(key)
def cache_put(key, e):
    with _LOCK:
        p = cache_path(); os.makedirs(os.path.dirname(p), exist_ok=True); d = _load(); d[key] = e
        tmp = p + '.tmp'; json.dump(d, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1); os.replace(tmp, p)
def run(f, client, prompt_=None, version=None):
    """one call: (cache entry, raw text). The entry keeps the two fields with placeholders, the verdict and the reasons.
    version = the prompt version (default: configured); its own verifier version judges the output"""
    v = version or prompt_version()
    if v == 'v3': import llm_v3; return llm_v3.run_v3(f, client, prompt_)    # L4: slot filling (its own user message, schema, verifier, assembly)
    if v == 'v3.1': import llm_v31; return llm_v31.run_v31(f, client, prompt_)  # L5: v3 request; the models sentence by code
    if v == 'v3.2': import llm_v32; return llm_v32.run_v32(f, client, prompt_)  # L6: v3 request; models sentence + "Why" by code (library)
    if v == 'v4': import llm_v4; return llm_v4.run_v4(f, client, prompt_)      # L7: the AI adapts each library "Why" line (line fallbacks)
    if v == 'v4.2': import llm_v42; return llm_v42.run_v42(f, client, prompt_)  # L8: Gemini writes "Why" without program names; code labels
    if v == 'v4.3': import llm_v43; return llm_v43.run_v43(f, client, prompt_)  # L9: + natural activity sentences with role checks
    fj = facts_json(f); pt = prompt_ if prompt_ is not None else prompt(v); client.last_stripped = False
    txt, mid, lat = client.generate(fj, pt); ok, rs = verify(f, txt, v); o = parse(txt) or {}
    return dict(what_happened=o.get('what_happened') if isinstance(o.get('what_happened'), str) else None,
                why_suspicious=o.get('why_suspicious') if isinstance(o.get('why_suspicious'), str) else None, ok=ok, reasons=rs, model_id=mid, model_digest=client.digest,
                provider=client.provider, prompt_version=v, prompt_hash=PROMPTS[v][1], latency_s=round(lat, 3), thinking_stripped=bool(getattr(client, 'last_stripped', False)), fence_stripped=parse_info(txt)[1], options=client.effective_options(), created=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')), txt
def summarize(f, pmap, client, use_cache=True, version=None):
    """cache first; on a miss one provider call, verified and stored. -> (entry, cache hit?)"""
    v = version or prompt_version(); key = cache_key(facts_json(f), client.model, cache_tag(v))
    e = cache_get(key) if use_cache else None
    if e is not None: return e, True
    e, _ = run(f, client, version=v)
    if use_cache: cache_put(key, e)
    return e, False
# ------------------------------------------------------------------ F. the GUI box (only reached when the switch is ON)
GUI_TIMEOUT = 20
def gui_client(cfg):
    """the GUI's client: provider "ollama" -> the local Ollama server; provider "gemini" -> GeminiClient ONLY if GEMINI_API_KEY is set in this
    process (timeout 20 s, retries=0, no throttle - the 8-per-minute throttle and the retry loop are for llm_eval only); None otherwise"""
    if cfg['provider'] == 'ollama': return OllamaClient(cfg['model'], options=cfg.get('options'))
    if cfg['provider'] == 'gemini' and os.environ.get('GEMINI_API_KEY'): return GeminiClient(cfg['model'], rpm=0, retries=0, timeout=GUI_TIMEOUT)
    return None
NA_CLOUD = {'key': 'cloud key not set', 'busy': 'cloud model busy - try again later', 'quota': 'cloud daily quota reached - try tomorrow',
            'net': 'cloud model not reachable - check the network'}
def cloud_unavailable(ex):
    """L3 1b: the "not available" text for a failed Gemini call - by exception CLASS and HTTP STATUS only (the message, which can hold the
    response body, is never parsed or shown)"""
    if isinstance(ex, GeminiKeyMissing): r = NA_CLOUD['key']
    elif isinstance(ex, GeminiDailyQuota): r = NA_CLOUD['quota']
    elif isinstance(ex, GeminiFatal): r = f'cloud request rejected: HTTP {ex.status} - check the key and the model name'
    elif isinstance(ex, (GeminiTimeout, TimeoutError, socket.timeout)): r = NA_CLOUD['busy']
    elif isinstance(ex, GeminiError) and ex.status in (429, 500, 503, 504): r = NA_CLOUD['busy']
    elif isinstance(ex, GeminiUnreachable): r = NA_CLOUD['net']
    elif isinstance(ex, urllib.error.URLError): r = NA_CLOUD['busy'] if isinstance(ex.reason, (TimeoutError, socket.timeout)) else NA_CLOUD['net']
    else: r = f'cloud model error: {type(ex).__name__}'
    return f'AI summary not available ({r})'
def _box(inner, cap):
    return (f'<div class="ai-box" style="display:flex;flex-direction:column;gap:8px;padding:14px 16px;margin:4px 0 14px 0;border:1px solid #2A3F55;border-radius:8px;background:#0A1118">'
            f'{inner}<span class="ai-cap" style="font-family:{L.MONO};font-size:11px;color:#8FA3B5">{L.esc(cap)}</span></div>')
def _head(chip):
    return (f'<div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap"><span class="ai-title" style="font-family:{L.MONO};font-size:12px;'
            f'color:#C3CFDA;letter-spacing:0.04em;font-weight:600">AI-assisted summary</span>{chip}</div>')
FIXED_CHIP = 'fixed text - no rule matched, no AI call'
def box_html(state, cfg, wh=None, wy=None, note='', ai_lines=None):
    """state: 'verified' | 'template' | 'unavailable' | 'fixed' (L5, v3.1: Unclassified, no activity row - code text, no AI call) | 'fallback'
    (L12, v4.3 only: the AI could not be used - the template's fixed text, note = the reason); wh / wy already
    rendered (HTML-escaped)"""
    cap = f'{cfg["provider"]} · {cfg["model"]} · prompt {cfg.get("prompt", DEFAULT_PROMPT)} · verify against the evidence below'
    if cfg.get('prompt') == 'v3.2':                                            # L6b item 3: say which parts are AI-worded and which are code
        cap = (f'{cfg["provider"]} · {cfg["model"]} · prompt v3.2 · ' + ('code text (no AI call)' if state == 'fixed' else
               "AI-worded: the activity sentences; code: the models sentence and 'Why' (reviewed library)") + ' · verify against the evidence below')
    if cfg.get('prompt') in ('v4', 'v4.2'):                                    # L7 item 6 (L8: the same captions for v4.2): ai_lines = (AI lines, why lines)
        a, n = ai_lines or (0, 0); p_ = f'{cfg["provider"]} · {cfg["model"]} · prompt {cfg["prompt"]} · '; end = ' · verify against the evidence below'
        if state == 'fixed': cap = p_ + 'code text (no AI call)' + end
        elif state == 'template': cap = p_ + 'code text (AI wording rejected)' + end
        elif state == 'unavailable': cap = p_ + 'verify against the evidence below'
        elif n == 0: cap = p_ + "AI-worded: the activity sentences; code: the models sentence and 'Why'" + end          # Unclassified with rows: no why line
        elif a == n: cap = p_ + "AI-worded: the activity sentences and the 'Why' lines; code: the models sentence" + end
        else: cap = p_ + f"AI-worded: the activity sentences and {a} of {n} 'Why' lines; code: the models sentence and the other lines (reviewed library)" + end
    if cfg.get('prompt') == 'v4.3':                                            # L11 item 2: product wording (v4.3 only; the stored entry and its reasons unchanged)
        who = 'Google Gemini' if cfg['provider'] == 'gemini' else f'{cfg["model"]} (local)'
        if state == 'fixed': cap = 'Fixed text (no rule matched, no AI used) · check the evidence below'
        elif state == 'template': cap = ('Fixed text (no explanation available for this tactic) · check the evidence below' if str(note).startswith('explanation library has no entry')
                                         else 'Fixed text (the AI text failed a check) · check the evidence below')   # L11b 2: the library-miss template
        elif state == 'unavailable': cap = f'AI-assisted · {who}'
        elif state == 'fallback': cap = 'Fixed text (AI not available) · check the evidence below'   # L12 item 3
        else: cap = f'AI-assisted · {who} · checked against the evidence below'      # also when some lines came from code / the library
        if state == 'template' and str(note).startswith('AI wording rejected by the verifier'): note = 'The AI text failed an automatic check, so fixed text is shown.'
    if state == 'unavailable':
        return _box(_head('') + f'<span class="ai-na" style="font-size:13px;color:#A9B8C6">{L.esc(note or NOT_AVAILABLE)}</span>', cap)
    v43 = cfg.get('prompt') == 'v4.3'
    chip = (L.chip('verified', '#7DD3A8', '#1E3A2F', '#0B1A15', size=11, weight=600, pad='2px 8px') if state == 'verified' else
            L.chip('fixed text' if v43 else FIXED_CHIP, '#9FB4C7', '#24323F', '#0E151C', size=11, weight=600, pad='2px 8px') if state in ('fixed', 'fallback') else
            L.chip('fixed text' if v43 else 'template (verifier rejected the AI wording)', '#F5C76B', '#45361A', '#13100A', size=11, weight=600, pad='2px 8px'))   # L11: v4.3 chips
    row = lambda k, v, c: (f'<div class="ai-line" style="display:grid;grid-template-columns:150px minmax(0,1fr);gap:12px;align-items:baseline">'
                           f'<span class="ai-key" style="font-size:13px;color:#8FA3B5">{k}</span><span class="{c}" style="font-size:13px;color:#E6EDF3;line-height:1.5">{v}</span></div>')
    nt = f'<span class="ai-note" style="font-size:12px;color:#F5C76B">{L.esc(note)}</span>' if note else ''
    return _box(_head(f'<span class="ai-status" data-state="{state}">{chip}</span>') + row('What happened', wh, 'ai-what') + row('Why it is suspicious', wy, 'ai-why') + nt, cap)
def why_html(f, pmap, wy=None):
    """L6 (v3.2): "Why it is suspicious" as ONE line per tactic, the tactic label in bold - built by code from the structured lines of the
    facts (the label is the facts' tactic, never parsed from AI text); everything HTML-escaped. No lines (Unclassified, or the original v1
    sentence after a missing library entry) -> the escaped sentence wy"""
    import llm_v32
    try: wy_, lines = llm_v32.why_text(f)
    except llm_v32.LibraryMissing: lines = []
    if not lines: return render(wy if wy is not None else wy_, pmap)
    return ''.join(f'<span class="ai-why-line" style="display:block"><b class="ai-tac" style="color:#C3CFDA;font-weight:600">{html.escape(l["tactic"])}:</b> {render(l["text"], pmap)}</span>' for l in lines)
def why_html_v42(ls, pmap):
    """L8 (v4.2): one line per "Why" line, the code label "<Tactic> (<programs>)" in bold (placeholders rendered to real names), then the
    sentence (AI or library); all escaped"""
    return ''.join(f'<span class="ai-why-line" data-source="{html.escape(l["source"])}" style="display:block"><b class="ai-tac" style="color:#C3CFDA;font-weight:600">{render(l["label"], pmap)}:</b> {render(l["text"], pmap)}</span>' for l in ls)
def why_html_v4(e, pmap):
    """L7 (v4): one line per "Why" line of the entry, the tactic label (from the slot plan) in bold, the text (AI or library) rendered; all escaped"""
    ls = e.get('why_lines') or []
    if not ls: return render(e['why_suspicious'], pmap)
    return ''.join(f'<span class="ai-why-line" data-source="{html.escape(l["source"])}" style="display:block"><b class="ai-tac" style="color:#C3CFDA;font-weight:600">{html.escape(l["tactic"])}:</b> {render(l["text"], pmap)}</span>' for l in ls)
FALLBACK_NOTE = 'The AI service is not available right now ({}), so fixed text is shown.'       # L12 item 3
def _na_reason(t):
    """L12: the short reason inside \"AI summary not available (<reason>)\" (the existing texts: class / status based, never the key or a message)"""
    m = re.fullmatch(r'AI summary not available \((.*)\)', str(t or NOT_AVAILABLE)); return m.group(1) if m else 'not available'
def _fallback(f, pmap, cfg, t_, ss):
    """L12 item 3 (v4.3): the AI cannot be used for an alert that needs a call -> the template's fixed text (llm_v42.template_v42: the v3.2 code
    entry + the library \"Why\"), chip \"fixed text\", one note with the short reason; nothing is cached (the next view tries again)"""
    try:                                                                       # L12b: if building the fallback itself fails -> the old 'unavailable' box
        import llm_v42
        wh, wy, ls_, miss = llm_v42.template_v42(f)
        out = box_html('fallback', cfg, render(wh, pmap), why_html_v42(ls_, pmap) if ls_ else render(wy, pmap), note=FALLBACK_NOTE.format(_na_reason(t_)))
    except Exception as ex:
        ss['last_ai'].update(fallback_error=type(ex).__name__); return box_html('unavailable', cfg, note=t_)   # state stays 'unavailable' (set by the caller)
    ss['last_ai'].update(state='fallback', fallback_reason=_na_reason(t_)); return out
def gui_box(card, rows, mt):
    """the "AI-assisted summary" box at the top of "Why This Alert Was Raised" (cache first; then the configured provider: Ollama only if
    reachable; Gemini only with GEMINI_API_KEY set, no reachability check - the call is attempted and its outcome mapped; errors are never cached)"""
    import streamlit as st
    ss = st.session_state; cfg = config(); ss['last_ai'] = dict(state=None, cfg=cfg)
    try: f, pmap = facts(card, rows, mt)
    except Exception as e:
        ss['last_ai'].update(state='unavailable', error=str(e)); return box_html('unavailable', cfg, note=f'AI summary not available ({e})')
    ss['last_ai'].update(facts=f, pmap=pmap)
    if cfg['prompt'] == 'v3.1':                                                # L5: Unclassified, no activity row -> fixed code text (no cache, no client, no key)
        import llm_v31
        if llm_v31.code_only(f):
            e = llm_v31.code_entry(f); ss['last_ai'].update(entry=e, hit=False, state='fixed')
            return box_html('fixed', cfg, render(e['what_happened'], pmap), render(e['why_suspicious'], pmap))
    v32 = cfg['prompt'] in ('v3.2', 'v4', 'v4.2', 'v4.3')                      # L7: v4 shares the v3.2 code entry, template and library note (L8: v4.2, L9: v4.3 too)
    if v32:                                                                    # L6: the same rule as v3.1, with the v3.2 code entry
        import llm_v32
        if llm_v32.code_only(f):
            e = llm_v32.code_entry(f); ss['last_ai'].update(entry=e, hit=False, state='fixed')
            return box_html('fixed', cfg, render(e['what_happened'], pmap), why_html(f, pmap, e['why_suspicious']))
    try:
        key = cache_key(facts_json(f), cfg['model'], cache_tag(cfg['prompt'])); e = cache_get(key); hit = e is not None
        if e is None and cfg['provider'] == 'gemini':
            cl = gui_client(cfg)
            if cl is None:
                t_ = f'AI summary not available ({NA_CLOUD["key"]})'; ss['last_ai'].update(state='unavailable', hit=False, reason=t_)
                return _fallback(f, pmap, cfg, t_, ss) if cfg['prompt'] == 'v4.3' else box_html('unavailable', cfg, note=t_)   # L12: v4.3 -> fixed text
            try:
                with st.spinner(f'Asking the cloud model ({cfg["model"]}) ...'): e, _ = run(f, cl, version=cfg['prompt'])
            except Exception as ex:                                            # nothing cached: the next view tries again
                t_ = cloud_unavailable(ex); ss['last_ai'].update(state='unavailable', hit=False, reason=t_, error=type(ex).__name__)
                return _fallback(f, pmap, cfg, t_, ss) if cfg['prompt'] == 'v4.3' else box_html('unavailable', cfg, note=t_)   # L12: v4.3 -> fixed text
            cache_put(key, e)
        elif e is None:
            cl = gui_client(cfg)
            if cl is None or not cl.reachable():
                ss['last_ai'].update(state='unavailable', hit=False)
                return _fallback(f, pmap, cfg, NOT_AVAILABLE, ss) if cfg['prompt'] == 'v4.3' else box_html('unavailable', cfg)   # L12: v4.3 -> fixed text
            with st.spinner(f'Asking the local model ({cfg["model"]}) for a summary ...'): e, _ = run(f, cl, version=cfg['prompt'])
            cache_put(key, e)
    except Exception as ex:
        t_ = cloud_unavailable(ex) if cfg['provider'] == 'gemini' else f'AI summary not available (local model error: {type(ex).__name__})'
        ss['last_ai'].update(state='unavailable', error=type(ex).__name__)
        return _fallback(f, pmap, cfg, t_, ss) if cfg['prompt'] == 'v4.3' else box_html('unavailable', cfg, note=t_)   # L12: v4.3 -> fixed text
    ss['last_ai'].update(entry=e, hit=hit)
    if v32:                                                                    # L6: rejected -> template_v32; a missing library entry -> the original v1 sentence
        if cfg['prompt'] in ('v4.2', 'v4.3'):                                  # L8: labels "<Tactic> (<programs>)" by code, also on the template (L9: v4.3 too)
            import llm_v42
            ai_ = (e.get('ai_lines', 0), e.get('why_line_count', 0)) + ((e.get('ai_activity_lines', 0), e.get('activity_line_count', 0)) if cfg['prompt'] == 'v4.3' else ())
            if e.get('ok') and e.get('why_lines'):
                ss['last_ai']['state'] = 'verified'
                return box_html('verified', cfg, render(e['what_happened'], pmap), why_html_v42(e['why_lines'], pmap), ai_lines=ai_)
            if e.get('ok'):
                ss['last_ai']['state'] = 'verified'
                return box_html('verified', cfg, render(e['what_happened'], pmap), render(e['why_suspicious'], pmap), ai_lines=(0, 0) + ai_[2:])
            wh, wy, ls_, miss = llm_v42.template_v42(f); ss['last_ai']['state'] = 'template'
            nt = f'explanation library has no entry for {miss[0]} - original text shown' if miss else f'AI wording rejected by the verifier: {(e.get("reasons") or ["no reason recorded"])[0]}'
            return box_html('template', cfg, render(wh, pmap), why_html_v42(ls_, pmap) if ls_ else render(wy, pmap), note=nt)
        if e.get('ok') and cfg['prompt'] == 'v4':                              # L7: label from the plan, text from the entry
            ss['last_ai']['state'] = 'verified'
            return box_html('verified', cfg, render(e['what_happened'], pmap), why_html_v4(e, pmap), ai_lines=(e.get('ai_lines', 0), e.get('why_line_count', 0)))
        if e.get('ok'):
            ss['last_ai']['state'] = 'verified'; return box_html('verified', cfg, render(e['what_happened'], pmap), why_html(f, pmap, e['why_suspicious']))
        wh, wy, _, miss = llm_v32.template_v32(f); ss['last_ai']['state'] = 'template'
        nt = f'explanation library has no entry for {miss[0]} - original text shown' if miss else f'AI wording rejected by the verifier: {(e.get("reasons") or ["no reason recorded"])[0]}'
        return box_html('template', cfg, render(wh, pmap), render(wy, pmap) if miss else why_html(f, pmap, wy), note=nt)
    if e.get('ok'):
        ss['last_ai']['state'] = 'verified'; return box_html('verified', cfg, render(e['what_happened'], pmap), render(e['why_suspicious'], pmap))
    wh, wy = template(f); ss['last_ai']['state'] = 'template'
    return box_html('template', cfg, render(wh, pmap), render(wy, pmap), note=f'AI wording rejected by the verifier: {(e.get("reasons") or ["no reason recorded"])[0]}')
