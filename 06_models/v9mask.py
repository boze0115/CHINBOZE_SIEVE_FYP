"""P3 ablation A8: masked command templates (PT), rules of plan r4a + r4b (final; A8 masking frozen after r4b).
A command is split into tokens (a double- or single-quoted string, or a run of non-space characters). Per token, in order:
  r4b.1 registry   starts with hklm\\ hkcu\\ hkcr\\ hku\\ hkey_ -> kept, normal digit/IP/GUID/hex masking, never a path class
  r4b.2 OS binary  basename in features_v9.FAM (shell, discovery, syschange, proxyexec) -> basename, with or without a path
  r4a.1 switch     ^/[a-z0-9?]+(:.*)?$  (/c, /i, /qn, /domain, /sc)     -> not a path; normal masking
  r4a.2 URL        starts with http:// or https://                      -> <url>
  r4a.3 quoted     whole content one path (drive letter, \\\\ or %var%) -> path class (or r4b rules); otherwise the
                   content is split on whitespace and each part is masked by these same rules
  r4a.4 path-like  contains \\, or contains / and starts with a drive letter, \\\\ or //
                   -> <sys32> | <winother> | <progfiles> | <writable> | <other> (features_v9.pclass after / -> \\)
  r4a.5 banned name -> <tool>; executable/script/archive extension -> <file>; otherwise normal masking
Parts are joined with one space and cut to 200 characters (as features_v9.template). template, pclass and FAM are passed
in from the hash-verified features_v9.py (v9enc.fv9_objects); this module holds no copy of them."""
import re
RULES = 'r4b'                                                                                   # cache/bundle tag
BANNED = ('wupdate', 'update_2', 'security_update_2', '2_installer', '2_hotfix', 'l_test', 'nqiwr', 'oxid', 'nmap',
          'responder', 'lazagne', 'sharphound', 'crackmapexec', 'hydra')                       # r4.1 list, verbatim
EXT = re.compile(r'\.(exe|dll|sys|com|scr|cpl|msi|msp|bat|cmd|ps1|psm1|psd1|vbs|vbe|js|jse|wsf|wsh|hta|py|sh|jar|'
                 r'zip|rar|7z|tar|gz|tgz|cab|iso)$')
TOK = re.compile(r'"[^"]*"|\'[^\']*\'|\S+')
SWITCH = re.compile(r'^/[a-z0-9?]+(:.*)?$')
ROOT = re.compile(r'^([a-z]:|\\\\|%[^%]+%)')            # drive letter, \\ (UNC) or %var%
REG = ('hklm\\', 'hkcu\\', 'hkcr\\', 'hku\\', 'hkey_')   # r4b.1
def _path(u, pclass): return f'<{pclass(u.replace("/", chr(92)))}>'
def _osbin(u, fam):                                       # r4b.2: basename if it is in features_v9.FAM, else None
    b = re.split(r'[\\/]', u)[-1]
    return b if any(b in s for s in fam.values()) else None
def mask_token(t, template, pclass, fam):
    low = t.lower()
    quoted = len(t) >= 2 and t[0] == t[-1] and t[0] in '"\''
    u = (t[1:-1].strip() if quoted else t).lower().strip('"\'').rstrip(',;')
    if u.startswith(REG): return template(t[1:-1].strip() if quoted else t)                       # r4b.1
    if (quoted and ROOT.match(u)) or not quoted:                                                  # r4b.2 (one path or one token)
        b = _osbin(u, fam)
        if b: return b
    if SWITCH.match(low): return template(t)                                                      # r4a.1
    if low.startswith(('http://', 'https://')): return '<url>'                                     # r4a.2
    if quoted:                                                                                    # r4a.3
        if ROOT.match(u): return _path(u, pclass)
        return ' '.join(mask_token(x, template, pclass, fam) for x in t[1:-1].strip().split())
    if '\\' in u or ('/' in u and (ROOT.match(u) or u.startswith('//'))): return _path(u, pclass)    # r4a.4
    if any(b in u for b in BANNED): return '<tool>'                                                # r4a.5
    if EXT.search(u): return '<file>'
    return template(t)
def mask_template(cmd, template, pclass, fam):
    return ' '.join(p for p in (mask_token(t, template, pclass, fam) for t in TOK.findall(str(cmd))) if p)[:200]
