"""SIEVE - P3 Stage 3b Streamlit GUI (demonstration only; D2, D2a, D2.6a, D2.7a, D2c). Screens: alert console, evidence card,
import logs, host timeline, model card. Starts in REPLAY (the bundle's held-out AInception group D); LIVE after an import.
The frozen library (gui/explain.py, gui/importer.py) is reached only through gui/app_lib.py. Nothing is fitted, re-thresholded or
calibrated; the screens only call the library and display its results. Fully offline (fonts served locally from gui/static).
The view state (page, dataset, row, filters) lives in the URL, so a row link (?page=card&row=N&ds=...) or a reload keeps it;
LIVE imports are kept in a server-side store keyed by import id and are never re-imported silently.
Windows:  & $PYG -m streamlit run gui\\app.py      (from 06_models; $PYG = the .venv9gui python)
L11 (display only): header subtitle "Session-aware intrusion detection"; chips "Model: AND-M6" and "REPLAY · test data" / "LIVE · <import id>".
Config: Streamlit 1.65 / 1.67 read gui/.streamlit/config.toml as the SCRIPT-LEVEL config (the .streamlit folder next to the main
script, config.get_config_files), after ~/.streamlit and $CWD/.streamlit, so it applies when started from 06_models; the static
folder (fonts) is gui/static, also resolved from the main script's folder. Options set only in ~/.streamlit/config.toml still apply."""
import streamlit as st
st.set_page_config(page_title='SIEVE', layout='wide', initial_sidebar_state='collapsed')
import app_lib as L
import app_replay, app_console, app_card, app_import, app_timeline, app_model
ss = st.session_state
ss.setdefault('mode', 'REPLAY'); ss.setdefault('page', 'console'); ss.setdefault('ds', 'REPLAY'); ss.setdefault('qver', 0)
L.url_restore(ss)
PAGES = [('console', 'Alert Console'), ('import', 'Import Logs'), ('timeline', 'Host Timeline'), ('model', 'Model Card')]   # D2f.6 Title Case
def goto(p): ss.page = p; L.url_sync(ss); st.rerun()
def open_card(row): ss.card_row = int(row); ss.page = 'card'; ss.card_from = 'console'; ss.qver += 1; L.url_sync(ss); st.rerun()
def back():                                                                                 # D2e.4: back to the screen the card was opened from
    ss.page = 'timeline' if ss.get('card_from') == 'timeline' else 'console'; ss.qver += 1; L.url_sync(ss); st.rerun()
def go_console(): ss.mode = 'LIVE'; ss.page = 'console'; ss.qver += 1; L.url_sync(ss); st.rerun()
def use_replay(): ss.mode = 'REPLAY'; ss.ds = 'REPLAY'; ss.cards = {}; ss.page = 'console'; ss.qver += 1; ss.pop('live', None); L.url_sync(ss); st.rerun()
active = (ss.get('card_from') or 'console') if ss.page == 'card' else ss.page
L.inject_css(active)
# ---- header (canvas; D2f.6 / D2f.10): three zones - logo left, navigation centred on the page width, model + mode badges right
with st.container(key='sv_header', horizontal=True, vertical_alignment='center'):
    with st.container(key='hz_logo', width='content'):
        L.links(f'<div style="display:flex;align-items:center;gap:14px;font-family:Inter,sans-serif">{L.LOGO}<div style="display:flex;flex-direction:column;gap:2px">'
                f'<span style="font-family:{L.DISP};font-weight:700;font-size:22px;letter-spacing:0.14em;color:#E6EDF3;line-height:1.1">SIEVE</span>'
                f'<span style="font-family:{L.MONO};font-size:11px;color:#8FA3B5;letter-spacing:0.08em;white-space:nowrap">Session-aware intrusion detection</span></div></div>')
    with st.container(key='hz_nav', horizontal=True, horizontal_alignment='center', vertical_alignment='center', width='content', gap='small'):
        for k, lab in PAGES:
            if st.button(lab, key=f'nav_{k}'): goto(k)
    with st.container(key='hz_badges', width='content'):
        if ss.mode == 'LIVE': badge = (f'<span id="mode-badge" style="padding:6px 9px;border:1px solid #1E3A2F;border-radius:6px;background:#0B1A15;color:#6EE7B7">'
                                       f'{L.esc(L.MODES["LIVE"])} · {L.esc(ss.ds.split("-", 1)[-1])}</span>')
        else: badge = f'<span id="mode-badge" style="padding:6px 9px;border:1px solid #23394A;border-radius:6px;background:#0D1720;color:#A5F3FC">{L.esc(L.MODES["REPLAY"])}</span>'
        L.links(f'<div id="badges" style="display:flex;gap:8px;flex-wrap:nowrap;justify-content:flex-end;align-items:center;font-family:{L.MONO};font-size:10px;white-space:nowrap">'
               f'<span style="display:flex;align-items:center;gap:7px;padding:6px 9px;border:1px solid #1E3A2F;border-radius:6px;background:#0B1A15;color:#6EE7B7">'
               f'<span style="width:8px;height:8px;border-radius:50%;background:#34D399"></span>Model: AND-M6</span>{badge}</div>')
def data():
    if ss.mode == 'LIVE':
        lv = ss.get('live') if ss.get('live', {}).get('id') == ss.ds else L.live_get(ss.ds)
        if lv is None:
            st.error(f'LIVE import {ss.ds} is not in the server store. Nothing is re-imported automatically: import the logs again on Import Logs, '
                     'or switch to REPLAY there.'); st.stop()
        ss['live'] = lv; err = app_import.check_live(lv['res'], lv['queue'])                    # D2.3: warm-up sessions never alert
        if err: st.error(err); st.stop()
        return lv
    try: return app_replay.get()
    except Exception as e: st.error(f'REPLAY data could not be prepared: {e}'); st.stop()
if ss.page == 'console': app_console.render(data(), open_card)
elif ss.page == 'card':
    if 'card_row' not in ss: goto('console')
    app_card.render(data(), ss.card_row, back)
elif ss.page == 'import': app_import.render(go_console, use_replay)
elif ss.page == 'timeline': app_timeline.render(data(), open_card)
elif ss.page == 'model': app_model.render()
L.url_sync(ss)
