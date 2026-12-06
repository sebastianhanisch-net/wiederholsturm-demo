"""AppTest über alle Reiter, alle Presets, alle Optionen jedes Auswahlreglers und die Randwerte der Zahlenregler (zusätzlich zum Smoke-Test in test_app.py).

Ein AppTest bleibt je Reihe bestehen und bekommt nacheinander die Werte (spart den Neustart). Läuft ein Test unter Last ins Zeitlimit, einzeln wiederholen."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import wds_constants as C
import wds_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def neu(ansicht=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    if ansicht:
        at.session_state["ansicht"] = ansicht
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def ohne_fehler(at, was):
    assert not at.exception, (was, [str(e) for e in at.exception])


@pytest.mark.parametrize("ansicht", C.ANSICHTEN)
def test_jeder_reiter_mit_jedem_preset_laeuft_ohne_fehler(ansicht):
    at = neu(ansicht)
    for name in C.PRESETS:
        at.sidebar.button(key=f"preset_{name}").click().run()
        ohne_fehler(at, (ansicht, name))
        assert not at.error, (ansicht, name, [e.value for e in at.error])


@pytest.mark.parametrize("ansicht", C.ANSICHTEN)
def test_jeder_reiter_zeigt_seine_ueberschrift(ansicht):
    erwartet = {"ansturm": "Ansturm und danach", "wann": "Wann bleibt die Störung?", "wo": "Regeln am Server", "verwerfen": "Warum Verwerfen ohne Reserve nicht reicht"}[ansicht]
    at = neu(ansicht)
    assert any(erwartet in m.value for m in at.markdown)


def test_kernfragen_und_voraussetzung_stehen_in_jeder_einstellung_da():
    at = neu()
    texte = [x.value for x in list(at.success) + list(at.info) + list(at.warning)]
    assert any("Voraussetzung" in t for t in texte) and len(at.markdown) > 5
    assert sum("In diesem Lauf (Zufalls-Seed 11)" in t for t in texte) >= 3


def test_jede_option_jedes_auswahlreglers():
    at = neu()
    for state_key, spec in P.SETTING_SPECS.items():
        if spec.options is None:
            continue
        for option in spec.options:
            for art in ("selectbox", "radio", "toggle"):
                try:
                    regler = getattr(at.sidebar, art)(key=state_key)
                    break
                except KeyError:
                    continue
            else:
                raise AssertionError(state_key)
            regler.set_value(option).run()
            ohne_fehler(at, (state_key, option))
        getattr(at.sidebar, art)(key=state_key).set_value(spec.default).run()


@pytest.mark.parametrize("state_key", [k for k, s in P.SETTING_SPECS.items() if s.options is None])
def test_zahlenregler_an_beiden_grenzen_und_in_jedem_reiter(state_key):
    spec = P.SETTING_SPECS[state_key]
    for ansicht in C.ANSICHTEN:
        at = neu(ansicht)
        for wert in (spec.lo, spec.hi):
            regler = at.sidebar.slider(key=state_key) if state_key != "seed_input" else at.sidebar.number_input(key=state_key)
            regler.set_value(wert).run()
            ohne_fehler(at, (ansicht, state_key, wert))


def test_regler_maximum_alle_zugleich_rechnet_in_jedem_reiter():
    """Am Regler-Maximum (20 Server, Last 95 %, Zeitlimit 30 s, 3 Wiederholungen, Ansturm x3 für 120 s) bleibt jeder Reiter fehlerfrei."""
    for ansicht in C.ANSICHTEN:
        at = neu(ansicht)
        for key, wert in (("c_select", 20), ("last_slider", 95), ("D_select", 30.0), ("faktor_slider", 3.0), ("dauer_slider", 120), ("r_slider", 3)):
            for art in ("selectbox", "slider"):
                try:
                    getattr(at.sidebar, art)(key=key).set_value(wert)
                    break
                except KeyError:
                    continue
        at.run()
        ohne_fehler(at, ansicht)


def test_zehn_laeufe_und_exakt_knoepfe_antworten():
    at = neu()
    at.button(key="zehn_start").click().run()
    ohne_fehler(at, "zehn")
    assert any("von 10 Läufen erholen sich" in s.value for s in at.success)
    at = neu()
    exakt = next((b for b in at.button if b.key == "exact_start"), None)
    assert exakt is not None
    exakt.click().run()
    ohne_fehler(at, "exakt")
    assert any("Rechenzeit" in c.value for c in at.caption)
