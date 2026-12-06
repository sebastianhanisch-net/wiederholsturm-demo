"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Wirkung jedes Presets, Permalink-Begrenzung."""

import pytest

import wds_constants as C
import wds_evaluation as E
import wds_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_valid_options_or_inside_the_slider_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec, value = P.SETTING_SPECS[state_key], preset[key]
            if spec.options is not None:
                assert value in spec.options, (name, key, value)
            else:
                assert spec.lo <= value <= spec.hi, (name, key, value)
                if spec.step:
                    assert (value - spec.lo) / spec.step == pytest.approx(round((value - spec.lo) / spec.step)), (name, key)


def test_default_preset_equals_the_default_settings():
    assert E.Settings(**C.PRESETS["Die Störung bleibt (Voreinstellung)"]) == E.Settings()
    assert next(iter(C.PRESETS)) == "Die Störung bleibt (Voreinstellung)"


def test_setting_specs_cover_every_preset_key_and_defaults_are_the_basis():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    assert {k: P.SETTING_SPECS[s].default for k, s in P.PRESET_KEYS.items()} == C.BASIS


def test_every_other_preset_changes_something():
    basis = E.Settings()
    for name, preset in C.PRESETS.items():
        if name != next(iter(C.PRESETS)):
            assert E.Settings(**preset) != basis, name
            assert E.zu_params(E.Settings(**preset)) != E.zu_params(basis), name


# Erwartetes Ergebnis je Preset am Zufalls-Seed der Voreinstellung (gemessen mit dem Code der Demo; die Zählung über 10 Zufalls-Seeds stand beim Bau bei 0 oder 10 von 10)
ERWARTET = {"Die Störung bleibt (Voreinstellung)": False, "Niemand lädt neu": True, "Später neu laden, kleiner Ansturm": True, "Später neu laden, großer Ansturm": False,
            "Wiederholbudget": True, "Kurze Warteschlange": True, "Verwerfen ohne Reserve": False, "Verwerfen mit Reserve": True, "Neueste zuerst": True,
            "Aufgeben beendet die Arbeit": True, "Zeitlimit kürzer als angenommen": False}


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_ergebnis_am_voreingestellten_zufalls_seed(name):
    s = E.Settings(**C.PRESETS[name])
    assert E.rechne(E.zu_params(s), s.seed).erholt is ERWARTET[name]


def test_zeitlimit_kuerzer_als_angenommen_kippt_obwohl_der_server_regeln_hat():
    s = E.Settings(**C.PRESETS["Zeitlimit kürzer als angenommen"])
    p = E.zu_params(s)
    assert p.D == 5.0 and p.drop == 7.0 and p.spike_len == 30.0 and p.mult == 2.0
    assert not E.rechne(p, s.seed).erholt and E.rechne(p.mit(r=0), s.seed).erholt


def test_spaetes_neuladen_gewinnt_beim_kleinen_und_kippt_beim_grossen_ansturm():
    klein = E.zu_params(E.Settings(**C.PRESETS["Später neu laden, kleiner Ansturm"]))
    gross = E.zu_params(E.Settings(**C.PRESETS["Später neu laden, großer Ansturm"]))
    kl = sum(E.rechne(klein, s).verloren for s in range(11, 16)), sum(E.rechne(klein.mit(r=0), s).verloren for s in range(11, 16))
    gr = sum(E.rechne(gross, s).erholt for s in range(11, 16)), sum(E.rechne(gross.mit(r=0), s).erholt for s in range(11, 16))
    assert kl[0] < kl[1] and gr == (0, 5)


def test_permalink_rastet_auf_das_raster_des_reglers_ein(monkeypatch):
    class Zustand(dict):
        pass
    import streamlit as st
    monkeypatch.setattr(st, "session_state", Zustand())
    monkeypatch.setattr(st, "query_params", {"last": "73", "faktor": "2.2", "dauer": "61", "c": "20", "bz": "fest", "verdopplung": "ja", "g": "3.0", "ansicht": "wo"})
    P.load_permalink_settings()
    z = st.session_state
    assert z["last_slider"] == 75 and z["faktor_slider"] == 2.0 and z["dauer_slider"] == 60 and z["c_select"] == 20
    assert z["service_select"] == "fest" and z["verdopplung_toggle"] is True and z["G_select"] == 3.0 and z["ansicht"] == "wo"


def test_aktives_preset_erkennt_nur_vollstaendige_uebereinstimmung(monkeypatch):
    import streamlit as st
    monkeypatch.setattr(st, "session_state", {})
    P.init_session_state_defaults()
    assert P.aktives_preset() == "Die Störung bleibt (Voreinstellung)"
    for key, state_key in P.PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS["Neueste zuerst"][key]
    assert P.aktives_preset() == "Neueste zuerst"
    st.session_state["seed_input"] = 12
    assert P.aktives_preset() is None
