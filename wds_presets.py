"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Jeder Regler der Seitenleiste steht in SETTING_SPECS: Seine Änderung hebt die Hervorhebung des aktiven Presets auf. Regler mit festen Optionen
(`options`) lesen den Permalink nur, wenn der Wert eine Option ist."""

import random
from dataclasses import dataclass

import streamlit as st

import wds_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None
    step: float | None = None


def _bool(x):
    return str(x).lower() in ("1", "true", "ja")


SETTING_SPECS = {
    "c_select": SettingSpec("c", int, C.DEFAULT_C, options=C.C_OPTIONEN),
    "last_slider": SettingSpec("last", int, C.DEFAULT_LAST, C.LAST_MIN, C.LAST_MAX, step=C.LAST_SCHRITT),
    "service_select": SettingSpec("bz", str, C.DEFAULT_SERVICE, options=C.SERVICE_OPTIONEN),
    "dauer_slider": SettingSpec("dauer", int, C.DEFAULT_DAUER, C.DAUER_MIN, C.DAUER_MAX, step=C.DAUER_SCHRITT),
    "faktor_slider": SettingSpec("faktor", float, C.DEFAULT_FAKTOR, C.FAKTOR_MIN, C.FAKTOR_MAX, step=C.FAKTOR_SCHRITT),
    "D_select": SettingSpec("zl", float, C.DEFAULT_D, options=C.D_OPTIONEN),
    "geduld_select": SettingSpec("geduld", str, C.DEFAULT_GEDULD, options=C.GEDULD_OPTIONEN),
    "r_slider": SettingSpec("r", int, C.DEFAULT_R, C.R_MIN, C.R_MAX, step=1),
    "abstand_select": SettingSpec("abstand", float, C.DEFAULT_ABSTAND, options=C.ABSTAND_OPTIONEN),
    "verdopplung_toggle": SettingSpec("verdopplung", _bool, False, options=(True, False)),
    "budget_select": SettingSpec("budget", str, "kein", options=C.BUDGET_OPTIONEN),
    "G_select": SettingSpec("g", float, C.DEFAULT_G, options=C.G_OPTIONEN),
    "K_select": SettingSpec("k", str, "unbegrenzt", options=C.K_OPTIONEN),
    "order_radio": SettingSpec("order", str, "fifo", options=C.ORDER_OPTIONEN),
    "reserve_select": SettingSpec("reserve", str, "aus", options=C.RESERVE_OPTIONEN),
    "aufgeben_select": SettingSpec("aufgeben", str, "nichts", options=C.AUFGEBEN_OPTIONEN),
    "dsrv_select": SettingSpec("dsrv", str, "gleich", options=C.DSRV_OPTIONEN),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"c": "c_select", "last": "last_slider", "service": "service_select", "dauer": "dauer_slider", "faktor": "faktor_slider",
               "D": "D_select", "geduld": "geduld_select", "r": "r_slider", "abstand": "abstand_select", "verdopplung": "verdopplung_toggle",
               "budget": "budget_select", "G": "G_select", "K": "K_select", "order": "order_radio", "reserve": "reserve_select",
               "aufgeben": "aufgeben_select", "dsrv": "dsrv_select", "seed": "seed_input"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default
    st.session_state.setdefault("ansicht", C.DEFAULT_ANSICHT)


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def options(state_key):
    return list(SETTING_SPECS[state_key].options)


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt; ungültige Werte werden ignoriert."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.options is not None:
                if value not in spec.options:
                    continue
            else:
                if spec.lo is not None:
                    value = max(spec.lo, value)
                if spec.hi is not None:
                    value = min(spec.hi, value)
                if spec.step is not None:        # auf das Raster des Reglers einrasten
                    value = spec.caster(spec.lo + round((value - spec.lo) / spec.step) * spec.step)
            st.session_state[state_key] = value
    if "ansicht" in qp and qp["ansicht"] in C.ANSICHTEN:
        st.session_state["ansicht"] = qp["ansicht"]
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param if state_key in SETTING_SPECS else state_key] = str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        if key in C.PRESETS[name]:
            st.session_state[state_key] = C.PRESETS[name][key]


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen Standardwert)
    mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS, dann hebt auch seine Änderung die
    Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
