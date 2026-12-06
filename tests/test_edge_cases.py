"""Randfälle (DEMO-PLAYBOOK §12): ein Server, keine Warteplätze, keine Wiederholungen, kein Ansturm, Verwerfalter an den Grenzen, Budget null, knappes Zeitlimit,
Regler-Grenzen, Preset ohne Wirkung, ungültiger Permalink."""

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from pathlib import Path

import wds_constants as C
import wds_evaluation as E
from wds_engine import Params, simuliere
from wds_zufall import ziehe

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def lauf(p, seed=1, **kw):
    z = ziehe(p, seed)
    return simuliere(p, z.ankuenfte, z.s, z.gap, z.d, **kw)


def test_ein_server_ohne_warteplaetze_ohne_wiederholung_laeuft():
    p = Params(c=1, rho=0.5, K=0, r=0, spike_len=0.0, mult=1.0, horizon=500.0, beob=0.0)
    l = lauf(p)
    assert l.abgewiesen > 0 and np.isfinite(l.done).sum() + l.abgewiesen >= len(l.done) - 5


def test_ohne_wiederholungen_ist_jeder_versuch_der_einzige():
    l = lauf(Params(r=0, horizon=400.0))
    assert (l.n_att == 1).all()


def test_ohne_ansturm_gibt_es_keine_zusatzanfragen():
    mit, ohne = ziehe(Params(spike_len=60.0, mult=2.0), 4), ziehe(Params(spike_len=0.0, mult=2.0), 4)
    assert len(ohne.ankuenfte) < len(mit.ankuenfte)
    assert E.rechne(E.zu_params(E.Settings(dauer=0)), 4).erholt


def test_verwerfalter_an_den_grenzen():
    """Reserve 0: Alter über D wird übersprungen; Reserve ≥ D: Alter über 0, also wird jeder Wartende verworfen, nur wer sofort einen freien Server findet, wird bearbeitet."""
    p = E.zu_params(E.Settings(reserve="0"))
    assert p.drop == 10.0
    p = E.zu_params(E.Settings(reserve="5", D=3.0))
    assert p.drop == 0.0
    l = lauf(p.mit(c=1, rho=0.9, spike_len=0.0, mult=1.0, horizon=300.0, beob=0.0))
    assert np.isfinite(l.done).any() and (~np.isfinite(l.done)).any()


def test_budget_klein_und_gross_beide_laufen():
    for b in ("erfolg_0.02", "erfolg_0.2", "anfrage_0.02", "anfrage_0.1"):
        e = E.rechne(E.zu_params(E.Settings(budget=b, dauer=20, r=2, abstand=10.0)), 1)
        assert 0.0 <= e.anteil <= 1.0


def test_knappes_zeitlimit_kippt_schon_ohne_ansturm_in_den_meisten_laeufen():
    zusammen = 0
    for seed in range(6):
        p = Params(D=3.0, mult=1.0, spike_len=0.0, beob=1000.0)
        zusammen += not E.rechne(p, seed).erholt
    assert zusammen >= 3                              # in der vorgerechneten Messung mit 20 Zufalls-Seeds: 17 von 20 (test_claims)


def test_eine_regel_ohne_wirkung_meldet_keine_wirkung():
    """Läuft derselbe Dienst mit einer Regel, die nichts ändert (große Schlange, weit gesetztes Verwerfen), sind die Verluste gleich: das Verdikt meldet keinen Gewinn."""
    p = Params(rho=0.5, spike_len=0.0, mult=1.0, horizon=800.0, beob=300.0)
    e = E.rechne(p, 2)
    e2 = E.rechne(p.mit(K=10 ** 6, drop=1e9), 2)
    assert e.verloren == e2.verloren
    art, text = E.verdict_bremsen_lauf(2, e2, e, e, 0)
    assert art == "info" and "gewinnt" not in text.split("Voraussetzung")[0]
    art, text = E.verdict_verloren(p, 2, e2, e)
    assert art == "info" and "gleich viele" in text


def test_preset_niemand_laedt_neu_ist_im_verdikt_nicht_besser_als_er_selbst():
    p = E.zu_params(E.Settings(**C.PRESETS["Niemand lädt neu"]))
    assert p.r == 0
    e = E.rechne(p, 11)
    assert E.verdict_bremsen_lauf(11, e, e, e, p.r)[0] == "info"


def test_erwartete_gleichheit_verwerfen_ohne_reserve_wie_ankunftsfolge_im_kleinen_fall():
    """H1 der Handwerte: Verwerfen bei Alter > D (Reserve 0) ändert in der Drei-Anfragen-Lage nichts; hier dieselbe Eigenschaft ohne Warteschlange."""
    p = Params(c=50, rho=0.1, mult=1.0, spike_len=0.0, horizon=200.0, beob=0.0)
    a, b = lauf(p, 1), lauf(p.mit(drop=p.D), 1)
    assert np.array_equal(a.done, b.done)


def test_ungueltiger_permalink_wird_ignoriert_und_gueltiger_begrenzt():
    at = AppTest.from_file(APP, default_timeout=300)
    at.query_params["c"] = "7"                    # keine Option
    at.query_params["last"] = "200"               # über der Grenze
    at.query_params["r"] = "abc"                  # keine Zahl
    at.query_params["zl"] = "5.0"                 # gültige Option
    at.run()
    assert not at.exception, [str(x) for x in at.exception]
    assert at.sidebar.selectbox(key="c_select").value == C.DEFAULT_C
    assert at.sidebar.slider(key="last_slider").value == C.LAST_MAX
    assert at.sidebar.slider(key="r_slider").value == C.DEFAULT_R
    assert at.sidebar.selectbox(key="D_select").value == 5.0
