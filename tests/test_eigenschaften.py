"""Eigenschaften der Engine auf 20 bis 50 Zufallsinstanzen und Zweig-Tests: Jede Regel weicht auf mindestens einer überlasteten Instanz von der Ankunftsfolge ab,
und die erwarteten Gleichheiten gelten."""

import numpy as np
import pytest

import wds_constants as C
import wds_evaluation as E
from wds_engine import Params, simuliere
from wds_zufall import ziehe


def lauf(p, seed, **kw):
    z = ziehe(p, seed)
    return simuliere(p, z.ankuenfte, z.s, z.gap, z.d, **kw)


def zufalls_params(i):
    g = np.random.default_rng(np.random.SeedSequence([5150, i]))
    return Params(c=int(g.choice([1, 2, 5, 10])), rho=float(g.choice([0.5, 0.7, 0.9])), D=float(g.choice([3.0, 10.0])), r=int(g.integers(0, 4)),
                  delay=float(g.choice([0.1, 1.0])), mult=float(g.choice([1.0, 2.0, 3.0])), spike_len=float(g.choice([10.0, 40.0])), spike_start=50.0,
                  service=str(g.choice(["exp", "fest", "hyper"])), horizon=400.0, beob=200.0)


def gleich(a, b):
    return np.array_equal(a.done, b.done) and np.array_equal(a.n_att, b.n_att)


def test_gleicher_zufalls_seed_gleiche_ausgabe():
    for i in range(20):
        p = zufalls_params(i)
        assert gleich(lauf(p, i), lauf(p, i))


def test_fassung_b_ist_verwerfen_mit_reserve_null_bei_unbegrenzter_schlange_und_festem_zeitlimit():
    for i in range(30):
        p = zufalls_params(i)
        assert gleich(lauf(p.mit(aufgeben="wartende"), i), lauf(p.mit(drop=p.D), i)), i


def test_fassung_d_hat_nur_nuetzliche_server_zeit():
    """Jede begonnene Bearbeitung zählt (kein Abbruch, das Zeitlimit gilt nur bis zum Beginn); die Differenz ist die Arbeit, die am Rand des Horizonts noch läuft."""
    for i in range(20):
        p = zufalls_params(i).mit(aufgeben="bis_beginn")
        l = lauf(p, i)
        assert -1e-9 <= l.arbeit - l.nuetzlich <= 30.0 * p.c, i  # beide Summen getrennt aufaddiert: Rundung bis 1e-12 möglich
        if p.service != "hyper":
            assert l.nuetzlich == pytest.approx(l.arbeit, rel=0.03, abs=8.0 * p.c), i


def test_zeiten_mal_a_und_raten_durch_a_gleiche_erfolge():
    a = 2.5
    for i in range(20):
        p = zufalls_params(i).mit(drop=None if i % 2 else 5.0, G=None if i % 3 else 30.0)
        z = ziehe(p, i)
        q = p.mit(D=p.D * a, delay=p.delay * a, spike_start=p.spike_start * a, spike_len=p.spike_len * a, horizon=p.horizon * a, beob=p.beob * a,
                  G=None if p.G is None else p.G * a, drop=None if p.drop is None else p.drop * a)
        l1 = simuliere(p, z.ankuenfte, z.s, z.gap, z.d)
        l2 = simuliere(q, z.ankuenfte * a, [[x * a for x in row] for row in z.s], [[x * a for x in row] for row in z.gap], [[x * a for x in row] for row in z.d])
        assert np.array_equal(np.isfinite(l1.done), np.isfinite(l2.done)) and np.array_equal(l1.n_att, l2.n_att), i
        assert np.allclose(l1.done[np.isfinite(l1.done)] * a, l2.done[np.isfinite(l2.done)], rtol=1e-9)


def test_ohne_warteschlangenbildung_sind_alle_server_regeln_pfadgleich():
    p = Params(c=50, rho=0.1, mult=1.0, spike_len=0.0, horizon=300.0, beob=100.0)
    basis = lauf(p, 3)
    for kw in (dict(K=5), dict(K=0), dict(order="lifo"), dict(drop=7.0), dict(aufgeben="wartende"), dict(aufgeben="alles"), dict(aufgeben="bis_beginn")):
        assert gleich(basis, lauf(p.mit(**kw), 3)), kw


def test_ohne_wiederholungen_ist_die_gesamtgeduld_ab_d_ohne_wirkung():
    for i in range(20):
        p = zufalls_params(i).mit(r=0)
        assert gleich(lauf(p, i), lauf(p.mit(G=p.D), i))


def test_jede_regel_weicht_im_grundfall_von_der_ankunftsfolge_ab():
    basis = Params(spike_len=60.0)
    ref = lauf(basis, 2)
    for name, kw in {"Warteschlange": dict(K=50), "Verwerfen": dict(drop=7.0), "neueste zuerst": dict(order="lifo"), "Fassung B": dict(aufgeben="wartende"),
                     "Fassung C": dict(aufgeben="alles"), "Fassung D": dict(aufgeben="bis_beginn")}.items():
        assert not gleich(ref, lauf(basis.mit(**kw), 2)), name


def test_grundfall_reproduziert_die_hauptaussage_an_fuenf_zufalls_seeds():
    """Kein Ersatz für die vorgerechnete Zählung (test_claims): die Richtung an wenigen Zufalls-Seeds."""
    for seed in range(5):
        assert not E.rechne(Params(), seed).erholt
        assert E.rechne(Params(r=0), seed).erholt
        assert E.rechne(Params(drop=7.0), seed).erholt
        assert E.rechne(Params(aufgeben="bis_beginn"), seed).erholt


def test_zeitlimit_nur_bis_beginn_und_abbruch_auf_den_randfaellen():
    assert C.AUFGEBEN_OPTIONEN == ("nichts", "wartende", "alles", "bis_beginn")
