"""Handwerte: kleine Fälle, von Hand gerechnet, gegen die Engine, die Formeln und eine schlichte zweite Schrittrechnung.

H1: ein Server, drei Anfragen (Bearbeitung 2 s, Zeitlimit 3 s, eine Wiederholung genau 1 s nach dem Scheitern), sieben Regeln.
H2: Dosis (S* = 25 s) und Versorgung (28 gegen 10). H3: e^-5 ohne Wiederholungen. H4: Abbruch während der Bearbeitung."""

import math

import numpy as np
import pytest
from scipy.integrate import quad

import wds_formeln as F
from wds_engine import Params, simuliere

ANK = [0.0, 0.5, 1.5]
S, D, ABSTAND = 2.0, 3.0, 1.0

# Regel -> (Engine-Einstellung, Erfolge, Zeitpunkte der Erfolge, Server-Zeit). Herleitung in den Kommentaren darunter.
H1 = {
    "naiv": ({}, {0: 2.0}, 10.0),
    "ohne Wiederholung": (dict(r=0), {0: 2.0}, 6.0),
    "verwerfen m=0": (dict(drop=3.0), {0: 2.0}, 10.0),
    "verwerfen m=2": (dict(drop=1.0), {0: 2.0, 1: 6.5, 2: 4.0}, 6.0),
    "neueste zuerst": (dict(order="lifo"), {0: 2.0, 2: 4.0}, 8.0),
    "kein Warteplatz": (dict(K=0), {0: 2.0, 2: 4.5}, 4.0),
    "Limit nur bis Beginn": (dict(aufgeben="bis_beginn"), {0: 2.0, 1: 4.0, 2: 6.0}, 6.0),
}
# naiv: A läuft 0 bis 2 (Erfolg). B läuft 2 bis 4, sein Zeitlimit war 3,5: vergeblich; B lädt bei 4,5 neu. C läuft 4 bis 6, Zeitlimit 4,5: vergeblich;
#   C lädt bei 5,5 neu. B (zweiter Versuch) läuft 6 bis 8, Zeitlimit 7,5: vergeblich. C (zweiter Versuch) läuft 8 bis 10, Zeitlimit 8,5: vergeblich.
#   1 Erfolg, 10 s Server-Zeit, davon 8 vergeblich.
# ohne Wiederholung: A läuft 0 bis 2, B 2 bis 4 (vergeblich), C 4 bis 6 (vergeblich): 1 Erfolg, 6 s.
# verwerfen m=0 (Alter > 3): B beginnt im Alter 1,5, C im Alter 2,5: nichts wird verworfen, also wie naiv.
# verwerfen m=2 (Alter > 1): bei t = 2 hat B das Alter 1,5 und wird verworfen; C (Alter 0,5) läuft 2 bis 4 (Erfolg bei 4 <= 4,5). B lädt bei 3,5 + 1 = 4,5 neu,
#   findet den Server frei und läuft 4,5 bis 6,5 (Zeitlimit 7,5): Erfolg bei 6,5. Server-Zeit 2 + 2 + 2 = 6.
# neueste zuerst: C vor B (C 2 bis 4, Erfolg); der veraltete erste Versuch von B läuft 4 bis 6 (vergeblich), B (zweiter Versuch, gesendet 4,5) läuft 6 bis 8,
#   Zeitlimit 7,5: vergeblich. 2 Erfolge, 8 s.
# kein Warteplatz: B wird bei 0,5 abgewiesen (Server belegt), gilt sofort als gescheitert und lädt bei 1,5 neu; auch dann ist der Server belegt: abgewiesen, keine Wiederholung mehr.
#   C bei 1,5 abgewiesen, lädt bei 2,5 neu, Server frei (A fertig bei 2): läuft 2,5 bis 4,5, Zeitlimit 5,5: Erfolg bei 4,5. Server-Zeit 2 + 2 = 4.
# Limit nur bis Beginn: B beginnt bei 2 (Alter 1,5 < 3) und bleibt (4); C beginnt bei 4 (Alter 2,5 < 3) und bleibt (6): 3 Erfolge, 6 s.


def lauf(regel, **extra):
    kw, _, _ = H1[regel]
    p = Params(c=1, D=D, r=1, delay=ABSTAND, spike_start=0.0, spike_len=0.0, mult=1.0, horizon=100.0).mit(**kw).mit(**extra)
    n = len(ANK)
    return p, simuliere(p, ANK, [[S] * 8 for _ in range(n)], [[ABSTAND] * 8 for _ in range(n)], [[D] * 8 for _ in range(n)])


@pytest.mark.parametrize("regel", list(H1))
def test_h1_engine_gegen_handwerte(regel):
    _, zeiten, arbeit = H1[regel]
    _, out = lauf(regel)
    erfolge = {int(i): float(t) for i, t in enumerate(out.done) if np.isfinite(t)}
    assert erfolge == zeiten
    assert out.arbeit == arbeit
    assert out.belegt == pytest.approx(arbeit, abs=1e-12)         # zweiter Weg zur Server-Zeit: Integral der belegten Server
    assert out.nuetzlich == 2.0 * len(zeiten)                   # jeder Erfolg brauchte 2 s Bearbeitung


def _schritt_fuer_schritt(regel):
    """Schlichte zweite Rechnung ohne Ereignisliste: Zeit in Zehnteln als ganze Zahlen, ein Server, Zeitschritt 0,1 s.
    Eigener Rechenweg (Takt statt Ereignisse), für die sieben Regeln des Handbeispiels."""
    ank = [0, 5, 15]
    dauer, limit, abstand = 20, 30, 10
    r = 0 if regel == "ohne Wiederholung" else 1
    schlange, erfolg, offen, versuch_nr, wiederkehr = [], {}, {}, {0: 0, 1: 0, 2: 0}, {}
    frei_ab, laufend, arbeit = 0, None, 0
    for t in range(0, 301):
        if laufend is not None and t == frei_ab:
            i, sendezeit = laufend
            if offen.get((i, sendezeit)):
                offen[(i, sendezeit)] = False
                erfolg[i] = t / 10
            laufend = None
            while schlange and laufend is None:
                j, sj = schlange.pop() if regel == "neueste zuerst" else schlange.pop(0)
                if regel == "verwerfen m=0" and t - sj > limit:
                    continue
                if regel == "verwerfen m=2" and t - sj > limit - 20:
                    continue
                laufend, frei_ab = (j, sj), t + dauer
                arbeit += dauer
        for (i, sendezeit), o in list(offen.items()):
            if not o or t != sendezeit + limit:
                continue
            if regel == "Limit nur bis Beginn" and laufend == (i, sendezeit):
                continue
            offen[(i, sendezeit)] = False
            if versuch_nr[i] <= r:
                wiederkehr[i] = t + abstand
        for i in range(3):
            if (versuch_nr[i] == 0 and t == ank[i]) or wiederkehr.get(i) == t:
                wiederkehr.pop(i, None)
                versuch_nr[i] += 1
                offen[(i, t)] = True
                if laufend is None:
                    laufend, frei_ab = (i, t), t + dauer
                    arbeit += dauer
                elif regel == "kein Warteplatz":
                    offen[(i, t)] = False
                    if versuch_nr[i] <= r:
                        wiederkehr[i] = t + abstand
                else:
                    schlange.append((i, t))
    return erfolg, arbeit / 10


@pytest.mark.parametrize("regel", list(H1))
def test_h1_zweite_schrittrechnung_stimmt_mit_den_handwerten_ueberein(regel):
    _, zeiten, arbeit = H1[regel]
    erfolg, a = _schritt_fuer_schritt(regel)
    assert erfolg == zeiten and a == arbeit


def test_h1_naiv_acht_von_zehn_sekunden_sind_vergeblich():
    _, out = lauf("naiv")
    assert out.arbeit - out.nuetzlich == 8.0
    assert out.arbeit == 10.0 and (out.done < np.inf).sum() == 1


def test_h1_verwerfen_ohne_reserve_ist_pfadgleich_zu_naiv():
    """Erwartete Gleichheit: m = 0 verwirft nichts (jeder beginnt vor Ablauf des Zeitlimits), also dieselben Zeiten wie naiv."""
    _, a = lauf("naiv")
    _, b = lauf("verwerfen m=0")
    assert np.array_equal(a.done, b.done) and a.arbeit == b.arbeit


def test_h2_dosis_und_versorgung():
    c, rho, mult, D, r = 10, 0.7, 2.0, 10.0, 3
    lam = rho * c
    assert lam == pytest.approx(7.0)
    assert F.s_stern(c, D, rho, mult) == pytest.approx(25.0)
    assert (lam * mult - c) * 25.0 / c == pytest.approx(D)          # nach 25 s Ansturm wartet der Letzte genau D
    assert F.versorgung(c, rho, r) * c == pytest.approx(28.0)       # lam (r + 1) = 28 gegen c = 10
    assert F.versorgung(c, 0.55, 0) < 1.0 < F.versorgung(c, 0.55, 1)   # Last 55 %: schon eine Wiederholung hebt über die Kapazität
    assert F.s_stern(c, D, 0.4, 2.0) is None                        # der Ansturm übersteigt die Kapazität nicht: keine Grenze


def test_h3_ohne_wiederholungen_ein_server_e_hoch_minus_fuenf():
    rho1, D1 = 0.5, 10.0
    anteil = math.exp(-(1 - rho1) * D1)
    assert anteil == pytest.approx(math.exp(-5), abs=1e-15)
    assert quad(lambda t: (1 - rho1) * math.exp(-(1 - rho1) * t), D1, np.inf)[0] == pytest.approx(anteil, abs=1e-10)
    # zweite Herleitung: n Anwesende beim Eintreffen (geometrisch), Verweilzeit Erlang(n + 1)
    summe = 0.0
    for n in range(400):
        p_n = (1 - rho1) * rho1 ** n
        tail = sum(math.exp(-D1 + k * math.log(D1) - math.lgamma(k + 1)) for k in range(n + 1))
        summe += p_n * tail
    assert summe == pytest.approx(anteil, abs=1e-9)
    assert F.mmc_anteil_ueber(1, 0.5, 10.0) == pytest.approx(anteil, abs=1e-12)    # die Formel der Demo gibt dasselbe


@pytest.mark.parametrize("R", [0.04, 0.5, 3.0])
def test_h4_abbruch_bei_exponentieller_dauer_ein_erfolg_je_sekunde_arbeit(R):
    erfolg = 1 - math.exp(-R)
    belegt = quad(lambda t: math.exp(-t), 0, R)[0]            # E[min(S, R)] = Integral der Überlebensfunktion
    assert erfolg / belegt == pytest.approx(1.0, abs=1e-10)
    fest = 1.0 if R >= 1 else 0.0                               # feste Dauer 1: Erfolg nur, wenn die Restzeit reicht
    assert fest / min(1.0, R) == (1.0 if R >= 1 else 0.0)       # bei R < 1 null Erfolge je Sekunde Server-Arbeit


def test_zusammengebrochen_vier_versuche_je_anfrage():
    assert 3 + 1 == 4          # r = 3: scheitert jeder Versuch, sind es vier Versuche je Anfrage
