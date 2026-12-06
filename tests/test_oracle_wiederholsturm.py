"""Orakel-Tests: Die Engine gegen Rechenwege, die die Größe aus den Annahmen neu bestimmen.

1. M/M/c-Verweilzeit (r = 0): Anteil über dem Zeitlimit gegen eine Phasentyp-Rechnung (Matrixexponential über die Zahl der Wartenden beim Eintreffen), nicht gegen
   die Formel der Demo (Erlang C).
2. Erlang B (K = 0, r = 0): abgewiesener Anteil gegen die abgeschnittene Poisson-Summe (nicht die Rekursion der Demo).
3. Lindley-Rekursion für einen Server (r = 0, Ankunftsfolge): Erfolg je Anfrage und Versuch aus Start = max(Ankunft, Ende des Vorgängers) neu hergeleitet.
4. Zweite Umsetzung ohne Warteschlange und ohne Bearbeitungsende-Ereignisse (Rekursion über die freien Server) für Ankunftsfolge mit Verwerfen, Fassungen B, C und D,
   zufälliges Zeitlimit, Gesamtgeduld: Erfolg und Versuchszahl je Anfrage gleich auf 200 Zufallsinstanzen.
5. Exakte Markov-Kette (ein Server, kleine Schlange, exponentielles Zeitlimit) gegen die Simulation: Ankunftsfolge, neueste zuerst, Verwerfen, Fassung C, Fassung D.
6. Zweite Definition von „erholt“ (Schlange am Ende) gegen die Fensterdefinition."""

from heapq import heapify, heappop, heappush, heapreplace
from math import factorial

import numpy as np
import pytest
from scipy.linalg import expm

import wds_kennzahlen as KZ
import wds_kette as KT
from wds_engine import Params, simuliere
from wds_zufall import ziehe


def lauf(p, seed, **kw):
    z = ziehe(p, seed)
    return z, simuliere(p, z.ankuenfte, z.s, z.gap, z.d, **kw)


# ---------------------------------------------------------------- 1. M/M/c-Verweilzeit

def verweilzeit_tail(c, rho, D, N=400):
    """P(Verweilzeit > D) in der M/M/c-Schlange (Bearbeitung Exp(1)): Ein Kunde findet k im System (stationäre Verteilung der Geburts-Sterbe-Kette, PASTA).
    Bei k < c beginnt er sofort; sonst braucht er k - c + 1 Abgänge mit Rate c, dann seine Bearbeitung (Rate 1). Phasentyp: Matrixexponential."""
    a = rho * c
    pi = np.array([a ** k / factorial(k) if k <= c else a ** c / factorial(c) * rho ** (k - c) for k in range(N)])
    pi /= pi.sum()
    m_max = N - c + 1
    S = np.zeros((m_max + 1, m_max + 1))                 # Zustand m: noch m Abgänge, bis die eigene Bearbeitung beginnt; Zustand 0: in Bearbeitung
    S[0, 0] = -1.0
    for m in range(1, m_max + 1):
        S[m, m] = -c
        S[m, m - 1] = c
    ueberleben = expm(S * D) @ np.ones(m_max + 1)
    start = [0 if k < c else k - c + 1 for k in range(N)]
    return float(sum(pi[k] * ueberleben[start[k]] for k in range(N)))


@pytest.mark.parametrize("c,rho,D", [(1, 0.5, 4.0), (3, 0.7, 2.0), (5, 0.8, 1.5)])
def test_verweilzeit_ohne_wiederholungen_gegen_phasentyp(c, rho, D):
    erwartet = verweilzeit_tail(c, rho, D)
    p = Params(c=c, rho=rho, D=D, r=0, spike_len=0.0, mult=1.0, horizon=6000.0, beob=0.0)
    anteile = []
    for seed in range(6):
        z, l = lauf(p, seed)
        wahl = (l.first >= 500.0) & (l.first < 5800.0)                              # Einschwingzeit 500 s
        anteile.append(float((~np.isfinite(l.done[wahl])).mean()))
    mittel, se = float(np.mean(anteile)), float(np.std(anteile, ddof=1) / np.sqrt(len(anteile)))
    assert abs(mittel - erwartet) < max(0.01, 4 * se), (mittel, erwartet, se)


def test_phasentyp_orakel_stimmt_fuer_einen_server_mit_der_geschlossenen_formel():
    """Das Orakel vorher an einem Fall mit bekannter Antwort prüfen: M/M/1, Verweilzeit Exp(1 - rho)."""
    assert verweilzeit_tail(1, 0.5, 4.0) == pytest.approx(np.exp(-0.5 * 4.0), abs=1e-9)


# ---------------------------------------------------------------- 2. Erlang B

def erlang_b_summe(c, a):
    return (a ** c / factorial(c)) / sum(a ** k / factorial(k) for k in range(c + 1))


@pytest.mark.parametrize("c,rho", [(2, 0.9), (3, 1.0), (5, 1.1)])
def test_abgewiesener_anteil_ohne_warteplaetze_ist_erlang_b(c, rho):
    erwartet = erlang_b_summe(c, rho * c)
    p = Params(c=c, rho=rho, D=1000.0, r=0, K=0, spike_len=0.0, mult=1.0, horizon=5000.0, beob=0.0)
    anteile = []
    for seed in range(6):
        z, l = lauf(p, seed)
        anteile.append(l.abgewiesen / len(z.ankuenfte))
    mittel, se = float(np.mean(anteile)), float(np.std(anteile, ddof=1) / np.sqrt(len(anteile)))
    assert abs(mittel - erwartet) < max(0.008, 4 * se), (mittel, erwartet, se)


# ---------------------------------------------------------------- 3. Lindley

def test_ein_server_ankunftsfolge_gegen_lindley_rekursion():
    for seed in range(40):
        p = Params(c=1, rho=0.8 + 0.01 * (seed % 5), D=3.0 + seed % 4, r=0, service=("exp", "fest", "hyper")[seed % 3], spike_len=20.0, mult=2.0,
                   spike_start=30.0, horizon=300.0, beob=200.0)
        z, l = lauf(p, seed)
        ende = 0.0
        erwartet = []
        for i, t in enumerate(z.ankuenfte):
            start = max(t, ende)
            ende = start + z.s[i][0]
            erwartet.append(ende - t <= z.d[i][0] + 1e-12)
        gesehen = np.isfinite(l.done)
        n = len(erwartet)
        im_horizont = z.ankuenfte < p.horizon - 20.0                                    # alles Spätere kann am Rand abgeschnitten sein
        assert np.array_equal(gesehen[im_horizont], np.array(erwartet)[im_horizont]), seed
        assert n > 50


# ---------------------------------------------------------------- 4. Rekursion über die freien Server

def rekursion(p, ank, s, gap, d):
    """Zweite Umsetzung: Ankunftsfolge, unbegrenzte Schlange. Beim Absenden steht der Beginn fest (Rekursion über die freien Server): beginn = max(früheste freie Zeit, jetzt).
    Keine Schlange, keine Bearbeitungsende-Ereignisse. Fassungen: drop (Alter beim Beginn > drop), wartende / alles / bis_beginn."""
    n = len(ank)
    ok = [False] * n
    versuche = [0] * n
    first = [float(x) for x in ank]
    ev = [(t, 0, i, 0) for i, t in enumerate(first)]
    heapify(ev)
    frei = [0.0] * p.c
    while ev:
        now, art, i, k = heappop(ev)
        if now > p.horizon:
            break
        if art == 0:                                                           # Absenden
            versuche[i] += 1
            frist = now + d[i][k]
            beginn = max(frei[0], now)
            zu_alt = p.drop is not None and beginn > now and beginn - now > p.drop
            weg = p.aufgeben in ("wartende", "alles", "bis_beginn") and beginn > frist
            if zu_alt or weg:
                heappush(ev, (frist, 1, i, k))
                continue
            ende = beginn + s[i][k]
            heapreplace(frei, min(ende, frist) if p.aufgeben == "alles" else ende)
            if p.aufgeben == "bis_beginn" or ende <= frist:
                heappush(ev, (ende, 2, i, k))
            else:
                heappush(ev, (frist, 1, i, k))
        elif art == 1:                                                         # Scheitern: Wiederholung planen
            if k >= p.r:
                continue
            t = now + gap[i][k]
            if p.G is not None and t > first[i] + p.G:
                continue
            heappush(ev, (t, 0, i, k + 1))
        elif p.G is None or now <= first[i] + p.G:                             # Erfolg
            ok[i] = True
    return np.array(ok), np.array(versuche)


def test_zweite_umsetzung_gleiche_erfolge_und_versuche_auf_200_zufallsinstanzen():
    abw = anfragen = 0
    fassungen = {}
    for inst in range(200):
        g = np.random.default_rng(np.random.SeedSequence([88, inst]))
        fassung = str(g.choice(["nichts", "wartende", "alles", "bis_beginn", "drop"]))
        D = float(g.choice([2.0, 5.0, 10.0]))
        G = [None, 3 * D, 10 * D][int(g.integers(0, 3))]
        p = Params(c=int(g.choice([1, 2, 3, 10])), rho=float(g.choice([0.5, 0.7, 0.9])), D=D, r=int(g.integers(0, 4)), delay=float(g.choice([0.1, 1.0, 10.0])),
                   factor=float(g.choice([1.0, 2.0])), mult=float(g.choice([1.0, 2.0, 3.0])), spike_len=float(g.choice([10.0, 40.0])), spike_start=50.0,
                   horizon=400.0, service=str(g.choice(["exp", "fest", "hyper"])), geduld=str(g.choice(["fest", "gleich", "exp"])), G=G,
                   aufgeben=fassung if fassung != "drop" else "nichts", drop=float(D - g.choice([0.0, 1.0])) if fassung == "drop" else None)
        z, l = lauf(p, inst)
        ok, vers = rekursion(p, z.ankuenfte, z.s, z.gap, z.d)
        anfragen += len(ok)
        abw += int((np.isfinite(l.done) != ok).sum()) + int((l.n_att != vers).sum())
        fassungen[fassung] = fassungen.get(fassung, 0) + 1
    assert set(fassungen) == {"nichts", "wartende", "alles", "bis_beginn", "drop"} and min(fassungen.values()) >= 20
    assert anfragen > 100000
    assert abw == 0


# ---------------------------------------------------------------- 5. Exakte Kette gegen Simulation

@pytest.mark.parametrize("lam,D,q,nu,K", [(0.6, 4.0, 0.75, 2.0, 3), (0.9, 6.0, 0.9, 1.0, 3)])
@pytest.mark.parametrize("regel", KT.REGELN)
def test_exakte_kette_gegen_simulation(regel, lam, D, q, nu, K):
    exakt = KT.kette(regel, lam, D, q, nu, K)
    sim = KT.simulation_zum_modell(regel, lam, D, q, nu, K, range(10), 12000.0)
    assert abs(sim["erfolg"] - exakt["erfolg"]) < max(0.01, 4 * sim["se_erfolg"]), (sim, exakt)
    assert abs(sim["versuche"] - exakt["versuche"]) < max(0.03, 4 * sim["se_versuche"]), (sim, exakt)


def test_kette_ordnet_die_regeln_wie_die_simulation():
    """Die Reihenfolge der Erfolgsanteile (fifo < lifo < drop < abbruch, beginn) folgt aus der Kette selbst; hier nur die Richtung bei hoher Last."""
    e = {r: KT.kette(r, 0.9, 6.0, 0.9, 1.0, 3)["erfolg"] for r in KT.REGELN}
    assert e["fifo"] < e["lifo"] < e["drop"] < e["abbruch"] <= e["beginn"] + 0.02


# ---------------------------------------------------------------- 6. Zweite Definition von „erholt“

def test_beide_definitionen_von_erholt_urteilen_gleich():
    gleich = n = 0
    for dauer in (10.0, 20.0, 35.0, 60.0, 90.0):
        for rho, r in ((0.5, 3), (0.7, 3), (0.7, 1), (0.9, 3)):
            p = Params(rho=rho, r=r, spike_len=dauer, beob=500.0)
            z, l = lauf(p, 17, sample=1.0)
            n += 1
            gleich += KZ.erholt_fenster(p, l) == KZ.erholt_schlange(p, l)
    assert gleich >= n - 1, (gleich, n)          # in einer Lage nahe der Grenze darf das Urteil knapp abweichen


# ---------------------------------------------------------------- Formeln der Demo gegen die Orakel-Rechnungen

@pytest.mark.parametrize("c,rho,D", [(1, 0.5, 4.0), (3, 0.7, 2.0), (5, 0.8, 1.5), (4, 0.75, 0.5), (2, 0.5, 3.0)])
def test_formel_der_demo_stimmt_mit_dem_phasentyp_ueberein(c, rho, D):
    import wds_formeln as F
    assert F.mmc_anteil_ueber(c, rho, D) == pytest.approx(verweilzeit_tail(c, rho, D), rel=1e-6)


@pytest.mark.parametrize("c,a", [(1, 0.5), (3, 2.7), (5, 5.5), (10, 7.0), (20, 15.0)])
def test_erlang_b_rekursion_gegen_die_poisson_summe(c, a):
    import wds_formeln as F
    assert F.erlang_b(c, a) == pytest.approx(erlang_b_summe(c, a), rel=1e-9)
