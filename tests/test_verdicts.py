"""Verdikte: reine Funktionen (Art, Text). Schwellen, jede Zahl im Text an handgesetzten Werten, Voraussetzung in jedem Text, „In diesem Lauf (Zufalls-Seed s)“ bei Lauf-Verdikten."""

import numpy as np
import pytest

import wds_evaluation as E
from wds_engine import Params


def erg(erholt=True, verloren=100, anteil=0.05, spaet=1.0, zeit=0.0, vergeblich=0.3, rest_n=0, rest_median=float("nan"), rest_rechtzeitig=float("nan")):
    z = np.arange(0.0, 50.0, 10.0)
    return E.Ergebnis(erholt=erholt, verloren=verloren, anteil=anteil, versuche_spaet=spaet, erholungszeit=zeit, vergeblich=vergeblich, t=z, erfolg=np.ones(5),
                      versuche=np.ones(5), schlange_t=z, schlange=np.zeros(5), rest_n=rest_n, rest_median=rest_median, rest_rechtzeitig=rest_rechtzeitig)


P = Params()           # Ansturm 100 bis 160 s, Fensterende 760 s
VZ = "Zeitlimit läuft bis zur Antwort"


def pruefe_arten(art):
    assert art in ("success", "info", "warning", "error")


# ---------------------------------------------------------------- Kernfragen

def test_erholt_ja_nein_und_ohne_ansturm():
    art, t = E.verdict_erholt(P, 11, erg(True, zeit=40.0), None)
    assert art == "success" and "Zufalls-Seed 11" in t and "nach 40 s" in t and "t = 160 s" in t and VZ in t
    art, t = E.verdict_erholt(P, 11, erg(True, zeit=0.0), None)
    assert art == "success" and "sofort" in t
    art, t = E.verdict_erholt(P, 12, erg(False, spaet=3.9), erg(True))
    assert art == "warning" and "3,9 Versuche" in t and "t = 760 s" in t and "Ohne Wiederholungen erholt sich dieselbe Lage" in t and VZ in t
    art, t = E.verdict_erholt(P, 12, erg(False), erg(False))
    assert "Auch ohne Wiederholungen erholt sich diese Lage nicht" in t
    art, t = E.verdict_erholt(P.mit(spike_len=0.0), 3, erg(True), None)
    assert art == "info" and "keinen Ansturm" in t
    art, t = E.verdict_erholt(P.mit(spike_len=0.0), 3, erg(False), None)
    assert art == "warning" and "auch ohne Ansturm" in t and "S*" in t


def test_erholt_nennt_die_fassung_der_voraussetzung():
    assert "nicht erfüllt" in E.verdict_erholt(P.mit(aufgeben="bis_beginn"), 1, erg(True), None)[1]
    assert "abgeschwächt" in E.verdict_erholt(P.mit(aufgeben="alles"), 1, erg(True), None)[1]
    assert "bei fester Bearbeitungszeit die angefangene Arbeit verloren" in E.verdict_erholt(P.mit(aufgeben="alles", service="fest"), 1, erg(False), None)[1]
    assert "wartende Aufgegebene zu entfernen reicht meist nicht" in E.verdict_erholt(P.mit(aufgeben="wartende"), 1, erg(False), None)[1]


def test_verloren_drei_faelle_und_zahlen():
    art, t = E.verdict_verloren(P, 7, erg(False, 4627, 0.9221), erg(True, 866, 0.19))
    assert art == "warning" and "4.627" in t and "866" in t and "92,2 %" in t and "19,0 %" in t and "5,3-Fache" in t and "Zufalls-Seed 7" in t
    assert "t = 100 s" in t and "t = 760 s" in t
    art, t = E.verdict_verloren(P, 7, erg(True, 40), erg(True, 866))
    assert art == "success" and "weniger" in t
    art, t = E.verdict_verloren(P, 7, erg(True, 0), erg(True, 0))
    assert art == "info" and "gleich viele" in t
    assert "Fache" not in E.verdict_verloren(P, 7, erg(False, 10), erg(True, 0))[1]       # keine Division durch null


def test_ursache_vier_faelle():
    assert "entscheidet der Server" in E.verdict_ursache(P, 1, erg(True), erg(True), erg(False))[1]
    assert "keine nötig" in E.verdict_ursache(P, 1, erg(True), erg(True), erg(True))[1]
    art, t = E.verdict_ursache(P, 1, erg(False), erg(True), erg(False))
    assert art == "warning" and "Wiederholungen der Webseite" in t and VZ in t
    assert "zu groß" in E.verdict_ursache(P, 1, erg(False), erg(False), erg(False))[1]


# ---------------------------------------------------------------- Reiter 1

def test_ansturm_zaehlungen():
    art, t = E.verdict_ansturm((0, 20, 20), (25.0, 82, 200))
    assert art == "warning" and "0 von 20 Läufen, ohne Wiederholungen 20 von 20" in t and "25 s Ansturm erholen sich 82 von 200" in t and VZ in t
    art, t = E.verdict_ansturm((20, 20, 20), None)
    assert art == "info"
    art, t = E.verdict_ansturm(None, None)
    assert art == "info" and "keine vorgerechnete Messung" in t and "10 Läufe" in t


GRUND = {"nichts": dict(erholt=0, n=20), "wartende": dict(erholt=0, n=20), "alles_exp": dict(erholt=20, n=20), "alles_fest": dict(erholt=0, n=20), "bis": dict(erholt=20, n=20)}


def test_voraussetzung_vier_fassungen():
    art, t = E.verdict_voraussetzung("nichts", "exp", GRUND["nichts"], (27, 27))
    assert art == "warning" and "0 von 20" in t and "27 von 27" in t and "A:" in t
    art, t = E.verdict_voraussetzung("wartende", "exp", GRUND["wartende"], (23, 27))
    assert art == "warning" and "reicht bei exponentieller Bearbeitungszeit meist nicht" in t and "23 von 27" in t
    art, t = E.verdict_voraussetzung("alles", "exp", GRUND["alles_exp"], (0, 27))
    assert art == "success" and "20 von 20" in t and "0 von 27" in t
    art, t = E.verdict_voraussetzung("alles", "fest", GRUND["alles_fest"], (21, 27))
    assert art == "warning" and "fester Bearbeitungszeit" in t and "21 von 27" in t and "abgebrochene Arbeit ist hier verloren" in t
    art, t = E.verdict_voraussetzung("bis_beginn", "hyper", GRUND["bis"], (0, 27))
    assert art == "success" and "nicht erfüllt" in t and "stark schwankender" in t


def test_voraussetzung_lauf_satz():
    s = E.satz_voraussetzung_lauf(11, erg(False, 4627, vergeblich=0.857), "wartende")
    assert "Zufalls-Seed 11" in s and "Fassung B" in s and "erholt sich nicht" in s and "85,7 %" in s and "4.627" in s
    assert "erholt sich Fassung D" in E.satz_voraussetzung_lauf(1, erg(True), "bis_beginn")


# ---------------------------------------------------------------- Reiter 2

def test_wann_faelle():
    p = P.mit(r=3)                                                   # λ = 7, Spitze 14, S* = 25, λ (r + 1) = 28
    art, t = E.verdict_wann(p, 25.0, 2.8, (0, 20), None, None)
    assert art == "warning" and "28,0 je Sekunde" in t and "schaffen 10" in t and "über der Näherung S* = 25,0 s" in t and "0 von 20" in t and VZ in t
    art, t = E.verdict_wann(p.mit(spike_len=20.0), 25.0, 2.8, None, None, None)
    assert art == "info" and "unter der Näherung" in t and "In der vorgerechneten Karte" not in t
    art, t = E.verdict_wann(p.mit(r=1, rho=0.3), 25.0, 0.6, None, (1.9, 21.1), None)
    assert art == "success" and "unter c = 10" in t and "langsam" in t and "2- bis 21-Fache" in t
    art, t = E.verdict_wann(p, None, 2.8, None, None, None)
    assert art == "info" and "kein Rückstau" in t
    art, t = E.verdict_wann(p.mit(D=3.0), 7.5, 2.8, None, None, (3, 20))
    assert "17 von 20 Läufen zusammen" in t and "S* gilt dort nicht" in t
    assert "zusammen" not in E.verdict_wann(p.mit(D=3.0), 7.5, 2.8, None, None, (20, 20))[1]
    assert "zusammen" not in E.verdict_wann(p, 25.0, 2.8, None, None, (3, 20))[1]                 # nur bei Zeitlimit höchstens 5 s


# ---------------------------------------------------------------- Reiter 3

def test_bremsen_lauf_schwellen():
    art, t = E.verdict_bremsen_lauf(4, erg(True, 38), erg(True, 58), erg(False, 5000), 1)
    assert art == "success" and "38 verlorene" in t and "58" in t and "5.000" in t and "Zufalls-Seed 4" in t
    assert E.verdict_bremsen_lauf(4, erg(True, 89), erg(True, 100), erg(False, 5000), 1)[0] == "success"          # unter 90 % der Verluste von „niemand lädt neu“
    assert E.verdict_bremsen_lauf(4, erg(True, 90), erg(True, 100), erg(False, 5000), 1)[0] == "info"             # genau 90 % ist gleichauf
    assert E.verdict_bremsen_lauf(4, erg(True, 109), erg(True, 100), erg(False, 5000), 1)[0] == "info"
    art, t = E.verdict_bremsen_lauf(4, erg(False, 5000), erg(True, 58), erg(False, 5000), 3)
    assert art == "warning" and "nicht erholt" in t and "Verzicht auf Wiederholungen besser" in t
    assert E.verdict_bremsen_lauf(4, erg(True, 58), erg(True, 58), erg(False, 5000), 0)[0] == "info"


def test_bremsen_tabelle_gewinn_und_kippen():
    ohne = [66.2, 244.2, 983.4, 1893.2]
    regeln = {"Kundenregel, abgestimmt bei Dosis 1,2": [40.1, 571.4, 5061.2, 5341.9], "Kundenregel, abgestimmt bei Dosis 2,4": [61.5, 242.5, 1004.0, 1918.3]}
    erholt = {"Kundenregel, abgestimmt bei Dosis 1,2": [20, 19, 0, 0], "Kundenregel, abgestimmt bei Dosis 2,4": [20, 20, 20, 20]}
    art, t = E.verdict_bremsen_tabelle(10.0, ohne, regeln, erholt)
    assert art == "warning" and "G = 10 D" in t and "gewinnt bei Dosis 0,8 (40 statt 66)" in t and "kippt bei Dosis 1,2 (19 von 20 erholt), Dosis 2,4 (0 von 20 erholt)" in t
    assert "abgestimmt bei Dosis 2,4: kein nennenswerter Gewinn" in t and "Mittelwert" in t and VZ in t
    art, t = E.verdict_bremsen_tabelle(3.0, ohne, {"Kundenregel A": [60.9, 263.1, 1012.6, 1923.5]}, {"Kundenregel A": [20, 20, 20, 20]})
    assert art == "info" and "kein nennenswerter Gewinn" in t and "G = 3 D" in t and "gewinnt" not in t
    # genau 10 % Verlust weniger zählt noch nicht als Gewinn
    art, t = E.verdict_bremsen_tabelle(3.0, [100.0, 100.0, 100.0, 100.0], {"A": [90.0, 89.9, 100.0, 100.0]}, {"A": [20] * 4})
    assert "gewinnt bei Dosis 1,2 (90 statt 100)" in t and "Dosis 0,8 (90" not in t


def test_regeln_lauf_faelle():
    namen = ["ohne Regel", "Warteschlange", "Verwerfen", "neueste zuerst"]
    art, t = E.verdict_regeln_lauf(P, 5, {n: erg(n != "ohne Regel") for n in namen})
    assert art == "success" and "mit: Warteschlange, Verwerfen, neueste zuerst; nicht mit: ohne Regel" in t and "Zufalls-Seed 5" in t and VZ in t
    art, t = E.verdict_regeln_lauf(P, 5, {n: erg(True) for n in namen})
    assert art == "info" and "keine Regel am Server nötig" in t
    art, t = E.verdict_regeln_lauf(P, 5, {n: erg(False) for n in namen})
    assert art == "warning" and "bei keiner" in t
    assert "keinen Ansturm" in E.verdict_regeln_lauf(P.mit(spike_len=0.0), 5, {n: erg(True) for n in namen})[1]


def test_raster_grenzen_warteraum_rangfolge_texte():
    z = {"Warteraum": dict(lagen=162, verhindert=158, gekippt=1, median=0.057, groesster=0.3), "ohne Wiederholungen": dict(lagen=162, verhindert=154, gekippt=4, median=0.264, groesster=0.5)}
    art, t = E.verdict_regeln_raster(z, "0,01 D")
    assert art == "info" and "in 158 von 162 Lagen kein Hängen" in t and "5,7 %" in t and "26,4 %" in t and "0,01 D" in t and "Grundfall abgestimmt" in t
    art, t = E.verdict_regeln_grenzen(dict(verwerfen_exp=0, lifo_exp=20), dict(warteraum_3=0, verwerfen_3=0, lifo_3=20), dict(ohne=9.4, lifo=26.6))
    assert "erholt Verwerfen bei Alter über 7 s in 0 von 20 Läufen, neueste zuerst in 20 von 20" in t and "Warteraum 50 in 0 von 20 Läufen" in t
    assert "26,6 s gegen 9,4 s" in t and VZ in t
    art, t = E.verdict_warteraum_ohne_wiederholung([66.2, 244.2, 983.4, 1893.2], [46.5, 85.8, 217.6, 381.6])
    assert "66 / 244 / 983 / 1.893" in t and "47 / 86 / 218 / 382" in t and "Dosis 0,8 / 1,2 / 2,4 / 4,0" in t
    art, t = E.verdict_rangfolge({1.0: {"Warteraum": 205.0, "Verwerfen": 206.0, "neueste zuerst": 234.0}, 5.0: {"Warteraum": 206.0, "Verwerfen": 85.0, "neueste zuerst": 119.0}})
    assert "G = 1 D: Warteraum 205, Verwerfen 206, neueste zuerst 234" in t and "vorn Warteraum (praktisch gleichauf: Verwerfen)" in t and "G = 5 D" in t and "vorn Verwerfen. Eine Rangfolge" in t


# ---------------------------------------------------------------- Reiter 4

def test_verwerfen_faelle():
    nach = {0.0: erg(False, rest_n=1200, rest_median=0.04, rest_rechtzeitig=0.055), 1.0: erg(False, rest_n=900, rest_median=0.7, rest_rechtzeitig=0.4),
            3.0: erg(True, rest_n=800, rest_median=3.1, rest_rechtzeitig=0.95), 5.0: erg(True)}
    art, t = E.verdict_verwerfen(P, 9, nach)
    assert art == "success" and "0,04 s Restzeit" in t and "5,5 % davon" in t and "1200 Beginne" in t and "Erst mit einer Reserve von 3 s" in t and "3, 5 s" in t and "Zufalls-Seed 9" in t
    art, t = E.verdict_verwerfen(P, 9, {m: erg(False, rest_n=10, rest_median=1.0, rest_rechtzeitig=0.5) for m in (0.0, 1.0)})
    assert art == "warning" and "Bei keiner der gezeigten Reserven" in t
    art, t = E.verdict_verwerfen(P, 9, {m: erg(True) for m in (0.0, 1.0)})
    assert art == "info" and "schon ohne Reserve" in t
    assert "keinen Ansturm" in E.verdict_verwerfen(P.mit(spike_len=0.0), 9, nach)[1]


# ---------------------------------------------------------------- alle Verdikte

def test_jedes_verdikt_nennt_die_voraussetzung_und_hat_eine_gueltige_art():
    namen = ["ohne Regel", "Warteschlange"]
    alle = [E.verdict_erholt(P, 1, erg(), None), E.verdict_erholt(P.mit(spike_len=0.0), 1, erg(), None), E.verdict_verloren(P, 1, erg(), erg()),
            E.verdict_ursache(P, 1, erg(), erg(), erg()), E.verdict_ansturm(None, None), E.verdict_voraussetzung("bis_beginn", "exp", dict(erholt=20, n=20), (0, 27)),
            E.verdict_wann(P, None, 2.8, None, None, None), E.verdict_wann(P, 25.0, 0.5, None, None, None), E.verdict_bremsen_lauf(1, erg(), erg(), erg(), 3),
            E.verdict_bremsen_tabelle(3.0, [1.0] * 4, {"A": [1.0] * 4}, {"A": [20] * 4}), E.verdict_regeln_lauf(P, 1, {n: erg() for n in namen}),
            E.verdict_verwerfen(P, 1, {0.0: erg()}), E.verdict_rangfolge({1.0: {"a": 1.0, "b": 2.0}}),
            E.verdict_warteraum_ohne_wiederholung([1.0] * 4, [1.0] * 4)]
    for art, text in alle:
        pruefe_arten(art)
        assert "Voraussetzung" in text, text


def test_lauf_verdikte_beginnen_mit_dem_zufalls_seed_oder_nennen_ihn():
    for art, text in (E.verdict_erholt(P, 77, erg(), None), E.verdict_verloren(P, 77, erg(), erg()), E.verdict_ursache(P, 77, erg(), erg(), erg()),
                      E.verdict_bremsen_lauf(77, erg(), erg(), erg(), 3), E.verdict_regeln_lauf(P, 77, {"a": erg()}), E.verdict_verwerfen(P, 77, {0.0: erg()})):
        assert "In diesem Lauf (Zufalls-Seed 77)" in text, text


def test_formatierung_dezimalkomma_und_tausenderpunkt():
    assert E.de(3.25, 2) == "3,25" and E.ganz(1234567) == "1.234.567" and E.ganz(999) == "999"
