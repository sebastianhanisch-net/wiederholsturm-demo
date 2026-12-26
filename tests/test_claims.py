"""Claims: Jede Zahl der README steht hier. Zählungen („erholt in x von n Läufen“, „hängt in x von 27 Lagen“) exakt aus den vorgerechneten Tabellen (die `--check`-Stichprobe in
test_tabellen.py bindet sie an den Code), Mittelwerte mit Toleranz, Neu-Rechnen-Tests als Band (Zufallszahlen hängen an der C-Bibliothek, plattformabhängig nie exakt)."""

import pytest

import wds_evaluation as E
import wds_formeln as F
import wds_frozen as FZ
import wds_messung as M
from wds_engine import Params

REGELN = ["naiv", "ohne Wiederholungen", "Warteraum 50", "Verwerfen ohne Reserve", "Verwerfen mit Reserve 1", "Verwerfen mit Reserve 3", "neueste zuerst",
          "wartende Aufgegebene entfernen", "auch die laufende Bearbeitung beenden", "Zeitlimit nur bis Beginn"]


# ---------------------------------------------------------------- Grundfall (20 Zufalls-Seeds, 10 Server, Last 70 %, Zeitlimit 10 s, 3 Wiederholungen nach 0,1 s, x2 für 60 s)

@pytest.mark.parametrize("regel,erholt", [("naiv", 0), ("ohne Wiederholungen", 20), ("Warteraum 50", 20), ("Verwerfen ohne Reserve", 0), ("Verwerfen mit Reserve 1", 20),
                                          ("Verwerfen mit Reserve 3", 20), ("neueste zuerst", 20), ("wartende Aufgegebene entfernen", 0),
                                          ("auch die laufende Bearbeitung beenden", 20), ("Zeitlimit nur bis Beginn", 20)])
def test_grundfall_zaehlung_erholt(regel, erholt):
    z = FZ.grundfall_regel(regel)
    assert z["n"] == 20 and z["erholt"] == erholt


@pytest.mark.parametrize("regel,verloren", [("naiv", 4727), ("ohne Wiederholungen", 866), ("Warteraum 50", 190), ("Verwerfen mit Reserve 1", 277), ("Verwerfen mit Reserve 3", 77),
                                            ("neueste zuerst", 111), ("auch die laufende Bearbeitung beenden", 38), ("Zeitlimit nur bis Beginn", 37)])
def test_grundfall_verlorene_anfragen_im_mittel(regel, verloren):
    assert FZ.grundfall_regel(regel)["verloren"] == pytest.approx(verloren, abs=1.0)


def test_grundfall_gekippt_vier_versuche_je_anfrage_und_b_gleich_verwerfen_ohne_reserve():
    assert FZ.grundfall_regel("naiv")["versuche_spaet"] == pytest.approx(4.0)
    assert FZ.grundfall_regel("naiv")["anteil"] == pytest.approx(0.938, abs=0.001)
    assert FZ.grundfall_regel("wartende Aufgegebene entfernen")["verloren"] == FZ.grundfall_regel("Verwerfen ohne Reserve")["verloren"]


def test_grundfall_neu_gerechnet_richtung_und_band():
    """Neu gerechnet an 5 Zufalls-Seeds (nicht die Zählung der Tabelle): Richtung der Hauptaussage, Mittel als Band."""
    p = Params()
    ergebnisse = [E.rechne(p, s) for s in range(3000, 3005)]
    assert not any(e.erholt for e in ergebnisse)
    assert sum(e.verloren for e in ergebnisse) / 5 == pytest.approx(4727, rel=0.08)
    assert all(e.versuche_spaet == pytest.approx(4.0, abs=0.01) for e in ergebnisse)
    ohne = [E.rechne(p.mit(r=0), s) for s in range(3000, 3005)]
    assert all(e.erholt for e in ohne) and sum(e.verloren for e in ohne) / 5 == pytest.approx(866, rel=0.15)


# ---------------------------------------------------------------- Voraussetzung (27 Lagen mal 3 Verteilungen, je 5 Zufalls-Seeds)

@pytest.mark.parametrize("service,aufgeben,haengt", [("exp", "nichts", 27), ("fest", "nichts", 27), ("hyper", "nichts", 27),
                                                     ("exp", "wartende", 23), ("fest", "wartende", 25), ("hyper", "wartende", 19),
                                                     ("exp", "alles", 0), ("fest", "alles", 21), ("hyper", "alles", 0),
                                                     ("exp", "bis_beginn", 0), ("fest", "bis_beginn", 0), ("hyper", "bis_beginn", 0)])
def test_voraussetzung_raster_haengt(service, aufgeben, haengt):
    assert FZ.vz_haengt(service, aufgeben) == (haengt, 27)


@pytest.mark.parametrize("service,aufgeben,erholt", [("exp", "nichts", 0), ("exp", "wartende", 0), ("exp", "alles", 20), ("exp", "bis_beginn", 20), ("fest", "alles", 0),
                                                     ("fest", "bis_beginn", 20), ("hyper", "alles", 20), ("hyper", "bis_beginn", 20), ("fest", "nichts", 0)])
def test_voraussetzung_grundfall_zaehlung(service, aufgeben, erholt):
    assert FZ.vz_grundfall(service, aufgeben)["erholt"] == erholt


def test_voraussetzung_abbruch_hilft_bei_exponentieller_dauer_und_nicht_bei_fester():
    """Handrechnung zur Begründung: Restzeit R, Erfolg 1 - e^-R, belegte Zeit E[min(S, R)] = 1 - e^-R (exponentiell); bei fester Dauer 1 null Erfolge für R < 1."""
    import math
    for R in (0.1, 0.5, 2.0):
        erfolg = 1 - math.exp(-R)
        belegt = sum(min(s, R) * math.exp(-s) * 1e-4 for s in [i * 1e-4 for i in range(1, 400000)])        # Integral von min(s, R) e^-s ds
        assert belegt == pytest.approx(erfolg, abs=2e-3)
    assert FZ.vz_grundfall("exp", "alles")["erholt"] == 20 and FZ.vz_grundfall("fest", "alles")["erholt"] == 0


# ---------------------------------------------------------------- Raster der Server-Regeln (162 Lagen, je 5 Zufalls-Seeds)

@pytest.mark.parametrize("teil,regel,verhindert,gekippt", [("a", "Warteraum", 158, 0), ("a", "Verwerfen", 161, 1), ("a", "neueste zuerst", 160, 0), ("a", "ohne Wiederholungen", 154, 4),
                                                           ("a", "naiv", 0, 160), ("b", "Warteraum", 160, 1), ("b", "Verwerfen", 159, 1), ("b", "neueste zuerst", 162, 0)])
def test_raster_zaehlung(teil, regel, verhindert, gekippt):
    z = FZ.raster_zaehlung(teil, regel)
    assert z["lagen"] == 162 and z["verhindert"] == verhindert and z["gekippt"] == gekippt


@pytest.mark.parametrize("teil,regel,median_prozent", [("a", "Warteraum", 6.0), ("a", "Verwerfen", 3.1), ("a", "neueste zuerst", 4.2), ("a", "ohne Wiederholungen", 25.4),
                                                       ("b", "Warteraum", 1.3), ("b", "Verwerfen", 0.64), ("b", "neueste zuerst", 0.81)])
def test_raster_median_der_anfragen_ohne_erfolg(teil, regel, median_prozent):
    assert 100 * FZ.raster_zaehlung(teil, regel)["median"] == pytest.approx(median_prozent, abs=0.06)


def test_raster_jede_server_regel_in_allen_lagen_besser_als_naiv_und_mindestens_150_von_162():
    for regel in ("Warteraum", "Verwerfen", "neueste zuerst"):
        assert FZ.raster_zaehlung("a", regel)["verhindert"] >= 150
        assert FZ.raster_vergleich("a", regel, "naiv")["besser"] == 162


# ---------------------------------------------------------------- Dosis, Versorgung, Streuung, ohne Ansturm

def test_dosisgrenze_innerhalb_einer_stufe_in_9_von_11_lagen():
    assert FZ.dosis_innerhalb() == (9, 11)
    ausser = {(z["c"], z["D"]): z["stufe"] for z in FZ.dosis_zeilen() if abs(z["stufe"]) > 1}
    assert ausser == {(10, 3): -10, (3, 10): -2}


def test_s_stern_im_grundfall_ist_25_und_gemessen_28_75():
    assert F.s_stern(10, 10.0, 0.7, 2.0) == pytest.approx(25.0)
    z = next(z for z in FZ.dosis_zeilen() if (z["c"], z["D"], z["rho"], z["mult"]) == (10, 10, 0.7, 2.0))
    assert z["gemessen"] == pytest.approx(25.0 * 1.15, abs=1e-6) and z["laeufe"] == 20


@pytest.mark.parametrize("r,rho,lam,erholt,median", [(1, 0.3, 0.6, 10, 225), (1, 0.45, 0.9, 10, 2535), (2, 0.3, 0.9, 10, 1630),
                                                     (1, 0.55, 1.1, 0, None), (2, 0.45, 1.35, 0, None), (3, 0.3, 1.2, 0, None)])
def test_versorgung(r, rho, lam, erholt, median):
    z = next(z for z in FZ.versorgung_zeilen() if z["r"] == r and z["rho"] == rho)
    assert z["lam_r_c"] == pytest.approx(lam) == pytest.approx(F.versorgung(10, rho, r)) and z["erholt"] == erholt and z["n"] == 10
    if median is None:
        assert z["median"] is None
    else:
        assert z["median"] == pytest.approx(median, abs=5.0)


def test_ein_lauf_entscheidet_an_der_dosisgrenze_nicht():
    assert [(FZ.streuung(d)["erholt"], FZ.streuung(d)["n"]) for d in (20.0, 25.0, 30.0, 60.0)] == [(146, 200), (82, 200), (33, 200), (0, 200)]


def test_knappes_zeitlimit_kippt_ohne_ansturm():
    assert [(FZ.ohne_ansturm(D)["nicht_zusammengebrochen"], FZ.ohne_ansturm(D)["n"]) for D in (3.0, 5.0, 10.0)] == [(3, 20), (20, 20), (20, 20)]


def test_karte_grundfall_zellen():
    k = FZ.karte(0.7, 3)
    zeile = k["erholt"][k["faktoren"].index(2.0)]
    assert zeile == [20, 15, 7, 2, 0, 0] and k["n"] == 20
    assert FZ.karte(0.7, 1)["erholt"][1] == [20, 15, 7, 2, 0, 0]
    assert FZ.karte(0.9, 3)["erholt"][2] == [0] * 6 and FZ.karte(0.5, 3)["erholt"][0] == [20] * 6


# ---------------------------------------------------------------- Kundenseite

def test_kundenseite_gesamtgeduld_drei_d_kein_nennenswerter_gewinn():
    ohne = FZ.kunde_zeile(3, "ohne Wiederholungen")["verloren"]
    assert [round(x) for x in ohne] == [66, 244, 983, 1893]
    for regel in ("Kundenregel, abgestimmt bei Dosis 1,2", "Kundenregel, abgestimmt bei Dosis 2,4"):
        z = FZ.kunde_zeile(3, regel)
        assert all(v > 0.9 * o for v, o in zip(z["verloren"], ohne)) and z["erholt"] == [20] * 4


def test_grundabstand_30_d_ist_im_suchraum_und_in_einer_gewaehlten_regel():
    """README: Die bei G = 10 D und Dosis 2,4 abgestimmte Regel benutzt den Grundabstand 30 D (300 s) mit einer Wiederholung."""
    assert 30.0 in M.KUNDE_ABSTAENDE
    z = FZ.kunde_zeile(10, "Kundenregel, abgestimmt bei Dosis 2,4")
    assert (z["kw"]["delay"], z["kw"]["r"]) == (300.0, 1)


def test_kundenseite_gesamtgeduld_zehn_d_gewinnt_klein_und_kippt_gross():
    z = FZ.kunde_zeile(10, "Kundenregel, abgestimmt bei Dosis 1,2")
    assert round(z["verloren"][0]) == 40 and z["erholt"] == [20, 19, 0, 0]
    z = FZ.kunde_zeile(10, "Kundenregel, abgestimmt bei Dosis 2,4")
    assert z["erholt"] == [20] * 4 and abs(z["verloren"][2] - FZ.kunde_zeile(10, "ohne Wiederholungen")["verloren"][2]) < 25
    assert FZ.kunde_zeile(10, "nur Zurückweichen (3 Wiederholungen, 10 D, verdoppelnd)")["erholt"] == [20, 17, 0, 0]


def test_kundenseite_naive_webseite_und_server_regeln():
    assert FZ.kunde_zeile(3, "naiv (3 Wiederholungen, 0,01 D)")["erholt"] == [10, 2, 0, 0] and FZ.kunde_zeile(10, "naiv (3 Wiederholungen, 0,01 D)")["erholt"] == [10, 1, 0, 0]
    for regel in ("Warteraum 0,5 c D, Abstand 0,01 D", "Verwerfen mit Reserve 3, Abstand 0,01 D", "neueste zuerst, Abstand 0,01 D"):
        assert FZ.kunde_zeile(10, regel)["erholt"] == [20] * 4
    assert [round(x) for x in FZ.kunde_zeile(10, "Warteraum 0,5 c D, Abstand 0,01 D")["verloren"]] == [45, 87, 225, 394]
    assert [round(x) for x in FZ.kunde_zeile(10, "Verwerfen mit Reserve 3, Abstand 0,01 D")["verloren"]] == [0, 5, 93, 269]
    assert [round(x) for x in FZ.kunde_zeile(10, "neueste zuerst, Abstand 0,01 D")["verloren"]] == [4, 22, 124, 271]


def test_kurze_warteschlange_hilft_auch_ohne_wiederholungen():
    mit = FZ.kunde_zeile(10, "ohne Wiederholungen, Warteraum 0,5 c D")["verloren"]
    ohne = FZ.kunde_zeile(10, "ohne Wiederholungen")["verloren"]
    assert [round(x) for x in mit] == [46, 86, 218, 382] and all(m < 0.8 * o for m, o in zip(mit, ohne))


# ---------------------------------------------------------------- Zufälliges und falsch geschätztes Zeitlimit, Normalbetrieb, Gesamtgeduld

def test_zufaelliges_zeitlimit():
    assert FZ.geduld_zeile("Verwerfen, Alter > 7")["exp"]["erholt"] == 0 and FZ.geduld_zeile("Verwerfen, Alter > 7")["gleich"]["erholt"] == 20
    assert FZ.geduld_zeile("Verwerfen, Alter > 3")["exp"]["erholt"] == 20 and round(FZ.geduld_zeile("Verwerfen, Alter > 3")["exp"]["verloren"]) == 445
    assert FZ.geduld_zeile("neueste zuerst")["exp"]["erholt"] == 20 and round(FZ.geduld_zeile("neueste zuerst")["exp"]["verloren"]) == 159
    assert FZ.geduld_zeile("Warteraum 50")["exp"]["erholt"] == 19 and FZ.geduld_zeile("ohne Wiederholungen")["exp"]["erholt"] == 16


def test_falsch_geschaetztes_zeitlimit():
    d = FZ.falsch_zeile("neueste zuerst")
    assert d["D"] == [3.0, 5.0, 7.0, 10.0, 15.0, 30.0] and d["erholt"] == [20] * 6
    assert FZ.falsch_zeile("Warteraum 50")["erholt"] == [0, 20, 20, 20, 20, 20]
    assert FZ.falsch_zeile("Verwerfen, Alter > 7")["erholt"] == [0, 0, 0, 20, 20, 20] and FZ.falsch_zeile("naiv")["erholt"] == [0] * 6


def test_normalbetrieb_preis_der_regeln():
    assert FZ.normal_zeile(0.9, "neueste zuerst")["quantil999"] == pytest.approx(25.3, abs=0.1)
    assert FZ.normal_zeile(0.9, "Ankunftsfolge, unbegrenzt")["quantil999"] == pytest.approx(8.4, abs=0.1)
    assert FZ.normal_zeile(0.9, "neueste zuerst")["median"] < FZ.normal_zeile(0.9, "Ankunftsfolge, unbegrenzt")["median"]
    assert FZ.normal_zeile(0.7, "neueste zuerst")["quantil999"] == pytest.approx(7.9, abs=0.1)
    ohne = FZ.normal_zeile(0.95, "Ankunftsfolge, unbegrenzt")
    assert ohne["ohne_erfolg"] == pytest.approx(0.41, abs=0.005) and ohne["zusammengebrochen"] == 1 and ohne["laeufe"] == 20
    for regel in ("Warteraum 50", "Verwerfen, Alter > 7", "neueste zuerst"):
        assert 0.002 <= FZ.normal_zeile(0.95, regel)["ohne_erfolg"] <= 0.0036


def test_gesamtgeduld_rangfolge_und_definition():
    g = {r: FZ.gesamtgeduld_zeile(r) for r in ("Warteraum 50, Abstand 0,01 D", "Verwerfen, Alter > 7, Abstand 0,01 D", "neueste zuerst, Abstand 0,01 D")}
    w, v, n = (g[k]["1|verhalten"] for k in g)
    assert (round(w), round(v), round(n)) == (189, 185, 223)
    assert [round(g[k]["5|verhalten"]) for k in g] == [189, 70, 104]
    ohne = FZ.gesamtgeduld_zeile("ohne Wiederholungen, unbegrenzte Schlange")
    assert ohne["1|verhalten"] == ohne["1|nachtraeglich"] == pytest.approx(855.7, abs=0.1)
    assert FZ.gesamtgeduld_zeile("Verwerfen, Alter > 7, Abstand 0,01 D")["1|nachtraeglich"] > 2 * FZ.gesamtgeduld_zeile("Verwerfen, Alter > 7, Abstand 0,01 D")["1|verhalten"]
    # Verwerfen bei G = D: nachträglich 391, als Verhalten 185; Warteschlange und G = 5 D nahezu oder ganz gleich
    v = FZ.gesamtgeduld_zeile("Verwerfen, Alter > 7, Abstand 0,01 D")
    assert (round(v["1|nachtraeglich"]), round(v["1|verhalten"]), round(v["5|nachtraeglich"]), round(v["5|verhalten"])) == (391, 185, 70, 70)
    w = FZ.gesamtgeduld_zeile("Warteraum 50, Abstand 0,01 D")
    assert abs(w["1|nachtraeglich"] - w["1|verhalten"]) < 5 and w["2|nachtraeglich"] == pytest.approx(w["2|verhalten"], abs=0.1)


def test_kundenseite_readme_bereiche_und_eigene_abstimmdosis():
    ohne = FZ.kunde_zeile(3, "ohne Wiederholungen")["verloren"]
    regeln = [FZ.kunde_zeile(3, r)["verloren"] for r in ("Kundenregel, abgestimmt bei Dosis 1,2", "Kundenregel, abgestimmt bei Dosis 2,4")]
    for i, (lo, hi) in enumerate([(61, 66), (263, 265), (1008, 1013), (1918, 1924)]):
        assert lo <= min(round(r[i]) for r in regeln) and max(round(r[i]) for r in regeln) <= hi
    assert all(r[i] > o for r in regeln for i, o in enumerate(ohne) if i >= 1) and all(r[i] <= 1.08 * ohne[i] + 1 for r in regeln for i in range(1, 4))
    z = FZ.kunde_zeile(10, "Kundenregel, abgestimmt bei Dosis 1,2")
    assert (round(z["verloren"][1]), round(FZ.kunde_zeile(10, "ohne Wiederholungen")["verloren"][1])) == (571, 244)
    # Wiederholungen nach mehr als G = 100 s entfallen: Zeitlimit 10 s plus Abstand bis 90 s von 0 bis 200 s
    assert (100.0 - 10.0) / 200.0 == 0.45


def test_last_95_ohne_regel_streuung_je_lauf():
    import wds_messung as M
    p = Params(rho=0.95, mult=1.0, spike_len=0.0, horizon=3000.0)
    anteile = [M._normal_eins((p, s))[1] for s in M.SEEDS_NORMAL]
    assert sum(a > 0.25 for a in anteile) == 12 and sum(a < 0.001 for a in anteile) == 6 and max(anteile) == pytest.approx(1.0)
    assert sum(anteile) / len(anteile) == pytest.approx(0.41, abs=0.005)
