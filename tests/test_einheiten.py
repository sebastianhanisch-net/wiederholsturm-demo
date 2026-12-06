"""Einheiten mit Mini-Instanzen von Hand: Zufall, Kennzahlen, Formeln, Kette, Engine-Zweige, Übersetzung der Einstellungen."""

import numpy as np
import pytest

import wds_constants as C
import wds_evaluation as E
import wds_formeln as F
import wds_kennzahlen as KZ
import wds_kette as KT
from wds_engine import Lauf, Params, ende_fenster, horizont, marge, simuliere
from wds_zufall import HYPER_Q, ziehe


def lauf_aus(first, done, n_att=None, **kw):
    first = np.array(first, dtype=float)
    return Lauf(first=first, done=np.array(done, dtype=float), n_att=np.ones(len(first), dtype=int) if n_att is None else np.array(n_att),
                arbeit=0.0, nuetzlich=0.0, belegt=0.0, abgewiesen=0, **kw)


# ---------------------------------------------------------------- Zufall

def test_gleicher_zufalls_seed_gleiche_ziehung_anderer_seed_andere():
    p = Params()
    a, b, c = ziehe(p, 5), ziehe(p, 5), ziehe(p, 6)
    assert np.array_equal(a.ankuenfte, b.ankuenfte) and a.s == b.s and a.gap == b.gap and a.d == b.d
    assert len(a.ankuenfte) != len(c.ankuenfte) or not np.array_equal(a.ankuenfte, c.ankuenfte)


def test_ansturmdauer_aendert_die_basisanfragen_vor_dem_ansturm_nicht():
    kurz, lang = ziehe(Params(spike_len=20.0), 3), ziehe(Params(spike_len=60.0), 3)
    vor = kurz.ankuenfte[kurz.ankuenfte < 100.0]
    assert np.array_equal(vor, lang.ankuenfte[lang.ankuenfte < 100.0])


def test_hyperexponentiell_mittel_eins_und_cv2_vier_als_band():
    from wds_zufall import bearbeitung
    x = bearbeitung(np.random.default_rng(1), "hyper", (400000,))
    assert x.mean() == pytest.approx(1.0, abs=0.03)
    assert x.var() == pytest.approx(4.0, abs=0.35)
    assert 0.5 < HYPER_Q < 1.0


def test_ankunftsrate_im_ansturm_ist_faktor_mal_basis_als_band():
    z = ziehe(Params(c=10, rho=0.7, mult=3.0, spike_len=100.0), 1)
    im = ((z.ankuenfte >= 100.0) & (z.ankuenfte < 200.0)).sum() / 100.0
    davor = (z.ankuenfte < 100.0).sum() / 100.0
    assert im == pytest.approx(21.0, rel=0.08) and davor == pytest.approx(7.0, rel=0.12)


def test_geduld_und_abstaende():
    p = Params(geduld="gleich", delay=2.0, factor=2.0)
    z = ziehe(p, 4)
    d = np.array(z.d)
    assert d.min() >= 5.0 and d.max() <= 15.0
    g = np.array(z.gap)
    assert g[:, 0].max() <= 4.0 and g[:, 1].max() <= 8.0 and g[:, 2].max() <= 16.0          # 2 · delay · factor^k
    assert np.all(np.array(ziehe(Params(geduld="fest"), 4).d) == 10.0)


# ---------------------------------------------------------------- Kennzahlen (Handbeispiele)

def test_fenster_anteile_von_hand():
    lauf = lauf_aus([1, 2, 11, 12, 13, 25], [1.5, np.inf, 11.5, np.inf, np.inf, 26])
    anteil, summe = KZ.fenster_anteile(lauf, 30.0)
    assert list(summe) == [2, 3, 1] and np.allclose(anteil, [0.5, 1 / 3, 1.0])


def test_erholt_fenster_ja_und_nein():
    p = Params(spike_start=0.0, spike_len=10.0, beob=300.0)
    ende = ende_fenster(p)                       # 310
    ersten = np.arange(0.5, ende, 1.0)
    gut = lauf_aus(ersten, ersten + 0.1)
    assert KZ.erholt_fenster(p, gut) and KZ.erholungszeit(p, gut) == 0.0
    schlecht_nach = np.where(ersten > 10.0, np.inf, ersten + 0.1)
    assert not KZ.erholt_fenster(p, lauf_aus(ersten, schlecht_nach))
    # Erholung nach 100 s: dazwischen nur Fehlschläge
    spaet = np.where((ersten > 10.0) & (ersten < 110.0), np.inf, ersten + 0.1)
    l = lauf_aus(ersten, spaet)
    assert KZ.erholt_fenster(p, l) and KZ.erholungszeit(p, l) == 100.0


def test_erholt_verlangt_auch_die_letzten_200_s():
    p = Params(spike_start=0.0, spike_len=10.0, beob=300.0)
    ersten = np.arange(0.5, ende_fenster(p), 1.0)
    # fünf gute Fenster direkt nach dem Ansturm, danach bricht es zusammen: nicht erholt
    done = np.where(ersten > 70.0, np.inf, ersten + 0.1)
    assert not KZ.erholt_fenster(p, lauf_aus(ersten, done))


def test_verloren_zaehlt_ab_ansturmbeginn_im_fenster():
    p = Params(spike_start=100.0, spike_len=10.0, beob=50.0)         # Fenster [100, 160)
    lauf = lauf_aus([50, 100, 120, 159, 160, 200], [np.inf, np.inf, 121, np.inf, np.inf, np.inf])
    assert KZ.verloren(p, lauf) == (2, pytest.approx(2 / 3))                          # 100 und 159 verloren, 120 gut; 50, 160, 200 zählen nicht


def test_versuche_spaet_und_nachtraeglich():
    p = Params(spike_start=0.0, spike_len=10.0, beob=300.0)
    lauf = lauf_aus([5, 150, 250, 300], [6, 151, 255, np.inf], n_att=[1, 2, 4, 4])
    assert KZ.versuche_spaet(p, lauf) == pytest.approx(10 / 3)      # Fenster [110, 310): Erstankünfte 150, 250, 300 mit 2, 4, 4 Versuchen
    assert KZ.verloren_nachtraeglich(Params(spike_start=0.0, beob=300.0), lauf, 3.0) == 2   # 250 braucht 5 s > 3 s, 300 ohne Erfolg


def test_rest_statistik():
    assert KZ.rest_statistik(lauf_aus([0], [1]))["n"] == 0
    r = KZ.rest_statistik(lauf_aus([0], [1], rest=[(0.5, False), (2.0, True), (4.0, True)]))
    assert r["n"] == 3 and r["median"] == 2.0 and r["rechtzeitig"] == pytest.approx(2 / 3)


def test_beobachtung_marge_horizont():
    p = Params(D=30.0, r=3, delay=0.3)
    assert KZ.beobachtungsende(p) == p.spike_end + 1200.0 and ende_fenster(p) == p.spike_end + 1200.0
    assert horizont(p) == ende_fenster(p) + marge(p)
    assert marge(p) >= 5 * 30.0 and horizont(p.mit(horizon=77.0)) == 77.0


# ---------------------------------------------------------------- Formeln

def test_s_stern_und_versorgung_von_hand():
    assert F.s_stern(10, 10.0, 0.7, 2.0) == pytest.approx(25.0)
    assert F.s_stern(10, 10.0, 0.7, 1.0) is None and F.s_stern(10, 10.0, 0.5, 2.0) is None          # Spitze genau an der Kapazität: kein Rückstau
    assert F.versorgung(10, 0.7, 3) == pytest.approx(2.8) and F.versorgung(10, 0.3, 1) == pytest.approx(0.6)
    assert F.lam_spitze(10, 0.7, 2.0) == pytest.approx(14.0)


def test_erlang_b_und_c_kleine_faelle():
    assert F.erlang_b(1, 0.5) == pytest.approx(0.5 / 1.5)
    assert F.erlang_b(2, 1.0) == pytest.approx(0.2)                    # (1/2) / (1 + 1 + 1/2)
    assert F.erlang_c(1, 0.5) == pytest.approx(0.5)                    # M/M/1: P(warten) = rho


def test_mmc_anteil_ueber_fuer_c1_ist_exponentiell():
    assert F.mmc_anteil_ueber(1, 0.5, 4.0) == pytest.approx(np.exp(-0.5 * 4.0))      # Verweilzeit Exp(mu - lam)
    assert F.mmc_anteil_ueber(2, 0.5, 0.0) == pytest.approx(1.0)
    # theta = c - a = 1: Sonderfall der Erlang-2-Summe, stetig im Parameter
    assert F.mmc_anteil_ueber(2, 0.5 + 1e-9, 3.0) == pytest.approx(F.mmc_anteil_ueber(2, 0.5, 3.0), rel=1e-6)


# ---------------------------------------------------------------- Kette

def test_kette_wertebereich_und_abschneideprobe():
    a = KT.kette("fifo", 0.6, 4.0, 0.75, 2.0, 3, M=40)
    b = KT.kette("fifo", 0.6, 4.0, 0.75, 2.0, 3, M=60)
    assert 0.0 < a["erfolg"] < 1.0 and a["versuche"] >= 1.0
    assert a["erfolg"] == pytest.approx(b["erfolg"], abs=1e-6) and a["versuche"] == pytest.approx(b["versuche"], abs=1e-6)
    assert b["p_grenze"] < 1e-6


def test_kette_ohne_wiederholung_hat_nur_einen_versuch_je_anfrage():
    for regel in KT.REGELN:
        k = KT.kette(regel, 0.5, 5.0, 0.0, 1.0, 2)
        assert k["versuche"] == pytest.approx(1.0)


def test_kette_lehnt_unsinn_ab():
    with pytest.raises(ValueError):
        KT.kette("unbekannt", 0.5, 5.0, 0.5, 1.0, 2)
    with pytest.raises(ValueError):
        KT.kette("fifo", 0.5, 5.0, 0.5, 1.0, KT.K_MAX + 1)
    with pytest.raises(ValueError):
        KT.kette("fifo", 0.5, 5.0, 1.5, 1.0, 2)


# ---------------------------------------------------------------- Engine: Zweige

def eng(p, ank, s=2.0, gap=1.0, d=3.0, **kw):
    n = len(ank)
    return simuliere(p, ank, [[s] * 6] * n, [[gap] * 6] * n, [[d] * 6] * n, **kw)


def test_budget_ohne_gutschrift_erlaubt_genau_cap_wiederholungen():
    p = Params(c=1, r=3, budget="erfolg", b=0.0, cap=5.0, horizon=500.0)
    lauf = eng(p, [0.0, 0.1, 0.2, 0.3], s=100.0, d=1.0, gap=0.5)        # nichts wird je fertig: jeder Versuch scheitert
    assert int(lauf.n_att.sum()) == 4 + 5                                  # vier Erstversuche, fünf Wiederholungen aus dem Eimer


def test_budget_je_erstanfrage_fuellt_den_eimer():
    # Eimer der Größe 1, voll am Anfang: Anfrage 0 verbraucht ihn für eine Wiederholung, Anfrage 1 geht leer aus. Die späte Anfrage 2 füllt ihn mit b = 1 neu.
    mit = Params(c=1, r=3, budget="anfrage", b=1.0, cap=1.0, horizon=500.0)
    ohne = mit.mit(b=0.0)
    ank = [0.0, 0.1, 50.0]
    assert list(eng(mit, ank, s=100.0, d=1.0, gap=0.5).n_att) == [2, 1, 2]
    assert list(eng(ohne, ank, s=100.0, d=1.0, gap=0.5).n_att) == [2, 1, 1]


def test_gesamtgeduld_stoppt_neue_versuche_und_zaehlt_erfolge_nur_bis_dahin():
    p = Params(c=1, r=5, G=4.0, horizon=100.0)
    lauf = eng(p, [0.0], s=100.0, d=1.0, gap=1.0)
    assert int(lauf.n_att[0]) == 3                                         # Versuche bei 0, 2, 4 (4 <= G); der bei 6 entfällt
    p2 = Params(c=1, r=0, G=1.0, horizon=100.0)
    assert not np.isfinite(eng(p2, [0.0], s=2.0, d=5.0).done[0])           # Antwort bei 2 > G


def test_abweisung_zaehlt_und_loest_wiederholung_aus():
    p = Params(c=1, K=0, r=1, horizon=100.0)
    lauf = eng(p, [0.0, 0.1], s=2.0, d=10.0, gap=0.5)
    assert lauf.abgewiesen >= 1 and lauf.n_att[1] == 2


def test_unbekannte_aufgeben_fassung_wird_abgelehnt():
    with pytest.raises(ValueError):
        eng(Params(c=1, aufgeben="irgendwas"), [0.0])


def test_server_zeit_ist_gleich_belegter_zeit():
    p = Params(c=2, rho=0.9, r=2, aufgeben="alles", spike_len=20.0, mult=2.0, beob=100.0)
    z = ziehe(p, 9)
    lauf = simuliere(p, z.ankuenfte, z.s, z.gap, z.d)
    assert lauf.arbeit == pytest.approx(lauf.belegt, abs=20.0)     # bis auf die zwei Bearbeitungen, die am Rand des Horizonts noch laufen
    assert lauf.arbeit > 100.0


# ---------------------------------------------------------------- Einstellungen -> Parameter

def test_voreinstellung_ist_der_grundfall():
    p = E.zu_params(E.Settings())
    assert (p.c, p.rho, p.D, p.r, p.delay, p.factor, p.K, p.order, p.drop, p.aufgeben, p.G, p.spike_len, p.mult) == (10, 0.7, 10.0, 3, pytest.approx(0.1), 1.0, None, "fifo", None,
                                                                                                                    "nichts", 100.0, 60.0, 2.0)
    assert p.budget == "none"


def test_uebersetzung_von_server_regeln():
    p = E.zu_params(E.Settings(K="0.5", reserve="3", D=20.0, dsrv="10", budget="anfrage_0.1", verdopplung=True, order="lifo"))
    assert p.K == 50 and p.drop == 7.0 and p.budget == "anfrage" and p.b == 0.1 and p.factor == 2.0 and p.order == "lifo"
    assert E.zu_params(E.Settings(K="0")).K == 0
    assert E.zu_params(E.Settings(D=3.0, reserve="5")).drop == 0.0           # Reserve größer als D: alles Wartende wird verworfen
    assert E.server_zeitlimit(E.Settings(dsrv="gleich", D=5.0)) == 5.0 and E.server_zeitlimit(E.Settings(dsrv="30")) == 30.0


def test_hilfen_der_auswertung():
    p = E.zu_params(E.Settings(K="0.5", order="lifo"))
    assert E.hat_server_regeln(p) and not E.hat_server_regeln(E.ohne_server_regeln(p))
    n = E.naive_webseite(p.mit(r=1, delay=5.0, factor=2.0, budget="erfolg"))
    assert n.r == 3 and n.delay == pytest.approx(0.1) and n.factor == 1.0 and n.budget == "none"
    assert E.gleicht_grundfall(E.Settings(seed=5)) and not E.gleicht_grundfall(E.Settings(r=1))
    assert E.gleicht_grundfall(E.Settings(dauer=25), ausser=("seed", "dauer"))


def test_formatierung():
    assert E.de(1.26, 1) == "1,3" and E.de(2.0, 0) == "2"
    assert E.ganz(12345.6) == "12.346" and E.ganz(7) == "7"


def test_rechne_liefert_gleiche_laenge_der_reihen_und_ist_reproduzierbar():
    p = E.zu_params(E.Settings(dauer=20))
    a, b = E.rechne(p, 3), E.rechne(p, 3)
    assert a.verloren == b.verloren and a.erholt == b.erholt and np.array_equal(a.erfolg, b.erfolg)
    assert len(a.t) == len(a.erfolg) == len(a.versuche) and len(a.schlange_t) == len(a.schlange)
    assert 0.0 <= a.vergeblich <= 1.0 and E.rechne(p, 3, True).rest_n > 0
    assert 0 <= E.zehn_laeufe(p, 3, n=2) <= 2


def test_konstanten_sind_konsistent():
    assert set(C.SERVICE_NAMEN) == set(C.SERVICE_OPTIONEN) and set(C.AUFGEBEN_NAMEN) == set(C.AUFGEBEN_OPTIONEN)
    assert set(C.K_NAMEN) == set(C.K_OPTIONEN) and set(C.RESERVE_NAMEN) == set(C.RESERVE_OPTIONEN) and set(C.DSRV_NAMEN) == set(C.DSRV_OPTIONEN)
    assert set(C.BUDGET_NAMEN) == set(C.BUDGET_OPTIONEN) and set(C.GEDULD_NAMEN) == set(C.GEDULD_OPTIONEN) and set(C.ANSICHT_NAMEN) == set(C.ANSICHTEN)
