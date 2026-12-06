"""Messlogik: Läufe über viele Zufalls-Seeds und Lagen, Raster der Server-Regeln, Kundenseite, Dosisgrenze, Normalbetrieb.

Wird von den Werkzeugen `tools/wds_make_*.py` (gefrorene Tabellen) und von den Tests benutzt. Jede Messfunktion bekommt einen Pool
(`multiprocessing.Pool` mit höchstens 2 Arbeitern) oder `None` (seriell). Zufalls-Seeds für Auswahl und Bewertung sind getrennt (Konstanten unten).
Ansturm im Raster: 150 % der Kapazität für 6 D (mult = 1,5 / Last), Wiederholabstand als Vielfaches von D."""

import warnings

import numpy as np

import wds_kennzahlen as KZ
from wds_engine import Params, simuliere
from wds_zufall import ziehe

# Zufalls-Seeds je Zweck (Auswahl und Bewertung getrennt)
SEEDS_VORAUSSETZUNG = tuple(range(4000, 4005))
SEEDS_GRUNDFALL = tuple(range(4100, 4120))
SEEDS_RASTER = tuple(range(500, 505))
SEEDS_KUNDE_ABSTIMMEN = tuple(range(100, 105))
SEEDS_KUNDE_BEWERTEN = tuple(range(5000, 5020))
SEEDS_DOSIS = tuple(range(6000, 6020))
SEEDS_GEDULD = tuple(range(6100, 6120))
SEEDS_FALSCH = tuple(range(6200, 6220))
SEEDS_STREUUNG = tuple(range(0, 200))
SEEDS_NORMAL = tuple(range(9000, 9020))
SEEDS_DEFINITION = tuple(range(6300, 6320))
SEEDS_VERSORGUNG = tuple(range(6400, 6410))
SEEDS_OHNE = tuple(range(6500, 6520))
SEEDS_GRUNDFALL_REGELN = tuple(range(3000, 3020))

RASTER_C = (3, 10, 50)
RASTER_LAST = (0.5, 0.7, 0.9)
RASTER_D = (3.0, 10.0, 30.0)
RASTER_R = (1, 3)
VERTEILUNGEN = ("exp", "fest", "hyper")
FASSUNGEN = ("nichts", "wartende", "alles", "bis_beginn")     # A, B, C, D der Voraussetzung
S_STERN_GRUNDFALL = 25.0                                        # c D / (lam_spitze - c) im Grundfall


def lauf(p: Params, seed: int, **kw):
    z = ziehe(p, seed)
    return simuliere(p, z.ankuenfte, z.s, z.gap, z.d, **kw)


def eins(job):
    p, seed = job
    return KZ.kennzahlen(p, lauf(p, seed))


def abbildung(pool, fn, jobs):
    return list(pool.map(fn, jobs, chunksize=2)) if pool is not None else [fn(j) for j in jobs]


def viele(pool, ps, seeds):
    """Je Params-Eintrag die Läufe über `seeds`: Zahl erholt, mittlere verlorene Anfragen, mittlerer Anteil, mittlere Versuche (letzte 200 s)."""
    seeds = tuple(seeds)
    res = abbildung(pool, eins, [(p, s) for p in ps for s in seeds])
    n = len(seeds)
    out = []
    for i in range(len(ps)):
        block = res[i * n:(i + 1) * n]
        out.append(dict(erholt=int(sum(x["erholt"] for x in block)), n=n,
                        verloren=float(np.mean([x["verloren"] for x in block])),
                        anteil=float(np.mean([x["anteil"] for x in block])),
                        versuche_spaet=float(np.mean([x["versuche_spaet"] for x in block]))))
    return out


# ---------------------------------------------------------------- Raster der Lagen (Voraussetzung und Server-Regeln)

def raster_lage(c, rho, D, r=3, service="exp", **kw) -> Params:
    """Eine Lage des Rasters: Ansturm 150 % der Kapazität für 6 D, Wiederholabstand 0,01 D (sofern nicht anders angegeben)."""
    kw.setdefault("delay", 0.01 * D)
    return Params(c=c, rho=rho, D=float(D), r=r, service=service, mult=1.5 / rho, spike_len=6.0 * D, **kw)


def regel_params(p: Params, name: str, abstand_in_d: float | None = None) -> Params:
    """Die drei Server-Regeln des Rasters (Parameter einmal auf dem Grundfall abgestimmt, hier nichts nachgewählt) und die zwei Vergleiche."""
    if abstand_in_d is not None:
        p = p.mit(delay=abstand_in_d * p.D)
    if name == "Warteraum":
        return p.mit(K=int(round(0.5 * p.c * p.D)))
    if name == "Verwerfen":
        return p.mit(drop=p.D - min(3.0, p.D / 2.0))
    if name == "neueste zuerst":
        return p.mit(order="lifo")
    if name == "ohne Wiederholungen":
        return p.mit(r=0)
    if name == "naiv":
        return p
    raise ValueError(name)


RASTER_REGELN_A = ("naiv", "ohne Wiederholungen", "Warteraum", "Verwerfen", "neueste zuerst")
RASTER_REGELN_B = ("Warteraum", "Verwerfen", "neueste zuerst")


def raster_lagen():
    return [(c, rho, D, r, s) for s in VERTEILUNGEN for c in RASTER_C for rho in RASTER_LAST for D in RASTER_D for r in RASTER_R]


def messe_raster(pool, abstand_in_d: float, regeln):
    """Alle 162 Lagen mal Regeln, je 5 Zufalls-Seeds. Gibt je Lage und Regel erholt (von 5), Anteil der Anfragen ab Ansturmbeginn ohne Erfolg."""
    lagen = raster_lagen()
    ps = [regel_params(raster_lage(*lage), name, abstand_in_d) for lage in lagen for name in regeln]
    res = viele(pool, ps, SEEDS_RASTER)
    out = []
    for i, lage in enumerate(lagen):
        out.append(dict(lage=list(lage), regeln={name: dict(erholt=res[i * len(regeln) + j]["erholt"], anteil=res[i * len(regeln) + j]["anteil"])
                                                   for j, name in enumerate(regeln)}))
    return out


def messe_voraussetzung(pool):
    """E2: vier Fassungen dessen, was beim Aufgeben geschieht, auf 27 Lagen mal 3 Verteilungen (je 5 Zufalls-Seeds) und im Grundfall (20 Zufalls-Seeds)."""
    lagen = [(c, rho, D) for c in RASTER_C for rho in RASTER_LAST for D in RASTER_D]
    zellen = []
    for service in VERTEILUNGEN:
        ps = [raster_lage(c, rho, D, 3, service, aufgeben=f) for (c, rho, D) in lagen for f in FASSUNGEN]
        res = viele(pool, ps, SEEDS_VORAUSSETZUNG)
        for i, (c, rho, D) in enumerate(lagen):
            for j, f in enumerate(FASSUNGEN):
                x = res[i * len(FASSUNGEN) + j]
                zellen.append(dict(service=service, c=c, rho=rho, D=D, aufgeben=f, erholt=x["erholt"], anteil=x["anteil"]))
    grund = []
    for service in VERTEILUNGEN:
        res = viele(pool, [Params(service=service, aufgeben=f) for f in FASSUNGEN], SEEDS_GRUNDFALL)
        for f, x in zip(FASSUNGEN, res):
            grund.append(dict(service=service, aufgeben=f, erholt=x["erholt"], n=x["n"], verloren=x["verloren"]))
    return dict(zellen=zellen, grundfall=grund)


# ---------------------------------------------------------------- Karte Ansturmhöhe mal Dauer, Dosisgrenze, Versorgung, Streuung

KARTE_FAKTOREN = (1.5, 2.0, 3.0)
KARTE_DAUERN = (10.0, 20.0, 30.0, 40.0, 60.0, 90.0)
KARTE_LAGEN = ((0.5, 1), (0.5, 3), (0.7, 1), (0.7, 3), (0.9, 1), (0.9, 3))     # (Last, Wiederholungen) bei c = 10, D = 10


def messe_karte(pool):
    karten = []
    for rho, r in KARTE_LAGEN:
        ps = [Params(rho=rho, r=r, mult=f, spike_len=S) for f in KARTE_FAKTOREN for S in KARTE_DAUERN]
        res = viele(pool, ps, SEEDS_DOSIS)
        zeilen = []
        for i, f in enumerate(KARTE_FAKTOREN):
            zeilen.append([res[i * len(KARTE_DAUERN) + j]["erholt"] for j in range(len(KARTE_DAUERN))])
        karten.append(dict(c=10, D=10.0, rho=rho, r=r, faktoren=list(KARTE_FAKTOREN), dauern=list(KARTE_DAUERN), erholt=zeilen, n=len(SEEDS_DOSIS)))
    return karten


DOSIS_FAELLE = ((10, 10, .7, 2.0), (10, 10, .7, 3.0), (10, 10, .7, 5.0), (10, 30, .7, 2.0), (10, 3, .7, 2.0), (50, 10, .7, 2.0),
                (3, 10, .7, 2.0), (10, 10, .5, 3.0), (10, 10, .9, 2.0), (50, 30, .8, 2.0), (200, 10, .7, 2.0))


def messe_dosis(pool):
    """Messung (b): S* = c D / (lam_spitze - c) gegen die kleinste Rasterstufe (Faktor 1,15), ab der höchstens die Hälfte der Läufe erholt."""
    import wds_formeln as F
    zeilen = []
    for c, D, rho, m in DOSIS_FAELLE:
        stern = F.s_stern(c, D, rho, m)
        seeds = SEEDS_DOSIS[:10] if c >= 50 else SEEDS_DOSIS

        def haengt(k):
            S = stern * 1.15 ** k
            p = Params(c=c, D=float(D), rho=rho, mult=m, spike_len=S)
            return viele(pool, [p], seeds)[0]["erholt"] <= len(seeds) // 2

        # kleinste Rasterstufe mit Hängen, ausgehend von S* (setzt voraus, dass eine längere Dauer nicht seltener hängt)
        k = 0
        if haengt(0):
            while k > -10 and haengt(k - 1):
                k -= 1
        else:
            k = 1
            while k < 8 and not haengt(k):
                k += 1
        zeilen.append(dict(c=c, D=D, rho=rho, mult=m, s_stern=stern, gemessen=stern * 1.15 ** k, stufe=k, laeufe=len(seeds)))
    return zeilen


VERSORGUNG_FAELLE = ((1, 0.3), (1, 0.45), (2, 0.3), (1, 0.55), (2, 0.45), (3, 0.3))


def _versorgung_eins(job):
    p, seed = job
    lf = lauf(p, seed)
    return KZ.erholt_fenster(p, lf), KZ.erholungszeit(p, lf)


def messe_versorgung(pool):
    """Messung (a): Ansturm x4 für 120 s, Beobachtung 6000 s: Erholung nach dem Ansturmende, wenn lam (r + 1) unter bzw. über c liegt."""
    zeilen = []
    for r, rho in VERSORGUNG_FAELLE:
        p = Params(r=r, rho=rho, mult=4.0, spike_len=120.0, beob=6000.0)
        res = abbildung(pool, _versorgung_eins, [(p, s) for s in SEEDS_VERSORGUNG])
        zeiten = [t for ok, t in res if ok and t is not None]
        zeilen.append(dict(r=r, rho=rho, lam_r_c=rho * (r + 1), erholt=int(sum(ok for ok, _ in res)), n=len(res),
                           median=float(np.median(zeiten)) if zeiten else None))
    return zeilen


STREUUNG_DAUERN = (20.0, 25.0, 30.0, 60.0)


def _streuung_eins(job):
    p, seed = job
    return KZ.erholt_fenster(p, lauf(p, seed))


def messe_streuung(pool):
    """Messung: Ein Lauf entscheidet an der Dosisgrenze nicht: Grundfall, Ansturmdauer um S* = 25 s, 200 Zufalls-Seeds."""
    zeilen = []
    for S in STREUUNG_DAUERN:
        p = Params(spike_len=S)
        res = abbildung(pool, _streuung_eins, [(p, s) for s in SEEDS_STREUUNG])
        zeilen.append(dict(dauer=S, erholt=int(sum(res)), n=len(res)))
    return zeilen


def _ohne_eins(job):
    p, seed = job
    return KZ.erholt_fenster(p, lauf(p, seed))


def messe_ohne_ansturm(pool):
    """Messung: ganz ohne Ansturm, c = 10, Last 70 %, r = 3: Zahl der Läufe, die nicht zusammenbrechen, je Zeitlimit."""
    zeilen = []
    for D in (3.0, 5.0, 10.0):
        p = Params(D=D, mult=1.0, spike_len=0.0, beob=1000.0)
        res = abbildung(pool, _ohne_eins, [(p, s) for s in SEEDS_OHNE])
        zeilen.append(dict(D=D, nicht_zusammengebrochen=int(sum(res)), n=len(res)))
    return zeilen


# ---------------------------------------------------------------- Kundenseite (E4)

KUNDE_SSTERN = S_STERN_GRUNDFALL
KUNDE_ENDE = 800.0
KUNDE_BUDGETS = (("none", 0.0), ("erfolg", 0.02), ("erfolg", 0.2), ("anfrage", 0.02), ("anfrage", 0.1))
KUNDE_ABSTAENDE = (0.01, 1.0, 3.0, 10.0, 30.0)          # in D
KUNDE_FAKTOREN = (1.0, 2.0)
KUNDE_RS = (1, 3)
KUNDE_GS = (3.0, 10.0)                                   # Gesamtgeduld in D
KUNDE_DOSEN_ABSTIMMEN = (1.2, 2.4)
KUNDE_DOSEN = (0.8, 1.2, 2.4, 4.0)


def kunde_params(dosis, G_in_d, **kw) -> Params:
    """Grundfall mit Ansturm x2, Dauer = Dosis mal S*; das Zählfenster endet bei 800 s, die Gesamtgeduld ist als Verhalten gesetzt."""
    S = dosis * KUNDE_SSTERN
    return Params(spike_len=S, G=None if G_in_d is None else G_in_d * 10.0, beob=KUNDE_ENDE - 100.0 - S, **kw)


def kunde_kombis():
    return [dict(budget=bu, b=b, delay=a * 10.0, factor=f, r=r) for bu, b in KUNDE_BUDGETS for a in KUNDE_ABSTAENDE
            for f in KUNDE_FAKTOREN for r in KUNDE_RS]


def abstimmen_kunde(pool):
    """Wählt je Gesamtgeduld und Dosis die Kombination mit den wenigsten verlorenen Anfragen (Zufalls-Seeds 100 bis 104)."""
    ks = kunde_kombis()
    gewaehlt = {}
    for G in KUNDE_GS:
        ps = [kunde_params(x, G, **k) for k in ks for x in KUNDE_DOSEN_ABSTIMMEN]
        res = viele(pool, ps, SEEDS_KUNDE_ABSTIMMEN)
        ref = viele(pool, [kunde_params(x, G, r=0) for x in KUNDE_DOSEN_ABSTIMMEN], SEEDS_KUNDE_ABSTIMMEN)
        for i, x in enumerate(KUNDE_DOSEN_ABSTIMMEN):
            werte = [(res[j * len(KUNDE_DOSEN_ABSTIMMEN) + i]["verloren"], j) for j in range(len(ks))]
            best, j = min(werte)
            gewaehlt[f"{G:g}|{x}"] = dict(kombi=ks[j], verloren=best, ohne_wiederholungen=ref[i]["verloren"])
    return gewaehlt


KUNDE_SERVER = {"Warteraum 0,5 c D, Abstand 0,01 D": dict(K=50),
                "Warteraum 0,5 c D, Abstand 3 D": dict(K=50, delay=30.0),
                "Verwerfen mit Reserve 3, Abstand 0,01 D": dict(drop=7.0),
                "Verwerfen mit Reserve 3, Abstand 3 D": dict(drop=7.0, delay=30.0),
                "neueste zuerst, Abstand 0,01 D": dict(order="lifo"),
                "neueste zuerst, Abstand 3 D": dict(order="lifo", delay=30.0)}


def bewerten_kunde(pool, gewaehlt):
    tab = {}
    for G in KUNDE_GS:
        zeilen = [("ohne Wiederholungen", dict(r=0)), ("ohne Wiederholungen, Warteraum 0,5 c D", dict(r=0, K=50)),
                  ("naiv (3 Wiederholungen, 0,01 D)", dict()),
                  ("Kundenregel, abgestimmt bei Dosis 1,2", gewaehlt[f"{G:g}|1.2"]["kombi"]),
                  ("Kundenregel, abgestimmt bei Dosis 2,4", gewaehlt[f"{G:g}|2.4"]["kombi"]),
                  ("nur Zurückweichen (3 Wiederholungen, 10 D, verdoppelnd)", dict(delay=100.0, factor=2.0))]
        zeilen += list(KUNDE_SERVER.items())
        block = []
        for name, kw in zeilen:
            res = viele(pool, [kunde_params(x, G, **kw) for x in KUNDE_DOSEN], SEEDS_KUNDE_BEWERTEN)
            block.append(dict(regel=name, kw=kw, verloren=[round(m["verloren"], 1) for m in res], erholt=[m["erholt"] for m in res]))
        tab[f"{G:g}"] = block
    return tab


# ---------------------------------------------------------------- Server-Regeln im Grundfall, Geduld, falsche Schätzung, Normalbetrieb, Gesamtgeduld

GRUNDFALL_REGELN = (("naiv", {}), ("ohne Wiederholungen", dict(r=0)), ("Warteraum 50", dict(K=50)),
                    ("Verwerfen ohne Reserve", dict(drop=10.0)), ("Verwerfen mit Reserve 1", dict(drop=9.0)),
                    ("Verwerfen mit Reserve 3", dict(drop=7.0)), ("neueste zuerst", dict(order="lifo")),
                    ("wartende Aufgegebene entfernen", dict(aufgeben="wartende")),
                    ("auch die laufende Bearbeitung beenden", dict(aufgeben="alles")),
                    ("Zeitlimit nur bis Beginn", dict(aufgeben="bis_beginn")))


def messe_grundfall_regeln(pool):
    res = viele(pool, [Params(**kw) for _, kw in GRUNDFALL_REGELN], SEEDS_GRUNDFALL_REGELN)
    return [dict(regel=name, **x) for (name, _), x in zip(GRUNDFALL_REGELN, res)]


GEDULD_REGELN = (("naiv", {}), ("ohne Wiederholungen", dict(r=0)), ("Warteraum 50", dict(K=50)), ("Verwerfen, Alter > 10", dict(drop=10.0)),
                 ("Verwerfen, Alter > 7", dict(drop=7.0)), ("Verwerfen, Alter > 3", dict(drop=3.0)), ("neueste zuerst", dict(order="lifo")),
                 ("Zeitlimit nur bis Beginn", dict(aufgeben="bis_beginn")))
GEDULD_ARTEN = ("fest", "gleich", "exp")


def messe_geduld(pool):
    """Messung: zufälliges Zeitlimit je Versuch (Mittel D = 10 s), Grundfall; der Server kennt es nicht."""
    zeilen = []
    for name, kw in GEDULD_REGELN:
        res = viele(pool, [Params(geduld=a, **kw) for a in GEDULD_ARTEN], SEEDS_GEDULD)
        zeilen.append(dict(regel=name, **{a: dict(erholt=x["erholt"], verloren=x["verloren"]) for a, x in zip(GEDULD_ARTEN, res)}))
    return zeilen


FALSCH_DS = (3.0, 5.0, 7.0, 10.0, 15.0, 30.0)
FALSCH_REGELN = (("naiv", {}), ("Warteraum 50", dict(K=50)), ("Verwerfen, Alter > 7", dict(drop=7.0)), ("neueste zuerst", dict(order="lifo")))


def messe_falsch(pool):
    """Messung: Der Server ist auf D = 10 eingestellt (Warteraum 50, Verwerfen bei Alter > 7), das wirkliche Zeitlimit ist anders."""
    zeilen = []
    for name, kw in FALSCH_REGELN:
        ps = [raster_lage(10, 0.7, D, 3, "exp", **kw) for D in FALSCH_DS]
        res = viele(pool, ps, SEEDS_FALSCH)
        zeilen.append(dict(regel=name, D=list(FALSCH_DS), erholt=[x["erholt"] for x in res], anteil=[x["anteil"] for x in res]))
    return zeilen


NORMAL_REGELN = (("Ankunftsfolge, unbegrenzt", {}), ("Warteraum 50", dict(K=50)), ("Verwerfen, Alter > 7", dict(drop=7.0)),
                 ("neueste zuerst", dict(order="lifo")))
NORMAL_LASTEN = (0.7, 0.9, 0.95)


def _normal_eins(job):
    p, seed = job
    lf = lauf(p, seed)
    wahl = (lf.first >= 200) & (lf.first < 2800)
    dauer = (lf.done - lf.first)[wahl]
    ok = np.isfinite(dauer)
    q999, med = (float(np.quantile(dauer[ok], 0.999)), float(np.quantile(dauer[ok], 0.5))) if ok.any() else (float("nan"), float("nan"))   # ohne einen Erfolg: keine Quantile
    return (float((lf.n_att[wahl] > 1).mean()), float((~ok).mean()), q999, med, float(not ok.any()))


def messe_normalbetrieb(pool):
    """Messung: Preis der Server-Regeln ohne Ansturm (c = 10, D = 10, r = 3, Abstand 0,01 D, Horizont 3000 s)."""
    zeilen = []
    for rho in NORMAL_LASTEN:
        for name, kw in NORMAL_REGELN:
            p = Params(rho=rho, mult=1.0, spike_len=0.0, horizon=3000.0, **kw)
            res = np.array(abbildung(pool, _normal_eins, [(p, s) for s in SEEDS_NORMAL]))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)         # Mittel über Läufe ohne Quantil (nur Nan) bleibt Nan
                m = np.nanmean(res, axis=0)
            zeilen.append(dict(rho=rho, regel=name, zweiter_versuch=float(m[0]), ohne_erfolg=float(m[1]), quantil999=float(m[2]), median=float(m[3]),
                               zusammengebrochen=int(res[:, 4].sum()), laeufe=len(res)))
    return zeilen


GESAMT_REGELN = (("ohne Wiederholungen, unbegrenzte Schlange", dict(r=0)), ("Warteraum 50, Abstand 0,01 D", dict(K=50)),
                 ("Verwerfen, Alter > 7, Abstand 0,01 D", dict(drop=7.0)), ("neueste zuerst, Abstand 0,01 D", dict(order="lifo")),
                 ("Warteraum 50, Abstand 3 D", dict(K=50, delay=30.0)), ("Verwerfen, Alter > 7, Abstand 3 D", dict(drop=7.0, delay=30.0)),
                 ("neueste zuerst, Abstand 3 D", dict(order="lifo", delay=30.0)))
GESAMT_GS = (1.0, 2.0, 5.0)


def _gesamt_eins(job):
    p, seed, G, art = job
    q = p.mit(G=G * p.D) if art == "verhalten" else p
    lf = lauf(q, seed)
    return KZ.verloren_nachtraeglich(p, lf, G * p.D, ende=1000.0) if art == "nachtraeglich" else KZ.verloren(q, lf, 1000.0)[0]


def messe_gesamtgeduld(pool):
    """Messung: Gesamtgeduld G als Verhalten (nach G kein neuer Versuch, Erfolg zählt nur bis G) gegen nachträglich gezählt; Grundfall, Zählfenster [100, 1000)."""
    zeilen = []
    for name, kw in GESAMT_REGELN:
        p = Params(horizon=1600.0, **kw)
        zeile = dict(regel=name)
        for G in GESAMT_GS:
            for art in ("nachtraeglich", "verhalten"):
                res = abbildung(pool, _gesamt_eins, [(p, s, G, art) for s in SEEDS_DEFINITION])
                zeile[f"{G:g}|{art}"] = float(np.mean(res))
        zeilen.append(zeile)
    return zeilen
