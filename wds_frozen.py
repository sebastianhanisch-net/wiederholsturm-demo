"""Zugriff auf die vorgerechneten Messtabellen (JSON, erzeugt von tools/wds_make_tabellen.py) und alle Zählungen, die App und README nennen.

Die Tabellen sind Messungen mit der Simulation dieser Demo (erfundene Parameter, nie ein einzelner Zufalls-Seed): Zufalls-Seeds und Lagen stehen in
wds_messung.py, die Zahl der Läufe je Zelle in den Daten. „erholt“ und „verloren“ sind in wds_kennzahlen.py definiert. „hängt“ heißt in den Rastern:
höchstens 2 von 5 Läufen erholt; „verhindert“: 5 von 5 Läufen erholt."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ORDNER = Path(__file__).resolve().parent
DATEIEN = {"voraussetzung": "wds_tab_voraussetzung.json", "karte": "wds_tab_karte.json", "kunde": "wds_tab_kunde.json", "regeln": "wds_tab_regeln.json"}
HAENGT_HOECHSTENS = 2          # „hängt“ im Raster: höchstens so viele von 5 Läufen erholt


@lru_cache(maxsize=None)
def laden(name: str) -> dict:
    return json.loads((ORDNER / DATEIEN[name]).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- Voraussetzung (E2)

def vz_zellen(service: str, aufgeben: str) -> list[dict]:
    return [z for z in laden("voraussetzung")["zellen"] if z["service"] == service and z["aufgeben"] == aufgeben]


def vz_haengt(service: str, aufgeben: str) -> tuple[int, int]:
    """(Lagen, in denen der Dienst hängt, Lagen insgesamt) im Raster der 27 Lagen mit 5 Zufalls-Seeds."""
    z = vz_zellen(service, aufgeben)
    return sum(x["erholt"] <= HAENGT_HOECHSTENS for x in z), len(z)


def vz_anteil_median(service: str, aufgeben: str) -> float:
    return float(np.median([x["anteil"] for x in vz_zellen(service, aufgeben)]))


def vz_grundfall(service: str, aufgeben: str) -> dict:
    return next(g for g in laden("voraussetzung")["grundfall"] if g["service"] == service and g["aufgeben"] == aufgeben)


# ---------------------------------------------------------------- Karte, Dosisgrenze, Versorgung (E3)

def karte(rho: float, r: int) -> dict | None:
    return next((k for k in laden("karte")["karten"] if abs(k["rho"] - rho) < 1e-9 and k["r"] == r), None)


def dosis_zeilen() -> list[dict]:
    return laden("karte")["dosis"]


def dosis_innerhalb() -> tuple[int, int]:
    z = dosis_zeilen()
    return sum(abs(x["stufe"]) <= 1 for x in z), len(z)


def versorgung_zeilen() -> list[dict]:
    return laden("karte")["versorgung"]


def streuung(dauer: float) -> dict:
    return next(x for x in laden("karte")["streuung"] if abs(x["dauer"] - dauer) < 1e-9)


def ohne_ansturm(D: float) -> dict:
    return next(x for x in laden("karte")["ohne_ansturm"] if abs(x["D"] - D) < 1e-9)


# ---------------------------------------------------------------- Kundenseite (E4)

def kunde_tabelle(G_in_d: float) -> list[dict]:
    return laden("kunde")["bewertet"][f"{G_in_d:g}"]


def kunde_zeile(G_in_d: float, regel: str) -> dict:
    return next(z for z in kunde_tabelle(G_in_d) if z["regel"] == regel)


def kunde_gewaehlt(G_in_d: float, dosis: float) -> dict:
    return laden("kunde")["gewaehlt"][f"{G_in_d:g}|{dosis}"]


# ---------------------------------------------------------------- Server-Regeln (E5)

def grundfall_regel(name: str) -> dict:
    return next(z for z in laden("regeln")["grundfall"] if z["regel"] == name)


def raster_lagen(teil: str) -> list[dict]:
    return laden("regeln")["raster_" + teil]


def raster_zaehlung(teil: str, regel: str) -> dict:
    """Je Regel im Raster der 162 Lagen (je 5 Zufalls-Seeds): in wie vielen Lagen 5 von 5 Läufen erholt (verhindert), höchstens 2 von 5 (gekippt),
    Median und größter Anteil der Anfragen ab Ansturmbeginn ohne Erfolg."""
    z = [x["regeln"][regel] for x in raster_lagen(teil)]
    anteile = np.array([x["anteil"] for x in z])
    return dict(lagen=len(z), verhindert=sum(x["erholt"] == 5 for x in z), gekippt=sum(x["erholt"] <= HAENGT_HOECHSTENS for x in z),
                median=float(np.median(anteile)), groesster=float(anteile.max()))


def raster_vergleich(teil: str, regel: str, gegen: str, schwelle: float = 0.005) -> dict:
    """Zählt über die Lagen: `regel` besser, gleichauf oder schlechter als `gegen` (Unterschied des Anteils über 0,5 Prozentpunkte)."""
    d = np.array([x["regeln"][regel]["anteil"] - x["regeln"][gegen]["anteil"] for x in raster_lagen(teil)])
    return dict(besser=int((d < -schwelle).sum()), gleichauf=int((np.abs(d) <= schwelle).sum()), schlechter=int((d > schwelle).sum()))


def geduld_zeile(regel: str) -> dict:
    return next(z for z in laden("regeln")["geduld"] if z["regel"] == regel)


def falsch_zeile(regel: str) -> dict:
    return next(z for z in laden("regeln")["falsch"] if z["regel"] == regel)


def normal_zeile(rho: float, regel: str) -> dict:
    return next(z for z in laden("regeln")["normal"] if abs(z["rho"] - rho) < 1e-9 and z["regel"] == regel)


def gesamtgeduld_zeile(regel: str) -> dict:
    return next(z for z in laden("regeln")["gesamtgeduld"] if z["regel"] == regel)
