"""Kennzahlen eines Laufs: erholt (zwei Definitionen), verloren, Erholungszeit, Verlauf, Restzeit.

Maß „erholt“: Nach dem Ende des Ansturms gibt es fünf Fenster (je 10 s, nach der Zeit der Erstankunft) in Folge, in denen mindestens
90 % der Anfragen einen Erfolg haben, und in den letzten 200 s vor Ende des Zählfensters sind höchstens die Hälfte gescheitert.
Zweite Definition („Schlangenmaß“): Am Ende des Zählfensters warten höchstens c · D Versuche (nur ohne Platzgrenze sinnvoll).
Maß „verloren“: Anfragen mit Erstankunft ab Ansturmbeginn bis zum Ende des Zählfensters, die keinen Erfolg haben. Bei gekippten Läufen
wächst die Zahl mit der Länge des Fensters; das Hauptmaß der Demo ist deshalb „erholt in x von n Läufen“."""

import numpy as np

from wds_engine import Lauf, Params, beobachtung, ende_fenster

FENSTER = 10.0            # Breite der Zählfenster (s)
ERFOLGSSCHWELLE = 0.9     # Anteil Erfolge je Fenster, ab dem es „gut“ heißt
GUTE_FENSTER = 5          # so viele gute Fenster in Folge nach dem Ansturm
LETZTE_ZEIT = 200.0       # Zeit am Ende des Fensters, in der höchstens die Hälfte scheitern darf


def fenster_anteile(lauf: Lauf, ende: float, fenster: float = FENSTER):
    """Erfolgsanteil je Fenster der Erstankunft (Fenster ohne Anfragen gelten als 1)."""
    nb = int(ende // fenster)
    idx = (lauf.first // fenster).astype(int)
    ok = np.isfinite(lauf.done)
    keep = idx < nb
    summe = np.bincount(idx[keep], minlength=nb)
    gut = np.bincount(idx[keep], weights=ok[keep].astype(float), minlength=nb)
    return np.where(summe > 0, gut / np.maximum(summe, 1), 1.0), summe


def erholt_fenster(p: Params, lauf: Lauf, ende: float | None = None) -> bool:
    ende = ende_fenster(p) if ende is None else ende
    anteil, _ = fenster_anteile(lauf, ende)
    nb = len(anteil)
    start = int(np.ceil(p.spike_end / FENSTER))
    gut = any(np.all(anteil[k:k + GUTE_FENSTER] >= ERFOLGSSCHWELLE) for k in range(start, nb - GUTE_FENSTER + 1))
    ok = np.isfinite(lauf.done)
    spaet = (lauf.first >= ende - LETZTE_ZEIT) & (lauf.first < ende)
    scheitern_spaet = 1.0 - float(ok[spaet].mean()) if spaet.any() else 0.0
    return bool(gut and scheitern_spaet <= 0.5)


def erholt_schlange(p: Params, lauf: Lauf, abtastung: float = 1.0, ende: float | None = None) -> bool:
    """Zweite Definition: Die Zahl der Wartenden zur Zeit `ende` liegt bei höchstens c · D (gemessen: Mittel der letzten 20 Abtastwerte vor `ende`)."""
    ende = ende_fenster(p) if ende is None else ende
    k = int(ende / abtastung)
    fenster = lauf.schlange[max(0, k - 20):k]
    return bool(np.mean(fenster) <= p.c * p.D)


def verloren(p: Params, lauf: Lauf, ende: float | None = None) -> tuple[int, float]:
    """Zahl und Anteil der Anfragen mit Erstankunft in [Ansturmbeginn, ende) ohne Erfolg."""
    ende = ende_fenster(p) if ende is None else ende
    sel = (lauf.first >= p.spike_start) & (lauf.first < ende)
    ok = np.isfinite(lauf.done[sel])
    return int((~ok).sum()), float((~ok).mean()) if sel.any() else 0.0


def versuche_spaet(p: Params, lauf: Lauf, ende: float | None = None) -> float:
    """Mittlere Zahl der Versuche je Anfrage in den letzten 200 s des Zählfensters."""
    ende = ende_fenster(p) if ende is None else ende
    spaet = (lauf.first >= ende - LETZTE_ZEIT) & (lauf.first < ende)
    return float(lauf.n_att[spaet].mean()) if spaet.any() else 0.0


def erholungszeit(p: Params, lauf: Lauf, ende: float | None = None) -> float | None:
    """Sekunden nach dem Ansturmende bis zum Beginn der ersten fünf guten Fenster in Folge; None, wenn es sie nicht gibt."""
    ende = ende_fenster(p) if ende is None else ende
    anteil, _ = fenster_anteile(lauf, ende)
    start = int(np.ceil(p.spike_end / FENSTER))
    for k in range(start, len(anteil) - GUTE_FENSTER + 1):
        if np.all(anteil[k:k + GUTE_FENSTER] >= ERFOLGSSCHWELLE):
            return max(0.0, k * FENSTER - p.spike_end)
    return None


def kennzahlen(p: Params, lauf: Lauf, ende: float | None = None) -> dict:
    ende = ende_fenster(p) if ende is None else ende
    n_verloren, anteil = verloren(p, lauf, ende)
    return dict(erholt=erholt_fenster(p, lauf, ende), verloren=n_verloren, anteil=anteil, versuche_spaet=versuche_spaet(p, lauf, ende))


def verlauf(p: Params, lauf: Lauf, ende: float | None = None):
    """Für die Darstellung: Fensterbeginn, Erfolgsanteil und mittlere Versuchszahl je Anfrage des Fensters (nach der Zeit der Erstankunft)."""
    ende = ende_fenster(p) if ende is None else ende
    anteil, summe = fenster_anteile(lauf, ende)
    nb = len(anteil)
    idx = (lauf.first // FENSTER).astype(int)
    keep = idx < nb
    versuche = np.bincount(idx[keep], weights=lauf.n_att[keep].astype(float), minlength=nb)
    return np.arange(nb) * FENSTER, anteil, np.where(summe > 0, versuche / np.maximum(summe, 1), 0.0)


def rest_statistik(lauf: Lauf) -> dict:
    """Restzeit bis zum Zeitlimit beim Beginn der Bearbeitung (nur Beginne nach `restzeit_ab`): Median, Anteil rechtzeitig fertig, Zahl."""
    if not lauf.rest:
        return dict(n=0, median=float("nan"), rechtzeitig=float("nan"))
    r = np.array([x[0] for x in lauf.rest])
    ok = np.array([x[1] for x in lauf.rest])
    return dict(n=len(r), median=float(np.median(r)), rechtzeitig=float(ok.mean()))


def verloren_nachtraeglich(p: Params, lauf: Lauf, G: float, ende: float | None = None) -> int:
    """Zweite Definition der Gesamtgeduld: nicht als Verhalten, sondern nachträglich gezählt. Verloren ist, wer keinen Erfolg binnen G hat."""
    ende = ende_fenster(p) if ende is None else ende
    sel = (lauf.first >= p.spike_start) & (lauf.first < ende)
    gut = (lauf.done - lauf.first) <= G + 1e-9
    return int((sel & ~gut).sum())


def beobachtungsende(p: Params) -> float:
    return p.spike_end + beobachtung(p)
