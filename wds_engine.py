"""Ereignissimulation des Online-Dienstes: Server, Warteschlange, Zeitlimit und Wiederholungen der Webseite.

Modell (alles erfunden, Zeiteinheit = mittlere Bearbeitungszeit = 1 s):
  * c gleiche Server, eine gemeinsame Warteschlange, Bearbeitung ohne Unterbrechung.
  * Eine Anfrage sendet einen Versuch. Er hat ein Zeitlimit D ab dem Absenden. Erfolg = Antwort innerhalb D dieses Versuchs
    (Gleichheit zählt als Erfolg). Sonst sendet die Webseite höchstens r-mal neu; ein abgewiesener Versuch gilt sofort als gescheitert.
  * Der Server weiß vom Zeitlimit nichts, außer die gewählte Regel verlangt es (`drop`, `aufgeben`).
  * Gesamtgeduld G (Verhalten): Nach G ab dem ersten Absenden gibt es keinen neuen Versuch, und ein Erfolg zählt nur bis dahin.
  * Wiederholbudget: Token-Eimer, jede Wiederholung kostet 1, Gutschrift b je Erstanfrage oder je Erfolg.

Ereignisreihenfolge bei gleicher Zeit: Bearbeitungsende vor Ablauf des Zeitlimits vor Absenden.

Die Funktion `simuliere` bekommt alle Zufallsgrößen fertig (Bearbeitungszeit, Abstand, Zeitlimit je Anfrage und Versuch): Dieselben
Zahlen gelten für jede Regel (gemeinsame Zufallszahlen), und Tests setzen sie von Hand. Die Ziehung steht in wds_zufall.py.
Herkunft: eigene Umsetzung für diese Demo; keine Funktionen aus anderen Demos."""

from collections import deque
from dataclasses import dataclass, field, replace
from heapq import heapify, heappop, heappush

import numpy as np

FERTIG, LIMIT, SENDEN = 0, 1, 2          # Reihenfolge bei gleicher Zeit
WARTET, LAEUFT, WEG = 0, 1, 2            # Zustand eines Versuchs
AUFGEBEN = ("nichts", "wartende", "alles", "bis_beginn")


@dataclass(frozen=True)
class Params:
    c: int = 10                       # Server
    rho: float = 0.7                  # Last der Erstanfragen (Anteil der Kapazität)
    D: float = 10.0                   # Zeitlimit je Versuch (Mittel, wenn zufällig)
    r: int = 3                        # Wiederholungen je Anfrage
    delay: float = 0.1                # Grundabstand zwischen zwei Versuchen (s); Zufallsabstand gleichverteilt 0 bis 2 * delay
    factor: float = 1.0               # Zurückweichen: Abstand je Wiederholung mal factor
    budget: str = "none"              # none | anfrage | erfolg
    b: float = 0.02                   # Gutschrift des Wiederholbudgets
    cap: float = 10.0                 # Größe des Eimers (startet voll)
    K: int | None = None              # Warteplätze (ohne die Server); None = unbegrenzt
    order: str = "fifo"               # fifo | lifo
    drop: float | str | None = None   # Verwerfen beim Entnehmen: Alter > drop; "aufgegeben": nur wer schon aufgegeben hat
    aufgeben: str = "nichts"          # was beim Aufgeben geschieht: nichts | wartende | alles | bis_beginn
    geduld: str = "fest"              # Zeitlimit je Versuch: fest | gleich (0,5 D bis 1,5 D) | exp (Mittel D)
    G: float | None = None            # Gesamtgeduld (s) als Verhalten; None = unbegrenzt
    service: str = "exp"              # Bearbeitungszeit: exp | fest | hyper (cv² = 4)
    spike_start: float = 100.0        # Beginn des Ansturms (s)
    spike_len: float = 60.0           # Dauer des Ansturms (s)
    mult: float = 2.0                 # Ankunftsrate im Ansturm = mult mal die normale
    horizon: float | None = None      # Ende der Simulation; None = horizont(p)
    beob: float | None = None         # Beobachtung nach dem Ansturm (s); None = beobachtung(p)

    def mit(self, **kw):
        return replace(self, **kw)

    @property
    def lam(self) -> float:
        """Rate der Erstanfragen je Sekunde im Normalbetrieb."""
        return self.rho * self.c

    @property
    def spike_end(self) -> float:
        return self.spike_start + self.spike_len


def beobachtung(p: Params) -> float:
    """Beobachtungszeit nach dem Ansturmende (s): mindestens 600 s, bei langem Zeitlimit mehr."""
    return p.beob if p.beob is not None else max(600.0, 40.0 * p.D)


def marge(p: Params) -> float:
    """Zeit hinter dem Ende des Zählfensters, in der jede Anfrage aus dem Fenster noch zu Ende kommt."""
    versuche = sum(2.0 * p.delay * p.factor ** k + p.D for k in range(p.r)) + p.D
    if p.G is not None:
        versuche = min(versuche, p.G + p.D)
    return max(100.0, 5.0 * p.D, versuche + 10.0)


def ende_fenster(p: Params) -> float:
    """Ende des Fensters, in dem Anfragen für die Kennzahlen zählen."""
    return p.spike_end + beobachtung(p)


def horizont(p: Params) -> float:
    return p.horizon if p.horizon is not None else ende_fenster(p) + marge(p)


@dataclass
class Lauf:
    first: np.ndarray                # Zeit des ersten Absendens je Anfrage
    done: np.ndarray                 # Zeit des Erfolgs (inf: kein Erfolg)
    n_att: np.ndarray                # Zahl der abgesendeten Versuche je Anfrage
    arbeit: float                    # Server-Zeit: Summe der Bearbeitungsdauern (bei Abbruch nur die gelaufene Zeit)
    nuetzlich: float                 # davon für Versuche, die rechtzeitig fertig wurden und zählten
    belegt: float                    # Integral der belegten Server über die Zeit (zweiter Weg zur Server-Zeit)
    abgewiesen: int                  # abgewiesene Versuche (Warteschlange voll)
    rest: list = field(default_factory=list)      # (Restzeit bis zum Zeitlimit beim Beginn, rechtzeitig fertig) je Beginn
    schlange: list = field(default_factory=list)  # Zahl der Wartenden, alle `sample` Sekunden
    ende: float = 0.0                # Zeit des letzten verarbeiteten Ereignisses


def simuliere(p: Params, ankuenfte, s, gap, d, r_i=None, sample=None, restzeit_ab=None) -> Lauf:
    """Ein Lauf. `ankuenfte`: Zeiten der Erstanfragen (aufsteigend); `s`, `gap`, `d`: je Anfrage und Versuch die Bearbeitungszeit,
    der Abstand nach dem Scheitern dieses Versuchs und das Zeitlimit; `r_i`: Wiederholungen je Anfrage (Standard: p.r für alle)."""
    n = len(ankuenfte)
    first = [float(x) for x in ankuenfte]
    done = [float("inf")] * n
    n_att = [0] * n
    horizon = horizont(p)
    r_max = p.r
    K, lifo, drop, aufgeben, G = p.K, p.order == "lifo", p.drop, p.aufgeben, p.G
    if aufgeben not in AUFGEBEN:
        raise ValueError(aufgeben)
    ev = [(t, SENDEN, i, i, 0) for i, t in enumerate(first)]
    heapify(ev)
    seq = n
    q = deque()
    wartend = 0                 # lebende wartende Versuche (die Schlange enthält außerdem weggefallene, die beim Entnehmen übersprungen werden)
    free = p.c
    tokens = p.cap
    arbeit = nuetzlich = belegt = 0.0
    abgewiesen = 0
    rest, schlange = [], []
    naechste = 0.0
    letzte = 0.0
    now = 0.0

    def push(t, typ, a=None, b=None):
        nonlocal seq
        seq += 1
        heappush(ev, (t, typ, seq, a, b))

    def scheitert(zeit, att):
        """Der Versuch ist gescheitert (Zeitlimit oder abgewiesen): Wiederholung planen, falls erlaubt."""
        nonlocal tokens
        i, k = att[0], att[1]
        if k >= (r_max if r_i is None else r_i[i]):
            return
        if p.budget != "none" and tokens < 1.0:
            return
        t = zeit + gap[i][k]
        if G is not None and t > first[i] + G:
            return
        if p.budget != "none":
            tokens -= 1.0
        push(t, SENDEN, i, k + 1)

    def beginne(zeit, att):
        nonlocal free, arbeit
        i, k = att[0], att[1]
        att[5] = LAEUFT
        att[6] = zeit
        free -= 1
        dauer = s[i][k]
        arbeit += dauer
        if restzeit_ab is not None and zeit >= restzeit_ab:
            rest.append((att[3] - zeit, zeit + dauer <= att[3]))
        push(zeit + dauer, FERTIG, att)

    def weiter(zeit):
        """Freie Server nehmen die nächsten Versuche aus der Schlange (Ankunftsfolge oder neueste zuerst)."""
        nonlocal wartend
        while q and free > 0:
            att = q.pop() if lifo else q.popleft()
            if att[5] == WEG:
                continue
            wartend -= 1
            if drop is not None and (not att[4] if drop == "aufgegeben" else zeit - att[2] > drop):
                att[5] = WEG
                continue
            beginne(zeit, att)

    while ev:
        now, typ, _, a, b = heappop(ev)
        if now > horizon:
            now = letzte
            break
        if sample is not None:
            while naechste <= now:
                schlange.append(wartend)
                naechste += sample
        belegt += (p.c - free) * (now - letzte)
        letzte = now
        if typ == SENDEN:
            i, k = a, b
            n_att[i] += 1
            if k == 0 and p.budget == "anfrage":
                tokens = min(p.cap, tokens + p.b)
            att = [i, k, now, now + d[i][k], True, WARTET, None]   # Anfrage, Versuch, gesendet, Frist, offen, Zustand, Beginn
            if free > 0:
                beginne(now, att)
            elif K is None or wartend < K:
                q.append(att)
                wartend += 1
            else:
                att[4] = False
                att[5] = WEG
                abgewiesen += 1
                scheitert(now, att)
                continue
            push(att[3], LIMIT, att)
        elif typ == LIMIT:
            att = a
            if not att[4]:
                continue
            if aufgeben == "bis_beginn" and att[5] == LAEUFT:
                continue                       # wer drankommt, bleibt: das Zeitlimit zählt nur bis zum Beginn
            att[4] = False
            if att[5] == WARTET and aufgeben != "nichts":
                att[5] = WEG                   # Wartende Aufgegebene werden entfernt
                wartend -= 1
            elif att[5] == LAEUFT and aufgeben == "alles":
                free += 1                      # die laufende Bearbeitung endet sofort
                arbeit -= att[6] + s[att[0]][att[1]] - now
                att[5] = WEG
                scheitert(now, att)
                weiter(now)
                continue
            scheitert(now, att)
        else:
            att = a
            if att[5] != LAEUFT:
                continue                       # abgebrochen
            free += 1
            att[5] = WEG
            if att[4]:
                att[4] = False
                i = att[0]
                if G is None or now <= first[i] + G:
                    done[i] = min(done[i], now)
                    nuetzlich += s[i][att[1]]
                if p.budget == "erfolg":
                    tokens = min(p.cap, tokens + p.b)
            weiter(now)
    return Lauf(first=np.array(first), done=np.array(done), n_att=np.array(n_att), arbeit=arbeit, nuetzlich=nuetzlich,
                belegt=belegt, abgewiesen=abgewiesen, rest=rest, schlange=schlange, ende=now)
