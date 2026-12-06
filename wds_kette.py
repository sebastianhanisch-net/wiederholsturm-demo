"""Exakte Markov-Kette (stationär) für ein kleines System: ein Server, K Warteplätze, Zeitlimit und Wartezeit bis zur Wiederholung exponentiell.

Modell der Kette (nicht das der Simulation im Hauptteil; die Simulation läuft für den Vergleich mit denselben Annahmen):
  * Erstanfragen mit Rate lam, Bearbeitungszeit exponentiell mit Mittel 1, Zeitlimit je Versuch exponentiell mit Mittel D.
  * Nach jedem Scheitern (Zeitlimit oder abgewiesen) wiederholt die Webseite mit Wahrscheinlichkeit q nach einer Wartezeit Exp(nu),
    sonst gibt sie auf (also keine feste Obergrenze der Wiederholungen); die Zahl der Wiederholer ("Orbit") ist bei M abgeschnitten.
  * Regeln: "fifo" (Ankunftsfolge, der Server bearbeitet auch Aufgegebenes), "lifo" (neueste zuerst), "drop" (beim Entnehmen werden Versuche
    übersprungen, deren Kunde schon aufgegeben hat), "abbruch" (Aufgegebene verschwinden sofort, auch die laufende Bearbeitung endet),
    "beginn" (das Zeitlimit zählt nur bis zum Beginn der Bearbeitung).
Zustand bei fifo, lifo, drop: die Bitfolge der Versuche im System (Position 0 in Bearbeitung, 1 = Kunde wartet noch, 0 = abgelaufen, der Server
weiß es nicht) und die Zahl der Wiederholer. Bei abbruch genügt die Zahl der Versuche im System, bei beginn die Zahl der Wartenden und ob der Server
arbeitet. Gelöst wird pi Q = 0 mit scipy.sparse; die Abschneideprobe (M = 60 gegen 90) ist ein Test.
Herkunft: eigene Umsetzung für diese Demo."""

import itertools

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

REGELN = ("fifo", "lifo", "drop", "abbruch", "beginn")
K_MAX = 6          # größte Zahl der Warteplätze (die Zustandszahl wächst wie 2^K)
M_STANDARD = 60


def _bitfolgen(K):
    folgen = [()]
    for laenge in range(1, K + 2):
        folgen += list(itertools.product((0, 1), repeat=laenge))
    return folgen


def _bauen_bits(lam, D, q, nu, K, M, regel):
    folgen = _bitfolgen(K)
    sid = {s: i for i, s in enumerate(folgen)}
    breite = M + 1
    zeilen, spalten, werte = [], [], []

    def add(a, s, m, rate):
        b = sid[s] * breite + m
        if a != b and rate > 0:
            zeilen.append(a)
            spalten.append(b)
            werte.append(rate)

    def naechster(s):
        rest = s[1:]
        if regel == "drop":                       # Übersprungen werden nur die, die am Kopf liegen und schon aufgegeben haben
            while rest and not rest[0]:
                rest = rest[1:]
        if regel == "lifo" and rest:
            rest = (rest[-1],) + rest[:-1]       # der neueste Versuch rückt nach
        return rest

    for s in folgen:
        voll = len(s) >= K + 1
        for m in range(breite):
            a = sid[s] * breite + m
            if not voll:
                add(a, s + (1,), m, lam)                         # neue Anfrage
            else:
                add(a, s, min(M, m + 1), lam * q)                # abgewiesen: scheitert sofort, wiederholt mit Wahrscheinlichkeit q
            if m:
                if not voll:
                    add(a, s + (1,), m - 1, m * nu)              # Wiederholer kommt an
                else:
                    add(a, s, m - 1, m * nu * (1 - q))           # abgewiesen und gibt auf (mit q kehrt er in den Orbit zurück: kein Übergang)
            if s:
                add(a, naechster(s), m, 1.0)                     # Bearbeitung fertig
            for pos, bit in enumerate(s):
                if bit:                                          # Zeitlimit dieses Versuchs läuft ab
                    t = s[:pos] + (0,) + s[pos + 1:]
                    add(a, t, min(M, m + 1), q / D)
                    add(a, t, m, (1 - q) / D)
    n = len(folgen) * breite
    kopf = np.repeat([1 if (s and s[0]) else 0 for s in folgen], breite)       # Erfolg: der in Bearbeitung hat noch einen wartenden Kunden
    n_sys = np.repeat([len(s) for s in folgen], breite)
    orbit = np.tile(np.arange(breite), len(folgen))
    return n, zeilen, spalten, werte, dict(erfolg=kopf, n=n_sys, orbit=orbit, grenze=orbit == M)


def _bauen_abbruch(lam, D, q, nu, K, M):
    breite = M + 1
    zeilen, spalten, werte = [], [], []

    def idx(n, m):
        return n * breite + m

    def add(a, b, rate):
        if a != b and rate > 0:
            zeilen.append(a)
            spalten.append(b)
            werte.append(rate)

    for n in range(K + 2):
        for m in range(breite):
            a = idx(n, m)
            if n < K + 1:
                add(a, idx(n + 1, m), lam)
            else:
                add(a, idx(n, min(M, m + 1)), lam * q)
            if m:
                if n < K + 1:
                    add(a, idx(n + 1, m - 1), m * nu)
                else:
                    add(a, idx(n, m - 1), m * nu * (1 - q))
            if n:
                add(a, idx(n - 1, m), 1.0)                       # Bearbeitung fertig (Erfolg)
                add(a, idx(n - 1, min(M, m + 1)), n * q / D)      # ein Versuch läuft ab, der Kunde kommt mit Wahrscheinlichkeit q wieder
                add(a, idx(n - 1, m), n * (1 - q) / D)
    nn = (K + 2) * breite
    n_arr = np.repeat(np.arange(K + 2), breite)
    orbit = np.tile(np.arange(breite), K + 2)
    return nn, zeilen, spalten, werte, dict(erfolg=(n_arr > 0).astype(float), n=n_arr, orbit=orbit, grenze=orbit == M)


def _bauen_beginn(lam, D, q, nu, K, M):
    """Zustand (w, b, m): w Wartende, b = 1 wenn der Server arbeitet, m Wiederholer. Nur Wartende haben ein Zeitlimit."""
    breite = M + 1
    zeilen, spalten, werte = [], [], []
    zustaende = [(w, b) for b in (0, 1) for w in range(K + 1) if not (b == 0 and w > 0)]
    sid = {z: i for i, z in enumerate(zustaende)}

    def add(a, z, m, rate):
        bb = sid[z] * breite + m
        if a != bb and rate > 0:
            zeilen.append(a)
            spalten.append(bb)
            werte.append(rate)

    for (w, b) in zustaende:
        voll = w + b >= K + 1
        for m in range(breite):
            a = sid[(w, b)] * breite + m
            ziel = (0, 1) if b == 0 else (w + 1, 1)
            if not voll:
                add(a, ziel, m, lam)
            else:
                add(a, (w, b), min(M, m + 1), lam * q)
            if m:
                if not voll:
                    add(a, ziel, m - 1, m * nu)
                else:
                    add(a, (w, b), m - 1, m * nu * (1 - q))
            if b:
                add(a, (w - 1, 1) if w else (0, 0), m, 1.0)       # fertig; der nächste Wartende beginnt (und bleibt)
            if w:
                add(a, (w - 1, b), min(M, m + 1), w * q / D)      # ein Wartender gibt auf
                add(a, (w - 1, b), m, w * (1 - q) / D)
    nn = len(zustaende) * breite
    erfolg = np.repeat([float(b) for (w, b) in zustaende], breite)
    n_sys = np.repeat([w + b for (w, b) in zustaende], breite)
    orbit = np.tile(np.arange(breite), len(zustaende))
    return nn, zeilen, spalten, werte, dict(erfolg=erfolg, n=n_sys, orbit=orbit, grenze=orbit == M)


def stationaer(Q) -> np.ndarray:
    """Stationäre Verteilung: pi Q = 0, Summe 1 (eine Gleichung ersetzt, dünn besetzt gelöst)."""
    A = Q.T.tocsc()
    x = spsolve(A[1:, 1:], -A[1:, 0].toarray().ravel())
    pi = np.concatenate([[1.0], x])
    return pi / pi.sum()


def kette(regel: str, lam: float, D: float, q: float, nu: float, K: int, M: int = M_STANDARD) -> dict:
    """Stationäre Kennzahlen der exakten Kette: Erfolg je Anfrage, mittlere Zahl der Versuche im System, Versuche je Anfrage, Wahrscheinlichkeit
    des abgeschnittenen Orbits (Maß für den Abschneidefehler)."""
    if regel not in REGELN:
        raise ValueError(regel)
    if not 0 <= K <= K_MAX:
        raise ValueError(f"K = {K} liegt außerhalb von 0 bis {K_MAX}")
    if not 0.0 <= q <= 1.0 or lam <= 0 or D <= 0 or nu <= 0:
        raise ValueError("lam, D, nu > 0 und 0 <= q <= 1 verlangt")
    if regel == "abbruch":
        n, z, s, w, info = _bauen_abbruch(lam, D, q, nu, K, M)
    elif regel == "beginn":
        n, z, s, w, info = _bauen_beginn(lam, D, q, nu, K, M)
    else:
        n, z, s, w, info = _bauen_bits(lam, D, q, nu, K, M, regel)
    Q = sparse.coo_matrix((w, (z, s)), shape=(n, n)).tocsr()
    Q = (Q - sparse.diags(np.asarray(Q.sum(axis=1)).ravel())).tocsr()
    pi = stationaer(Q)
    return dict(erfolg=float(pi @ info["erfolg"]) / lam, n_system=float(pi @ info["n"]),
                versuche=(lam + nu * float(pi @ info["orbit"])) / lam, p_grenze=float(pi[info["grenze"]].sum()), zustaende=n)


def simulation_zum_modell(regel: str, lam: float, D: float, q: float, nu: float, K: int, seeds, horizont: float = 8000.0) -> dict:
    """Simulation mit denselben Annahmen wie die Kette (ein Server, Zeitlimit und Wartezeit bis zur Wiederholung exponentiell, Wiederholung mit
    Wahrscheinlichkeit q nach jedem Scheitern, also eine geometrische Zahl der Wiederholungen): Erfolg je Anfrage und Versuche je Anfrage, Mittel über die Seeds
    mit Standardfehler. Die Engine bekommt die Zahl der Wiederholungen je Anfrage über `r_i`; alle Anfragen bis 200 s vor dem Ende zählen."""
    from wds_engine import Params, simuliere
    R = 60
    reihe = []
    for seed in seeds:
        g = np.random.default_rng(np.random.SeedSequence([int(seed), 77]))
        m = int(lam * horizont * 1.2 + 100)
        ank = np.cumsum(g.exponential(1 / lam, m))
        ank = ank[ank < horizont]
        n = len(ank)
        s = g.exponential(1.0, (n, R))
        gap = g.exponential(1 / nu, (n, R))
        d = g.exponential(D, (n, R))
        u = g.random(n)
        r_i = np.minimum(np.floor(np.log(u) / np.log(q)), R - 2).astype(int) if 0 < q < 1 else np.full(n, R - 2 if q >= 1 else 0)
        kw = dict(fifo={}, lifo=dict(order="lifo"), drop=dict(drop="aufgegeben"), abbruch=dict(aufgeben="alles"), beginn=dict(aufgeben="bis_beginn"))[regel]
        lauf = simuliere(Params(c=1, K=K, horizon=horizont, **kw), ank, s.tolist(), gap.tolist(), d.tolist(), r_i=r_i.tolist())
        wahl = ank < horizont - 200
        reihe.append((float(np.isfinite(lauf.done)[wahl].mean()), float(lauf.n_att[wahl].mean())))
    a = np.array(reihe)
    se = a.std(axis=0, ddof=1) / np.sqrt(len(a)) if len(a) > 1 else np.zeros(2)
    return dict(erfolg=float(a[:, 0].mean()), versuche=float(a[:, 1].mean()), se_erfolg=float(se[0]), se_versuche=float(se[1]))
