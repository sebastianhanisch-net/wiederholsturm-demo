"""Zufallsgrößen eines Laufs: Ankünfte, Bearbeitungszeiten, Zufallsabstände und Zeitlimits.

Zufall: numpy `default_rng(SeedSequence([Zufalls-Seed, Zweck]))`, je Zweck ein eigener Strom. Je Anfrage und Versuch sind Bearbeitungszeit,
Abstand und Zeitlimit vorab gezogen, damit jede Regel dieselben Zufallszahlen sieht (gemeinsame Zufallszahlen). Warum nicht SplitMix64
(DEMO-PLAYBOOK §5): Die Vorlage braucht 36 µs je Exponentialzahl (gemessen auf dem Bau-Rechner); ein Lauf zieht über 40 000 Zahlen,
Messreihen mit tausenden Läufen und die Live-Rechnung (unter 2 Sekunden) wären damit nicht zu halten. Zahlen aus Zufallsläufen stehen
deshalb in den Tests als Band, nicht exakt (die Exponentialzahlen hängen an der C-Bibliothek, `log1p`)."""

from dataclasses import dataclass

import numpy as np

from wds_engine import Params, horizont

R_MAX = 5                     # größte Zahl der Wiederholungen, für die Zufallszahlen gezogen werden
HYPER_Q = 0.5 * (1.0 + np.sqrt(3.0 / 5.0))   # hyperexponentiell mit gleichen Mitteln der zwei Phasen: Mittel 1, cv² = 4

ZWECK_BASIS, ZWECK_ANSTURM, ZWECK_BEARB, ZWECK_ABSTAND, ZWECK_GEDULD = 0, 1, 2, 3, 4


@dataclass
class Ziehung:
    ankuenfte: np.ndarray
    s: list        # Bearbeitungszeit je Anfrage und Versuch
    gap: list      # Abstand nach dem Scheitern von Versuch k (bis Versuch k + 1)
    d: list        # Zeitlimit je Anfrage und Versuch


def _strom(seed: int, zweck: int):
    return np.random.default_rng(np.random.SeedSequence([int(seed), zweck]))


def _poisson(gen, rate: float, a: float, b: float) -> np.ndarray:
    """Ankunftszeiten eines Poisson-Stroms in [a, b)."""
    if rate <= 0 or b <= a:
        return np.empty(0)
    m = int(rate * (b - a) + 10 * np.sqrt(rate * (b - a)) + 30)
    t = a + np.cumsum(gen.exponential(1.0 / rate, m))
    assert t[-1] > b
    return t[t < b]


def bearbeitung(gen, art: str, shape):
    if art == "exp":
        return gen.exponential(1.0, shape)
    if art == "fest":
        return np.ones(shape)
    if art == "hyper":
        # Paare (Phase, Exponentialzahl) in einem Zug gezogen: eine kürzere oder längere Matrix ändert die ersten Zeilen nicht
        uv = gen.random(tuple(shape) + (2,))
        e = -np.log1p(-uv[..., 1])
        return np.where(uv[..., 0] < HYPER_Q, e / (2 * HYPER_Q), e / (2 * (1 - HYPER_Q)))
    raise ValueError(art)


def geduld(gen, art: str, D: float, shape):
    if art == "fest":
        return np.full(shape, float(D))
    if art == "gleich":
        return gen.uniform(0.5 * D, 1.5 * D, shape)
    if art == "exp":
        return gen.exponential(D, shape)
    raise ValueError(art)


def ziehe(p: Params, seed: int) -> Ziehung:
    """Alle Zufallsgrößen eines Laufs; hängt von p nur über Last, Ansturm, Verteilungen und Abstandsskala ab, nicht von den Regeln."""
    assert p.r <= R_MAX
    lam = p.lam
    h = horizont(p)
    basis = _poisson(_strom(seed, ZWECK_BASIS), lam, 0.0, h)
    zusatz = _poisson(_strom(seed, ZWECK_ANSTURM), lam * (p.mult - 1.0), p.spike_start, min(p.spike_end, h))
    nb, nz = len(basis), len(zusatz)
    form = (R_MAX + 1,)

    def spalten(zweck, zieh):
        # Basis- und Ansturm-Anfragen haben je einen eigenen Strom: eine Änderung der Ansturmdauer lässt die Basis-Anfragen unberührt
        return np.concatenate([zieh(_strom(seed, zweck), (nb,) + form), zieh(_strom(seed, zweck + 100), (nz,) + form)])

    s = spalten(ZWECK_BEARB, lambda g, sh: bearbeitung(g, p.service, sh))
    u = spalten(ZWECK_ABSTAND, lambda g, sh: g.random(sh))
    d = spalten(ZWECK_GEDULD, lambda g, sh: geduld(g, p.geduld, p.D, sh))
    ank = np.concatenate([basis, zusatz])
    reihenfolge = np.argsort(ank, kind="stable")
    skala = 2.0 * p.delay * p.factor ** np.arange(R_MAX + 1)
    gap = u * skala[None, :]
    return Ziehung(ank[reihenfolge], s[reihenfolge].tolist(), gap[reihenfolge].tolist(), d[reihenfolge].tolist())
