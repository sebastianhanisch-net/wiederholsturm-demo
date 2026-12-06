"""Geschlossene Formeln: Dosisgrenze S*, Versorgungsbedingung, M/M/c (Anteil über dem Zeitlimit), Erlang B.

S* ist eine Näherung ohne Beweis: Wer t Sekunden nach Beginn eines Ansturms mit Rate lam_spitze kommt, findet etwa (lam_spitze - c) t Wartende vor
und wartet (lam_spitze - c) t / c Sekunden (Flüssigkeitsnäherung bei mittlerer Bearbeitungszeit 1 s). Das erreicht das Zeitlimit D bei
t = c D / (lam_spitze - c). Die Formeln für M/M/c und Erlang B sind Lehrbuchstoff (Orakel für r = 0 und K = 0)."""

import math


def lam_spitze(c: int, rho: float, mult: float) -> float:
    return rho * c * mult


def s_stern(c: int, D: float, rho: float, mult: float) -> float | None:
    """Dauer des Ansturms, ab der die Wartezeit das Zeitlimit erreicht (Näherung); None, wenn der Ansturm die Kapazität nicht übersteigt."""
    ueber = lam_spitze(c, rho, mult) - c
    return None if ueber <= 0 else c * D / ueber


def versorgung(c: int, rho: float, r: int) -> float:
    """lam (r + 1) / c: Scheitern alle Versuche, kommen lam (r + 1) Versuche je Sekunde an. Über 1 kann der Rückstau sich selbst erhalten."""
    return rho * (r + 1)


def erlang_b(c: int, a: float) -> float:
    """Blockierwahrscheinlichkeit bei Angebot a = lam / mu und c Servern (rekursiv)."""
    b = 1.0
    for n in range(1, c + 1):
        b = a * b / (n + a * b)
    return b


def erlang_c(c: int, a: float) -> float:
    """Wahrscheinlichkeit zu warten in der M/M/c-Schlange (a < c)."""
    b = erlang_b(c, a)
    return c * b / (c - a * (1.0 - b))


def mmc_anteil_ueber(c: int, rho: float, D: float) -> float:
    """Anteil der Anfragen, deren Verweilzeit (Warten plus Bearbeitung, Bearbeitungszeit exponentiell mit Mittel 1) in der M/M/c-Schlange über D liegt."""
    a = rho * c
    pw = erlang_c(c, a)
    theta = c - a                                   # Rate der Wartezeit, wenn gewartet wird
    if abs(theta - 1.0) < 1e-9:                     # Warten und Bearbeiten mit gleicher Rate: Summe ist Erlang-2
        gewartet = (1.0 + D) * math.exp(-D)
    else:
        gewartet = (theta * math.exp(-D) - math.exp(-theta * D)) / (theta - 1.0)
    return (1.0 - pw) * math.exp(-D) + pw * gewartet
