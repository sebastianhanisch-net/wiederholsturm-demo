"""Einstellungen, Läufe und Verdikte der Demo. Verdikte sind reine Funktionen `verdict_*(...) -> (Art, Text)`: Die App ruft st.<Art>(Text),
tests/test_verdicts.py prüft Schwellen und jede Zahl im Text an handgesetzten Werten.

Verdikte aus einem Lauf beginnen mit „In diesem Lauf (Zufalls-Seed s)“; Zählungen „x von n Läufen“ stammen aus den vorgerechneten Tabellen
(wds_frozen.py) oder von einem Knopf, der n Läufe rechnet. Die Voraussetzung (das Zeitlimit läuft bis zur Antwort, und Server-Zeit fließt in
Versuche, die nicht mehr rechtzeitig fertig werden) steht neben jeder Aussage über die Störung."""

from dataclasses import dataclass, fields

import numpy as np

import wds_constants as C
import wds_kennzahlen as KZ
from wds_engine import Params, ende_fenster, simuliere
from wds_zufall import ziehe

VORAUSSETZUNG = ("Voraussetzung: Das Zeitlimit läuft bis zur Antwort, und die Server stecken weiter Zeit in Versuche, die nicht mehr rechtzeitig "
                 "fertig werden; nur Wartende zu entfernen reicht meist nicht (Grundfall und 19 bis 25 von 27 gemessenen Lagen).")


# ---------------------------------------------------------------- Einstellungen

@dataclass(frozen=True)
class Settings:
    c: int = C.DEFAULT_C
    last: int = C.DEFAULT_LAST
    service: str = C.DEFAULT_SERVICE
    dauer: int = C.DEFAULT_DAUER
    faktor: float = C.DEFAULT_FAKTOR
    D: float = C.DEFAULT_D
    geduld: str = C.DEFAULT_GEDULD
    r: int = C.DEFAULT_R
    abstand: float = C.DEFAULT_ABSTAND
    verdopplung: bool = False
    budget: str = "kein"
    G: float = C.DEFAULT_G
    K: str = "unbegrenzt"
    order: str = "fifo"
    reserve: str = "aus"
    aufgeben: str = "nichts"
    dsrv: str = "gleich"
    seed: int = C.DEFAULT_SEED


def settings_aus_zustand(zustand) -> Settings:
    """Settings aus dem Session State (Schlüssel wie in wds_presets.SETTING_SPECS)."""
    from wds_presets import PRESET_KEYS, SETTING_SPECS
    return Settings(**{k: zustand.get(sk, SETTING_SPECS[sk].default) for k, sk in PRESET_KEYS.items()})


def server_zeitlimit(s: Settings) -> float:
    """Zeitlimit, mit dem der Server rechnet (Warteplätze, Verwerfen): das der Webseite oder ein eigener Wert."""
    return s.D if s.dsrv == "gleich" else float(s.dsrv)


def zu_params(s: Settings) -> Params:
    """Übersetzt die Einstellungen der Seitenleiste in die Parameter der Simulation."""
    d_srv = server_zeitlimit(s)
    art, _, b = s.budget.partition("_")
    return Params(
        c=s.c, rho=s.last / 100.0, D=s.D, r=s.r, delay=s.abstand * s.D, factor=2.0 if s.verdopplung else 1.0,
        budget="none" if s.budget == "kein" else art, b=float(b) if b else 0.02, cap=C.BUDGET_EIMER,
        K=None if s.K == "unbegrenzt" else int(round(float(s.K) * s.c * d_srv)), order=s.order,
        drop=None if s.reserve == "aus" else d_srv - min(float(s.reserve), d_srv),
        aufgeben=s.aufgeben, geduld=s.geduld, G=s.G * s.D, service=s.service,
        spike_start=C.SPIKE_START, spike_len=float(s.dauer), mult=float(s.faktor))


def ohne_server_regeln(p: Params) -> Params:
    """Derselbe Dienst ohne jede Regel am Server: Ankunftsfolge, unbegrenzte Schlange, nichts verworfen, beim Aufgeben geschieht nichts."""
    return p.mit(K=None, order="fifo", drop=None, aufgeben="nichts")


def naive_webseite(p: Params) -> Params:
    """Die Webseite wie im Grundfall: drei Wiederholungen nach 0,01 D, ohne Zurückweichen, ohne Budget (die Gesamtgeduld bleibt)."""
    return p.mit(r=3, delay=0.01 * p.D, factor=1.0, budget="none")


def hat_server_regeln(p: Params) -> bool:
    return not (p.K is None and p.order == "fifo" and p.drop is None and p.aufgeben == "nichts")


def gleicht_grundfall(s: Settings, ausser=("seed",)) -> bool:
    """Gleicht s dem Grundfall (der Voreinstellung) in allen Feldern außer den genannten?"""
    basis = Settings()
    return all(getattr(s, f.name) == getattr(basis, f.name) for f in fields(Settings) if f.name not in ausser)


# ---------------------------------------------------------------- Lauf und Ergebnis

@dataclass
class Ergebnis:
    erholt: bool
    verloren: int
    anteil: float
    versuche_spaet: float
    erholungszeit: float | None
    vergeblich: float                # Anteil der Server-Zeit, der in Versuche ohne zählenden Erfolg floss
    t: np.ndarray                    # Fensterbeginn (s)
    erfolg: np.ndarray               # Erfolgsanteil je Fenster
    versuche: np.ndarray             # mittlere Versuche je Anfrage je Fenster
    schlange_t: np.ndarray
    schlange: np.ndarray             # Wartende (alle SAMPLE_SCHLANGE Sekunden)
    rest_n: int = 0
    rest_median: float = float("nan")
    rest_rechtzeitig: float = float("nan")
    rest_werte: np.ndarray | None = None


def rechne(p: Params, seed: int, restzeit: bool = False) -> Ergebnis:
    """Ein Lauf mit allen Größen der Anzeige. `restzeit`: Restzeit bis zum Zeitlimit beim Beginn der Bearbeitung (Beginne ab 200 s nach dem Ansturm)."""
    z = ziehe(p, seed)
    lauf = simuliere(p, z.ankuenfte, z.s, z.gap, z.d, sample=C.SAMPLE_SCHLANGE, restzeit_ab=p.spike_end + 200.0 if restzeit else None)
    k = KZ.kennzahlen(p, lauf)
    t, erfolg, versuche = KZ.verlauf(p, lauf)
    rest = KZ.rest_statistik(lauf)
    return Ergebnis(
        erholt=k["erholt"], verloren=k["verloren"], anteil=k["anteil"], versuche_spaet=k["versuche_spaet"], erholungszeit=KZ.erholungszeit(p, lauf),
        vergeblich=0.0 if lauf.arbeit <= 0 else 1.0 - lauf.nuetzlich / lauf.arbeit, t=t, erfolg=erfolg, versuche=versuche,
        schlange_t=np.arange(len(lauf.schlange)) * C.SAMPLE_SCHLANGE, schlange=np.array(lauf.schlange, dtype=float),
        rest_n=rest["n"], rest_median=rest["median"], rest_rechtzeitig=rest["rechtzeitig"],
        rest_werte=np.array([x[0] for x in lauf.rest]) if restzeit else None)


def zehn_laeufe(p: Params, seed: int, n: int = C.ZEHN_LAEUFE) -> int:
    """Zahl der erholten Läufe unter n Läufen mit den Zufalls-Seeds seed, seed + 1, ..."""
    gut = 0
    for i in range(n):
        z = ziehe(p, seed + i)
        gut += KZ.erholt_fenster(p, simuliere(p, z.ankuenfte, z.s, z.gap, z.d))
    return gut


# ---------------------------------------------------------------- Formatierung

def de(x: float, nd: int = 1) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{nd}f}".replace(".", ",")


def ganz(n: float) -> str:
    """Ganze Zahl mit Tausenderpunkt (nur die Zahl wird umformatiert, nie ein ganzer Satz)."""
    return f"{int(n + 0.5):,}".replace(",", ".") if n >= 0 else f"-{int(-n + 0.5):,}".replace(",", ".")


def lauf_praefix(seed: int) -> str:
    return f"In diesem Lauf (Zufalls-Seed {seed})"


def voraussetzung_satz(aufgeben: str, service: str = "exp") -> str:
    """Die Voraussetzung in der Fassung, die zur Einstellung „Was geschieht beim Aufgeben?“ passt."""
    if aufgeben == "nichts":
        return VORAUSSETZUNG
    if aufgeben == "wartende":
        return ("Voraussetzung: Das Zeitlimit läuft bis zur Antwort, und angefangene Versuche, die nicht mehr rechtzeitig fertig werden, laufen weiter; "
                "wartende Aufgegebene zu entfernen reicht meist nicht.")
    if aufgeben == "alles":
        if service == "fest":
            return ("Voraussetzung: Das Zeitlimit läuft bis zur Antwort. Auch wenn das Aufgeben die laufende Bearbeitung beendet, bleibt bei fester "
                    "Bearbeitungszeit die angefangene Arbeit verloren: Server-Zeit fließt weiter in Versuche, die nicht mehr rechtzeitig fertig werden.")
        return ("Voraussetzung: Das Zeitlimit läuft bis zur Antwort. Endet beim Aufgeben auch die laufende Bearbeitung, ist sie bei schwankender "
                "Bearbeitungszeit abgeschwächt; bei fester bliebe sie erfüllt.")
    return ("Voraussetzung nicht erfüllt: Das Zeitlimit zählt hier nur bis zum Beginn der Bearbeitung, es fließt keine Server-Zeit in Versuche, "
            "die nicht mehr rechtzeitig fertig werden.")


# ---------------------------------------------------------------- Kernfragen

def verdict_erholt(p: Params, seed: int, e: Ergebnis, e_ohne: Ergebnis | None) -> tuple[str, str]:
    """Kernfrage 1: Erholt sich der Dienst nach dem Ansturm?"""
    ende = ende_fenster(p)
    k = lauf_praefix(seed)
    if p.spike_len <= 0:
        if e.erholt:
            return "info", f"{k} gibt es keinen Ansturm, und der Dienst bleibt stabil (nach t = {de(p.spike_start, 0)} s mindestens 90 % beantwortet)."
        return "warning", (f"{k} bricht der Dienst auch ohne Ansturm zusammen: Das Zeitlimit ist für diese Last zu knapp, die Wiederholungen verstärken "
                           "das. Die Näherung S* gilt hier nicht.")
    if e.erholt:
        wann = "sofort" if not e.erholungszeit else f"nach {de(e.erholungszeit, 0)} s"
        return "success", (f"{k} erholt sich der Dienst: Er antwortet {wann} nach dem Ende des Ansturms (t = {de(p.spike_end, 0)} s) wieder zu "
                           f"mindestens 90 %. {voraussetzung_satz(p.aufgeben, p.service)}")
    if e_ohne is None or e_ohne is e:
        zusatz = ""
    elif e_ohne.erholt:
        zusatz = " Ohne Wiederholungen erholt sich dieselbe Lage."
    else:
        zusatz = " Auch ohne Wiederholungen erholt sich diese Lage nicht: Der Ansturm ist für sie zu groß."
    return "warning", (f"{k} erholt sich der Dienst nicht: Die Ankünfte sind seit t = {de(p.spike_end, 0)} s wieder normal, aber bis zum Ende der "
                       f"Beobachtung (t = {de(ende, 0)} s) bleibt die Störung; in den letzten 200 s braucht jede Anfrage im Mittel "
                       f"{de(e.versuche_spaet)} Versuche.{zusatz} {voraussetzung_satz(p.aufgeben, p.service)}")


def verdict_verloren(p: Params, seed: int, e: Ergebnis, e_ohne: Ergebnis) -> tuple[str, str]:
    """Kernfrage 2: Wie viele Anfragen gehen verloren, verglichen mit „niemand lädt neu“?"""
    ende = ende_fenster(p)
    kopf = (f"{lauf_praefix(seed)} bekommen {ganz(e.verloren)} Anfragen mit Erstankunft zwischen t = {de(p.spike_start, 0)} s und t = {de(ende, 0)} s "
            f"keine Antwort ({de(100 * e.anteil)} %); ohne Wiederholungen wären es {ganz(e_ohne.verloren)} ({de(100 * e_ohne.anteil)} %)")
    if e.verloren > e_ohne.verloren:
        mehr = "" if e_ohne.verloren == 0 else f", das {de(e.verloren / e_ohne.verloren)}-Fache"
        return "warning", f"{kopf}{mehr}. Bei einer Störung, die bleibt, wächst die Zahl mit der Länge des Fensters."
    if e.verloren < e_ohne.verloren:
        return "success", f"{kopf}: mit dieser Einstellung weniger."
    return "info", f"{kopf}: gleich viele."


def verdict_ursache(p: Params, seed: int, e: Ergebnis, e_ohne: Ergebnis, e_ohne_regeln: Ergebnis) -> tuple[str, str]:
    """Kernfrage 3: Liegt es an der Webseite oder am Server? `e_ohne_regeln`: dieselbe Webseite, der Server ohne jede Regel."""
    k = lauf_praefix(seed)
    if e.erholt and not e_ohne_regeln.erholt:
        return "success", (f"{k} entscheidet der Server: Mit seiner Einstellung erholt sich der Dienst, ohne jede Regel am Server (Ankunftsfolge, "
                           "unbegrenzte Schlange, nichts verworfen) nicht.")
    if e.erholt:
        return "info", f"{k} erholt sich der Dienst auch ohne jede Regel am Server; hier ist keine nötig."
    if e_ohne.erholt:
        return "warning", (f"{k} liegt es an den Wiederholungen der Webseite im Zusammenspiel mit dem Server: Ohne Wiederholungen erholt sich "
                           f"derselbe Dienst, mit ihnen bleibt die Störung. {voraussetzung_satz(p.aufgeben, p.service)}")
    return "warning", (f"{k} erholt sich der Dienst auch ohne Wiederholungen nicht: Der Ansturm ist für diese Lage zu groß, die Wiederholungen "
                       "allein erklären die Störung hier nicht.")


# ---------------------------------------------------------------- Reiter 1: Ansturm und danach (E1, E2)

def verdict_ansturm(grund: tuple | None, streu: tuple | None) -> tuple[str, str]:
    """E1. `grund`: (erholt mit Wiederholungen, erholt ohne, Läufe) des Grundfalls (10 Server, Last 70 %, Zeitlimit 10 s, 3 Wiederholungen, x2 für 60 s);
    `streu`: (Dauer, erholt, Läufe) der Messung nahe der Dosisgrenze. Beide nur, wenn die Einstellung dazu passt (sonst None)."""
    teile = []
    if grund is not None:
        naiv, ohne, n = grund
        teile.append(f"In der vorgerechneten Messung dieser Lage (10 Server, Last 70 %, Zeitlimit 10 s, 3 Wiederholungen nach 0,1 s, Ansturm x2 für 60 s; "
                     f"{n} Läufe) erholen sich {naiv} von {n} Läufen, ohne Wiederholungen {ohne} von {n}.")
    if streu is not None:
        dauer, erholt, n = streu
        teile.append(f"Nahe der Dosisgrenze entscheidet der Zufall: Bei {de(dauer, 0)} s Ansturm erholen sich {erholt} von {n} Läufen "
                     "(Zufalls-Seeds 0 bis 199).")
    if not teile:
        return "info", ("Für diese Einstellung gibt es keine vorgerechnete Messung; ein einzelner Lauf zeigt nur einen Ausgang. Der Knopf rechnet "
                        f"{C.ZEHN_LAEUFE} Läufe. {VORAUSSETZUNG}")
    return ("warning" if grund is not None and grund[0] < grund[2] else "info"), " ".join(teile) + " " + VORAUSSETZUNG


VERSION_NAMEN = {"nichts": "A: nichts geschieht", "wartende": "B: wartende Aufgegebene entfernen", "alles": "C: laufende Bearbeitung beenden",
                 "bis_beginn": "D: Zeitlimit nur bis Beginn"}
SERVICE_NAMEN_KURZ = {"exp": "exponentieller", "fest": "fester", "hyper": "stark schwankender"}


def verdict_voraussetzung(aufgeben: str, service: str, grund: dict, raster: tuple[int, int]) -> tuple[str, str]:
    """E2: `grund` = {erholt, n} im Grundfall; `raster` = (Lagen, in denen der Dienst hängt, Lagen) im Raster der 27 Lagen mit je
    5 Zufalls-Seeds (hängt: höchstens 2 von 5 erholt; Ansturm 150 % der Kapazität für 6 D, 3 Wiederholungen, Abstand 0,01 D)."""
    haengt, lagen = raster
    e, n = grund["erholt"], grund["n"]
    bei = f"bei {SERVICE_NAMEN_KURZ[service]} Bearbeitungszeit"
    messung = f"Grundfall: {e} von {n} Läufen erholt; Raster: der Dienst hängt in {haengt} von {lagen} Lagen."
    if aufgeben == "nichts":
        return "warning", f"{VERSION_NAMEN[aufgeben]}: {bei} bleibt die Störung. {messung} {VORAUSSETZUNG}"
    if aufgeben == "wartende":
        return "warning", (f"{VERSION_NAMEN[aufgeben]}: Aufgegebene aus der Schlange zu nehmen reicht {bei} meist nicht, die Server beginnen weiter Versuche "
                           f"kurz vor dem Ablauf. {messung} {voraussetzung_satz(aufgeben, service)}")
    if aufgeben == "alles":
        if haengt * 2 > lagen:
            return "warning", (f"{VERSION_NAMEN[aufgeben]}: {bei} hilft das Beenden der laufenden Bearbeitung nicht: abgebrochene Arbeit ist hier "
                               f"verloren. {messung} {voraussetzung_satz(aufgeben, service)}")
        return "success", (f"{VERSION_NAMEN[aufgeben]}: {bei} erholt sich der Dienst; die Restzeit sagt bei schwankender Dauer nichts über die "
                           f"Restdauer der Bearbeitung. {messung} {voraussetzung_satz(aufgeben, service)}")
    return "success", (f"{VERSION_NAMEN[aufgeben]}: Zählt das Zeitlimit nur bis zum Beginn, bleibt {bei} nichts hängen. {messung} "
                       f"{voraussetzung_satz(aufgeben, service)}")


def satz_voraussetzung_lauf(seed: int, e: Ergebnis, aufgeben: str) -> str:
    """Satz unter den vier Verläufen: was dieser Lauf zeigt (ohne Verallgemeinerung)."""
    kurz = VERSION_NAMEN[aufgeben].split(":")[0]
    ausgang = "erholt sich" if e.erholt else "erholt sich nicht"
    return (f"{lauf_praefix(seed)} {ausgang} Fassung {kurz}; vergeblich war {de(100 * e.vergeblich)} % der Server-Zeit, "
            f"{ganz(e.verloren)} Anfragen blieben ohne Antwort.")


# ---------------------------------------------------------------- Reiter 2: Wann bleibt die Störung? (E3)

def verdict_wann(p: Params, s_stern: float | None, versorg: float, zelle: tuple | None, schnell: tuple | None, ohne: tuple | None) -> tuple[str, str]:
    """E3. `versorg` = λ (r + 1) / c; `zelle` = (erholt, Läufe) der vorgerechneten Karte an der Stelle der Einstellung; `schnell` = (kleinstes, größtes
    Vielfaches der Ansturmdauer bis zur Erholung) der Messung mit λ (r + 1) < c; `ohne` = (nicht zusammengebrochen, Läufe) ohne Ansturm bei diesem Zeitlimit."""
    lam = p.lam
    teile = []
    if p.D <= 5.0 and ohne is not None and ohne[0] < ohne[1]:
        teile.append(f"Bei Zeitlimit {de(p.D, 0)} s und Last 70 % bricht der Dienst schon ohne jeden Ansturm in {ohne[1] - ohne[0]} von {ohne[1]} Läufen "
                     "zusammen (10 Server, 3 Wiederholungen nach 0,01 D); die Näherung S* gilt dort nicht.")
    if s_stern is None:
        return "info", " ".join([f"Die Spitze (λ = {de(lam * p.mult)} je Sekunde) liegt unter der Kapazität (c = {p.c}): Es kann sich kein Rückstau "
                                 "aufbauen."] + teile)
    if versorg <= 1.0:
        rate = (f"λ·(r + 1) = {de(lam * (p.r + 1))} je Sekunde liegt unter c = {p.c}: Selbst wenn jeder Versuch scheitert, schaffen die Server die Last. "
                "Erholung ist möglich, aber langsam.")
        if schnell is not None:
            rate += (f" In der Messung mit λ·(r + 1) von 0,6·c bis 0,9·c (Ansturm x4 für 120 s, 10 Läufe je Lage) dauerte sie das {de(schnell[0], 0)}- "
                     f"bis {de(schnell[1], 0)}-Fache der Ansturmdauer.")
        return "success", " ".join([rate] + teile)
    kopf = (f"λ·(r + 1) = {de(lam * (p.r + 1))} je Sekunde, die Server schaffen {p.c}: Der Rückstau kann sich selbst erhalten. "
            f"Der Ansturm ({de(p.spike_len, 0)} s) liegt {'über' if p.spike_len >= s_stern else 'unter'} der Näherung S* = {de(s_stern)} s "
            "(Zeit, nach der die Wartezeit das Zeitlimit erreicht; ohne Beweis).")
    if zelle is not None:
        kopf += f" In der vorgerechneten Karte dieser Lage erholen sich {zelle[0]} von {zelle[1]} Läufen."
    return ("warning" if p.spike_len >= s_stern else "info"), " ".join([kopf] + teile + [VORAUSSETZUNG])


# ---------------------------------------------------------------- Reiter 3: Wo bremst man? (E4, E5)

def verdict_bremsen_lauf(seed: int, e: Ergebnis, e_ohne: Ergebnis, e_naiv: Ergebnis, r: int) -> tuple[str, str]:
    """E4, Lauf: gewählte Webseite gegen „niemand lädt neu“ und gegen die naive Webseite (Server unverändert)."""
    def aus(x):
        return "erholt" if x.erholt else "nicht erholt"
    text = (f"{lauf_praefix(seed)}: gewählte Einstellung {ganz(e.verloren)} verlorene Anfragen ({aus(e)}), niemand lädt neu {ganz(e_ohne.verloren)} "
            f"({aus(e_ohne)}), naive Webseite {ganz(e_naiv.verloren)} ({aus(e_naiv)}).")
    if r == 0:
        return "info", text
    if e.verloren < 0.9 * e_ohne.verloren:
        return "success", text + " Hier gewinnt das Bremsen gegenüber dem Verzicht auf Wiederholungen."
    if e.verloren > 1.1 * e_ohne.verloren:
        return "warning", text + " Hier ist der Verzicht auf Wiederholungen besser."
    return "info", text + " Gleichauf mit dem Verzicht auf Wiederholungen (Unterschied unter 10 %)."


def verdict_bremsen_tabelle(G_in_d: float, ohne: list, regeln: dict, erholt: dict) -> tuple[str, str]:
    """E4, Tabelle: `ohne` / `regeln[Name]` = verlorene Anfragen bei Dosis 0,8 / 1,2 / 2,4 / 4 (Ansturm = Dosis mal 25 s); `erholt[Name]` = erholt von 20."""
    saetze = []
    for name, werte in regeln.items():
        gewinnt = [i for i in range(len(werte)) if werte[i] < 0.9 * ohne[i]]
        kippt = [i for i in range(len(werte)) if erholt[name][i] < 20]
        teile = []
        if gewinnt:
            teile.append("gewinnt bei " + ", ".join(f"Dosis {de(C.KUNDE_DOSEN[i])} ({de(werte[i], 0)} statt {de(ohne[i], 0)})" for i in gewinnt))
        if kippt:
            teile.append("kippt bei " + ", ".join(f"Dosis {de(C.KUNDE_DOSEN[i])} ({erholt[name][i]} von 20 erholt)" for i in kippt))
        saetze.append(f"{name}: " + ("; ".join(teile) if teile else "kein nennenswerter Gewinn (unter 10 % weniger Verluste) und kein Kippen"))
    return ("info" if all("kein nennenswerter" in s for s in saetze) else "warning"), (
        f"Gesamtgeduld G = {de(G_in_d, 0)} D, Server unverändert (10 Server, Last 70 %, Zeitlimit 10 s; 100 Kombinationen abgestimmt, auf 20 anderen Läufen "
        f"bewertet; Dosis = Ansturmdauer in Vielfachen von S* = 25 s). " + ". ".join(saetze) + ". Ein Mittelwert über Läufe würde das Kippen verdecken.")


def verdict_regeln_lauf(p: Params, seed: int, ergebnisse: dict[str, Ergebnis]) -> tuple[str, str]:
    """E5, Lauf: welche Server-Regeln den Dienst in diesem Lauf erholen (Webseite wie eingestellt)."""
    gut = [n for n, e in ergebnisse.items() if e.erholt]
    schlecht = [n for n, e in ergebnisse.items() if not e.erholt]
    k = lauf_praefix(seed)
    if p.spike_len <= 0:
        return "info", f"{k} gibt es keinen Ansturm; die Regeln unterscheiden sich nur im Normalbetrieb (unten: Preis)."
    if not schlecht:
        return "info", f"{k} erholt sich der Dienst bei jeder gezeigten Einstellung; für diese Lage ist keine Regel am Server nötig."
    if not gut:
        return "warning", f"{k} erholt sich der Dienst bei keiner der gezeigten Server-Einstellungen: {', '.join(schlecht)}. {VORAUSSETZUNG}"
    return "success", f"{k} erholt sich der Dienst mit: {', '.join(gut)}; nicht mit: {', '.join(schlecht)}. {VORAUSSETZUNG}"


def verdict_regeln_raster(z: dict, abstand: str) -> tuple[str, str]:
    """E5, vorgerechnetes Raster (162 Lagen, je 5 Zufalls-Seeds; Ansturm 150 % der Kapazität für 6 D): `z` = {Regel: raster_zaehlung}."""
    teile = [f"{n}: in {x['verhindert']} von {x['lagen']} Lagen kein Hängen (5 von 5 Läufen erholt), Median der Anfragen ohne Erfolg {de(100 * x['median'])} %"
             for n, x in z.items()]
    return "info", (f"Raster der Lagen (3 bis 50 Server, Last 50 bis 90 %, Zeitlimit 3 bis 30 s, 1 oder 3 Wiederholungen, drei Verteilungen der "
                    f"Bearbeitungszeit; Wiederholabstand {abstand}): {'; '.join(teile)}. Das gilt für diesen Ansturm und die gemessenen Lagen; die "
                    "Regeln sind im Grundfall abgestimmt, nicht je Lage.")


def verdict_regeln_grenzen(geduld: dict, falsch: dict, normal: dict) -> tuple[str, str]:
    """E5, Grenzen: `geduld` = erholt von 20 bei exponentiell verteiltem Zeitlimit (Schlüssel verwerfen_exp, lifo_exp); `falsch` = erholt von 20 bei wirklichem
    Zeitlimit 3 s (warteraum_3, verwerfen_3, lifo_3); `normal` = 99,9-%-Quantil der Zeit bis zum Erfolg bei Last 90 % (ohne, lifo)."""
    return "info", (
        f"Warteschlange und Verwerfen brauchen eine Zahl, die zur Geduld passt: Bei exponentiell verteiltem Zeitlimit (Mittel 10 s) erholt Verwerfen bei Alter über "
        f"7 s in {geduld['verwerfen_exp']} von 20 Läufen, neueste zuerst in {geduld['lifo_exp']} von 20. Ist das wirkliche Zeitlimit 3 s statt der angenommenen "
        f"10 s, erholen Warteraum 50 in {falsch['warteraum_3']} von 20 Läufen und Verwerfen in {falsch['verwerfen_3']} von 20, neueste zuerst in "
        f"{falsch['lifo_3']} von 20. Preis im Normalbetrieb (Last 90 %, ohne Ansturm): Das 99,9-%-Quantil der Zeit bis zum Erfolg liegt bei neueste zuerst bei "
        f"{de(normal['lifo'])} s gegen {de(normal['ohne'])} s in Ankunftsfolge. {VORAUSSETZUNG}")


# ---------------------------------------------------------------- Reiter 4: Warum Verwerfen ohne Reserve nicht reicht (E6)

def verdict_verwerfen(p: Params, seed: int, nach_reserve: dict[float, Ergebnis]) -> tuple[str, str]:
    """E6: `nach_reserve` = {Reserve m (s): Ergebnis} bei Verwerfen mit Alter > D - m. Restzeit gemessen für Beginne ab 200 s nach dem Ansturm."""
    k = lauf_praefix(seed)
    if p.spike_len <= 0:
        return "info", f"{k} gibt es keinen Ansturm; die Restzeit nach dem Ansturm lässt sich nicht messen."
    null = nach_reserve.get(0.0)
    erholt = sorted(m for m, e in nach_reserve.items() if e.erholt)
    text = f"{k} "
    if null is not None and null.rest_n > 0:
        text = (f"{k} beginnen die Server ohne Reserve Versuche mit im Median {de(null.rest_median, 2)} s Restzeit; "
                f"{de(100 * null.rest_rechtzeitig)} % davon werden rechtzeitig fertig ({null.rest_n} Beginne ab 200 s nach dem Ansturm). ")
    if not erholt:
        return "warning", text + f"Bei keiner der gezeigten Reserven erholt sich der Dienst. {VORAUSSETZUNG}"
    if null is not None and not null.erholt:
        return "success", text + (f"Erst mit einer Reserve von {de(erholt[0], 0)} s erholt sich der Dienst (Reserven mit Erholung: "
                                  f"{', '.join(de(m, 0) for m in erholt)} s). {VORAUSSETZUNG}")
    return "info", text + f"Der Dienst erholt sich schon ohne Reserve; hier reicht Verwerfen. {VORAUSSETZUNG}"


def verdict_warteraum_ohne_wiederholung(ohne: list, warteraum: list) -> tuple[str, str]:
    """E5: Die kurze Warteschlange hilft auch, wenn niemand neu lädt. Verlorene Anfragen bei Dosis 0,8 / 1,2 / 2,4 / 4 (Ansturm = Dosis mal 25 s)."""
    liste = lambda w: " / ".join(ganz(x) for x in w)  # noqa: E731
    return "info", (f"Die kurze Warteschlange hilft auch dann, wenn niemand neu lädt: Bei Dosis {' / '.join(de(d) for d in C.KUNDE_DOSEN)} gehen ohne Wiederholungen "
                    f"mit unbegrenzter Schlange {liste(ohne)} Anfragen verloren, mit Warteschlange 0,5 · c · D {liste(warteraum)} (10 Server, Last 70 %, Zeitlimit "
                    "10 s, 20 Läufe). Ein Teil des Gewinns entsteht also nicht durch das Bremsen der Wiederholungen, sondern dadurch, dass der Server nach dem "
                    "Ansturm nicht Veraltetes abarbeitet.")


def verdict_rangfolge(werte: dict) -> tuple[str, str]:
    """E5: Die Rangfolge der Regeln hängt an der Gesamtgeduld. `werte` = {G in D: {"Warteraum": verloren, "Verwerfen": ..., "neueste zuerst": ...}}
    (Grundfall, Wiederholabstand 0,01 D, Zählfenster 100 bis 1000 s, 20 Zufalls-Seeds, G als Verhalten)."""
    teile = []
    for G, w in werte.items():
        bester = min(w, key=w.get)
        gleich = [n for n in w if n != bester and w[n] <= 1.05 * w[bester]]
        wer = f"{bester} (praktisch gleichauf: {', '.join(gleich)})" if gleich else bester
        teile.append(f"G = {de(G, 0)} D: " + ", ".join(f"{n} {de(v, 0)}" for n, v in w.items()) + f" verlorene Anfragen, vorn {wer}")
    return "info", ("Die Rangfolge hängt an der Gesamtgeduld: " + "; ".join(teile) + ". Eine Rangfolge der Regeln ist deshalb nur mit Gesamtgeduld und "
                    "Wiederholabstand eine Aussage.")


def _mit_voraussetzung(fn):
    """Jedes Verdikt nennt die Voraussetzung: fehlt sie im Text, steht sie am Ende."""
    def eingewickelt(*a, **kw):
        art, text = fn(*a, **kw)
        return art, text if "Voraussetzung" in text else f"{text} {VORAUSSETZUNG}"
    eingewickelt.__name__ = fn.__name__
    eingewickelt.__doc__ = fn.__doc__
    return eingewickelt


for _name in [n for n in list(globals()) if n.startswith("verdict_")]:
    globals()[_name] = _mit_voraussetzung(globals()[_name])
