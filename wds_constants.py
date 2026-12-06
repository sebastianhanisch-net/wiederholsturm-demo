"""Konstanten: Regler-Grenzen und -Optionen, Presets, Farben, Namen der Reiter (alles erfunden: ein Online-Dienst mit eigenen Servern).

Rechenaufwand am Regler-Maximum (c = 20 Server, Last 95 %, Zeitlimit 30 s, 3 Wiederholungen, Ansturm x3 für 120 s): ein Lauf der Ereignisschleife
mit etwa 34 000 Anfragen und 0,3 bis 0,5 s; die Reiter rechnen höchstens fünf Läufe je Ansicht (O(Zahl der Versuche log Zahl der Ereignisse))."""

# ---- Dienst
C_OPTIONEN = (3, 10, 20)
DEFAULT_C = 10
LAST_MIN, LAST_MAX, LAST_SCHRITT, DEFAULT_LAST = 50, 95, 5, 70            # Prozent der Kapazität
SERVICE_OPTIONEN = ("exp", "fest", "hyper")
SERVICE_NAMEN = {"exp": "exponentiell", "fest": "fest (immer 1 s)", "hyper": "stark schwankend (cv² = 4)"}
DEFAULT_SERVICE = "exp"
# ---- Ansturm
FAKTOR_MIN, FAKTOR_MAX, FAKTOR_SCHRITT, DEFAULT_FAKTOR = 1.5, 3.0, 0.5, 2.0
DAUER_MIN, DAUER_MAX, DAUER_SCHRITT, DEFAULT_DAUER = 0, 120, 5, 60        # Sekunden
SPIKE_START = 100.0
# ---- Webseite
D_OPTIONEN = (3.0, 5.0, 10.0, 20.0, 30.0)
DEFAULT_D = 10.0
GEDULD_OPTIONEN = ("fest", "gleich", "exp")
GEDULD_NAMEN = {"fest": "fest", "gleich": "zufällig, gleichverteilt von 0,5 D bis 1,5 D", "exp": "zufällig, exponentiell mit Mittel D"}
DEFAULT_GEDULD = "fest"
R_MIN, R_MAX, DEFAULT_R = 0, 3, 3
ABSTAND_OPTIONEN = (0.01, 0.1, 1.0, 3.0, 10.0, 30.0)                      # Grundabstand in Vielfachen des Zeitlimits D
DEFAULT_ABSTAND = 0.01
BUDGET_OPTIONEN = ("kein", "erfolg_0.02", "erfolg_0.2", "anfrage_0.02", "anfrage_0.1")
BUDGET_NAMEN = {"kein": "kein Budget", "erfolg_0.02": "Budget, je Erfolg 0,02", "erfolg_0.2": "Budget, je Erfolg 0,2",
                "anfrage_0.02": "Budget, je Erstanfrage 0,02", "anfrage_0.1": "Budget, je Erstanfrage 0,1"}
BUDGET_EIMER = 10.0                                                        # Größe des Eimers (startet voll)
G_OPTIONEN = (3.0, 10.0)                                                   # Gesamtgeduld in Vielfachen von D
DEFAULT_G = 10.0
# ---- Server
K_OPTIONEN = ("unbegrenzt", "0", "0.25", "0.5", "1.0")
K_NAMEN = {"unbegrenzt": "unbegrenzt", "0": "keine Warteplätze (0)", "0.25": "0,25 · c · D Plätze", "0.5": "0,5 · c · D Plätze", "1.0": "1 · c · D Plätze"}
ORDER_OPTIONEN = ("fifo", "lifo")
ORDER_NAMEN = {"fifo": "der Reihe nach", "lifo": "neueste zuerst"}
RESERVE_OPTIONEN = ("aus", "0", "1", "3", "5")                             # Sekunden Reserve m: verwerfen, wenn das Alter über D - m liegt
RESERVE_NAMEN = {"aus": "aus", "0": "Reserve 0 s", "1": "Reserve 1 s", "3": "Reserve 3 s", "5": "Reserve 5 s"}
AUFGEBEN_OPTIONEN = ("nichts", "wartende", "alles", "bis_beginn")
AUFGEBEN_NAMEN = {"nichts": "A: nichts geschieht (alles wird bearbeitet)", "wartende": "B: wartende Aufgegebene werden entfernt",
                  "alles": "C: auch die laufende Bearbeitung endet sofort", "bis_beginn": "D: das Zeitlimit zählt nur bis zum Beginn der Bearbeitung"}
AUFGEBEN_KURZ = {"nichts": "A", "wartende": "B", "alles": "C", "bis_beginn": "D"}
DSRV_OPTIONEN = ("gleich", "3", "5", "10", "20", "30")                     # Zeitlimit, mit dem der Server rechnet (Sekunden)
DSRV_NAMEN = {"gleich": "wie das Zeitlimit der Webseite", "3": "3 s", "5": "5 s", "10": "10 s", "20": "20 s", "30": "30 s"}
# ---- Kundenseite (vorgerechnet): Ansturmdauer = Dosis mal S* des Grundfalls
KUNDE_DOSEN = (0.8, 1.2, 2.4, 4.0)
KUNDE_S_STERN = 25.0
# ---- Zufall
SEED_MAX, DEFAULT_SEED = 999999, 11
ZEHN_LAEUFE = 10                                                           # „x von 10“ auf Knopfdruck
# ---- Rechenbudget der Anzeige
SAMPLE_SCHLANGE = 5.0                                                      # Abtastung der Warteschlange in s

# ---- Reiter
ANSICHTEN = ("ansturm", "wann", "wo", "verwerfen")
ANSICHT_NAMEN = {"ansturm": "Ansturm und danach", "wann": "Wann bleibt die Störung?", "wo": "Wo bremst man?",
                 "verwerfen": "Warum Verwerfen ohne Reserve nicht reicht"}
DEFAULT_ANSICHT = "ansturm"

# ---- Farben
COLOR_GEWAEHLT = "#2F6B65"
COLOR_OHNE = "#4c78a8"
COLOR_NAIV = "#c0504d"
COLOR_SERVER = "#d4a017"
COLOR_BAND = "rgba(150,150,150,0.20)"
COLOR_GRAU = "rgba(150,150,150,0.55)"

BASIS = dict(c=DEFAULT_C, last=DEFAULT_LAST, service=DEFAULT_SERVICE, dauer=DEFAULT_DAUER, faktor=DEFAULT_FAKTOR, D=DEFAULT_D, geduld=DEFAULT_GEDULD,
             r=DEFAULT_R, abstand=DEFAULT_ABSTAND, verdopplung=False, budget="kein", G=DEFAULT_G, K="unbegrenzt", order="fifo", reserve="aus",
             aufgeben="nichts", dsrv="gleich", seed=DEFAULT_SEED)


def _preset(**aenderungen):
    return {**BASIS, **aenderungen}


PRESETS = {
    "Die Störung bleibt (Voreinstellung)": _preset(),
    "Niemand lädt neu": _preset(r=0),
    "Später neu laden, kleiner Ansturm": _preset(dauer=20, r=1, abstand=10.0),
    "Später neu laden, großer Ansturm": _preset(dauer=60, r=1, abstand=10.0),
    "Wiederholbudget": _preset(dauer=60, r=1, abstand=10.0, budget="erfolg_0.02"),
    "Kurze Warteschlange": _preset(K="0.5"),
    "Verwerfen ohne Reserve": _preset(reserve="0"),
    "Verwerfen mit Reserve": _preset(reserve="3"),
    "Neueste zuerst": _preset(order="lifo"),
    "Aufgeben beendet die Arbeit": _preset(aufgeben="alles"),
    "Zeitlimit kürzer als angenommen": _preset(D=5.0, faktor=2.0, dauer=30, reserve="3", dsrv="10"),
}
PRESET_HELP = {
    "Die Störung bleibt (Voreinstellung)": "10 Server, Last 70 %, Zeitlimit 10 s, bis zu 3 Wiederholungen. Der Ansturm (doppelte Ankunftsrate, 60 s) endet bei t = 160 s.",
    "Niemand lädt neu": "Dieselbe Lage ohne Wiederholungen: Die Webseite sendet jede Anfrage nur einmal.",
    "Später neu laden, kleiner Ansturm": "Eine Wiederholung, erst nach dem 10-fachen des Zeitlimits, Ansturm nur 20 s. Gegenfall: Späteres Neuladen kann hier etwas gewinnen.",
    "Später neu laden, großer Ansturm": "Dieselbe Regel bei 60 s Ansturm: Das späte Neuladen kann jetzt selbst kippen (Mittelwerte täuschen: ein Lauf zeigt nur einen Ausgang).",
    "Wiederholbudget": "Wiederholungen nur aus einem Eimer, der je Erfolg 0,02 Wiederholungen gutschreibt, mit späten Wiederholungen (10 D) und einer Wiederholung je Anfrage.",
    "Kurze Warteschlange": "Der Server nimmt höchstens 0,5 · c · D = 50 Anfragen an; weitere werden sofort abgewiesen. Die Webseite bleibt unverändert.",
    "Verwerfen ohne Reserve": "Der Server verwirft beim Entnehmen Versuche, die älter als das Zeitlimit sind. Ohne Reserve beginnt er dennoch Versuche kurz vor dem Ablauf.",
    "Verwerfen mit Reserve": "Verworfen wird, was älter ist als D minus 3 s: Wer drankommt, hat noch Zeit.",
    "Neueste zuerst": "Der Server nimmt den neuesten Versuch zuerst und braucht dafür keine Angabe zum Zeitlimit.",
    "Aufgeben beendet die Arbeit": "Läuft das Zeitlimit ab, endet auch die laufende Bearbeitung sofort. Hilft bei exponentieller Bearbeitungszeit, bei fester nicht.",
    "Zeitlimit kürzer als angenommen": "Die Webseite gibt nach 5 s auf, der Server rechnet mit 10 s (Verwerfen mit Reserve 3 s). Ansturm 30 s mit doppelter Rate.",
}
