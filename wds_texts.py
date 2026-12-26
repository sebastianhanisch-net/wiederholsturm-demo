"""Texte der App, die nicht von Zahlen eines Laufs abhängen (Einleitung, Erklärtabelle der Regeln, Modell, Grenzen, Quellen, Formeln).
Zahlen, die hier stehen, sind Eigenschaften des Modells (Handrechnung) oder stehen mit Messung in der README."""

TITEL = "Der Ansturm ist vorbei, die Störung bleibt"

EINLEITUNG = """
**Anwendungsbeispiel, keine Beratung; alle Daten sind erfunden.** Ein Online-Dienst mit eigenen **Servern** bekommt kurz **zu viele Anfragen** (einen **Ansturm**). Die eigene Webseite
lädt nach dem **Zeitlimit** selbst neu und sendet bis zu dreimal einen neuen **Versuch**. Der Ansturm endet, die normale Last kehrt zurück, und trotzdem **antwortet der Dienst
nicht mehr rechtzeitig**: Die Server bearbeiten Versuche, deren Zeitlimit schon abgelaufen ist, und jeder Neuversuch erzeugt neue Arbeit. Das heißt **metastabil**: Ein Auslöser genügt,
der Zustand bleibt danach aus eigener Kraft.

**Voraussetzung, die in jeder Aussage hier mitgilt:** Das Zeitlimit läuft bis zur Antwort, und Server-Zeit fließt in Versuche, die nicht mehr rechtzeitig fertig werden; nur Wartende zu
entfernen reicht im Grundfall nicht und in 19 bis 25 von 27 gemessenen Lagen nicht. Wo diese Voraussetzung fehlt (Reiter „Ansturm und danach“, Fassung D), bleibt nichts hängen.

Weiter unten: die **drei Kernfragen** und der Expander **🔧 Wie wir das erreichen – vollständiger Methodenvergleich**.
"""

LEITFRAGE = "Der Ansturm ist längst vorbei. Warum antwortet die Seite immer noch nicht?"

REGELN_TABELLE = """
| Regel | Was sie tut | Was sie wissen muss | Preis |
|---|---|---|---|
| **Kurze Warteschlange** (Lastabwurf, *load shedding*) | Der Server nimmt höchstens K Versuche in die Schlange; weitere werden sofort abgewiesen. | Eine Zahl K, die zum Zeitlimit passt (hier Bruchteile von c · D). | Abgewiesene Versuche zählen als gescheitert; bei zu kleinem K gehen auch gute Versuche verloren. |
| **Verwerfen mit Reserve** | Beim Entnehmen aus der Schlange wird ein Versuch übersprungen, dessen Alter über D − m liegt (Reserve m). | Das Zeitlimit D der Webseite (nur als Zahl am Server). | Ist das wirkliche Zeitlimit kürzer als angenommen, beginnt der Server trotzdem veraltete Versuche. Ohne Reserve (m = 0) beginnt er Versuche kurz vor dem Ablauf, die nicht mehr fertig werden. |
| **Neueste zuerst** (LIFO) | Der Server nimmt den zuletzt eingetroffenen Versuch zuerst. | Nichts. | Langer Tail für die zuerst Angekommenen; im Normalbetrieb bei hoher Last länger als in Ankunftsfolge. |
| **Aufgeben, Fassung A** | Nichts geschieht: Der Server bearbeitet auch Aufgegebenes. | – | Die Störung bleibt. |
| **Fassung B** | Wartende Aufgegebene werden entfernt; laufende Bearbeitung läuft zu Ende. | Dass die Webseite aufgegeben hat. | Reicht meist nicht: Wer drankommt, hat meist nur noch wenig Zeit. |
| **Fassung C** | Auch die laufende Bearbeitung endet beim Aufgeben. | Wie B, dazu Abbruch laufender Arbeit. | Hilft in der Messung bei exponentieller und stark schwankender Bearbeitungszeit; bei fester Bearbeitungszeit ist abgebrochene Arbeit verloren (der Dienst hängt dort in 21 von 27 Lagen). |
| **Fassung D** | Das Zeitlimit zählt nur bis zum Beginn der Bearbeitung („wer drankommt, bleibt“). | Das Zeitlimit nur als Wartezeit-Grenze. | Die Antwort kann länger als D dauern; die Voraussetzung der Störung entfällt. |
| **Zurückweichen** (*backoff*), **Zufallsabstand** (*jitter*) | Die Webseite wartet vor jeder Wiederholung länger (verdoppelnd) bzw. zufällig. | – (Webseite). | Die Verluste sinken in der Messung nur bei kurzem Ansturm und nur, wenn die Gesamtgeduld lang genug ist (G = 10 D; bei G = 3 D gar nicht; Reiter „Wo bremst man?“). |
| **Wiederholbudget** (*retry budget*) | Wiederholungen nur aus einem Eimer (Größe 10, startet voll), der je Erstanfrage oder je Erfolg gefüllt wird. | – (Webseite). | Gilt für alle Anfragen gemeinsam (ein Eimer für den ganzen Dienst), nicht je Anfrage; in dieser Demo nur an einer Lage abgestimmt. |
"""

MODELL = """
* **Dienst:** c gleiche Server, eine gemeinsame Warteschlange, Bearbeitung ohne Unterbrechung. Zeiteinheit: mittlere Bearbeitungszeit = 1 s (erfunden). Bearbeitungszeit exponentiell, fest
  oder stark schwankend (hyperexponentiell mit cv² = 4), je Versuch neu gezogen.
* **Anfragen:** Erstanfragen als Poisson-Strom mit Rate λ = Last · c, unabhängig von früheren Antworten (**offenes System**). Der Ansturm multipliziert die Rate ab t = 100 s für die gewählte Dauer.
* **Versuch:** Zeitlimit D ab dem Absenden; Erfolg = Antwort innerhalb D dieses Versuchs (Gleichheit zählt als Erfolg). Sonst Wiederholung, höchstens r-mal; ein abgewiesener Versuch gilt sofort
  als gescheitert. Der Abstand zwischen Versuchen ist gleichverteilt zwischen 0 und dem Doppelten des Grundabstands (Zufallsabstand), wahlweise je Wiederholung verdoppelt.
* **Gesamtgeduld G** (als Verhalten): Nach G ab dem ersten Absenden gibt es keinen neuen Versuch, und ein Erfolg zählt nur bis dahin.
* **Server:** weiß vom Zeitlimit nichts, außer die gewählte Regel verlangt es. Doppelte Versuche derselben Anfrage werden nicht erkannt.
* **„Erholt“:** Nach dem Ende des Ansturms gibt es fünf Zählfenster (je 10 s, nach der Zeit der Erstankunft) in Folge mit mindestens 90 % Erfolg, **und** in den letzten 200 s des Zählfensters sind
  höchstens die Hälfte der Anfragen gescheitert. Zweite Definition (am Ende warten höchstens c · D Versuche) gibt in den Tests dasselbe Urteil in den Läufen ohne Platzgrenze.
* **„Verloren“:** Anfragen mit Erstankunft ab Ansturmbeginn bis zum Ende des Zählfensters (Ende des Ansturms plus mindestens 600 s), die keinen Erfolg haben. Bei einer Störung, die bleibt, wächst die Zahl
  mit dem Fenster; das Hauptmaß der Demo ist deshalb „erholt in x von n Läufen“.
* **Zufall:** Jede Zahl eines Laufs hängt vom **Zufalls-Seed** ab; alle Regeln sehen dieselben Zufallszahlen (gemeinsame Zufallszahlen). Zahlen aus Zufallsläufen stehen in den Tests als Band.
"""

GRENZEN = """
* **Erfundener Dienst, keine Betriebsdaten.** Alle Zahlen gelten für dieses Modell mit diesen Parametern; kein Parameterbereich ist als typisch zu verstehen. Keine Empfehlung für den Betrieb.
* **Offenes System:** unabhängige Erstanfragen. Ein **geschlossenes System** (feste Nutzerzahl, die auf Antworten wartet) ist nicht gemessen.
* **Wer steuert was?** Der Betreiber ändert Webseite **und** Server (so gemessen). Laden Menschen von Hand neu, sind Abstand, Budget und Zahl der Wiederholungen nicht steuerbar; dann bleiben nur die Regeln am Server. Menschliches Neuladeverhalten ist nicht gemessen.
* **Nicht gemessen:** mehrere Stufen hintereinander (Wiederholungen vervielfachen sich je Stufe), Erkennen gleicher Anfragen, CoDel, Circuit Breaker, Hochskalieren, Weitergabe der Frist, größere Eimer, Abstände über 30 D, Kundenregel zusammen mit Server-Regel (außer Abstand 3 D), Fassungen B und C nur mit 3 Wiederholungen und Abstand 0,01 D.
* **Kundenseite** nur für 10 Server, Last 70 %, Zeitlimit 10 s, exponentielle Bearbeitungszeit, 100 Kombinationen. Zufälliges und falsch geschätztes Zeitlimit nur im Grundfall bzw. bei 10 Servern und Last 70 %.
* **Die Näherung S\\*** ist eine Flüssigkeitsnäherung ohne Beweis; für knappe Zeitlimits (3 s) gilt sie nicht (der Dienst bricht dort schon ohne Ansturm zusammen).
* **Kein Optimum:** Es wird nie „die beste Regel“ behauptet, nur, was von den geprüften Regeln in den gemessenen Lagen geschieht. Die Regelparameter sind im Grundfall abgestimmt, nicht je Lage.
* **Zufall der Simulation:** Zufallszahlen aus numpy (`default_rng`); Zahlen aus Zufallsläufen sind Bänder, keine exakten Werte.
"""

QUELLEN = """
| Quelle | Was daraus verwendet wird |
|---|---|
| [Bronson u. a., „Metastable Failures in Distributed Systems“, HotOS 2021](https://sigops.org/s/conferences/hotos/2021/papers/hotos21-s11-bronson.pdf) | Begriff und Muster: Ein Auslöser bringt einen offenen Dienst in einen schlechten Zustand, der nach dem Ende des Auslösers bleibt, getragen etwa von Wiederholungen. |
| [Huang u. a., „Metastable Failures in the Wild“, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/huang-lexiang) | 22 Ausfälle in 11 Organisationen; mindestens 4 von 15 großen AWS-Ausfällen eines Jahrzehnts; in über 50 % der untersuchten Fälle halten Wiederholungen den Zustand aufrecht (Literaturzahlen, keine eigene Messung). |
| [Alvaro u. a., arXiv 2510.03551](https://arxiv.org/abs/2510.03551) | Markov-Ketten-Modelle metastabiler Ausfälle in Anfrage-Antwort-Systemen. |
| [Habibi u. a., arXiv 2309.16181](https://arxiv.org/abs/2309.16181) | Warteschlangenmodell metastabiler Ausfälle in replizierten Speichersystemen. |
| [Google, SRE Book, „Addressing Cascading Failures“](https://sre.google/sre-book/addressing-cascading-failures/) | Kleine Warteschlangen, LIFO oder CoDel, Weitergabe der Frist, Wiederholbudget, Zurückweichen mit Zufallsabstand. |
| [Google, SRE Book, „Handling Overload“](https://sre.google/sre-book/handling-overload/) | Wiederholbudget je Anfrage und je Client, Drosselung beim Client. |
| [M. Brooker, „What is Backoff For?“, Blog 2022](https://brooker.co.za/blog/2022/08/11/backoff.html) | Zurückweichen hilft bei kurzen Lastspitzen; bei langer Überlast durch sehr viele unabhängige Clients senkt es die Gesamtarbeit nicht. |
| AWS Builders' Library: [„Timeouts, retries, and backoff with jitter“](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/) und [„Using load shedding to avoid overload“](https://aws.amazon.com/builders-library/using-load-shedding-to-avoid-overload/) | Zurückweichen mit Zufallsabstand und begrenzte Wiederholungen; zu lange wartende Anfragen verwerfen, wenn das Protokoll es zulässt neueste zuerst. |

Die Modelle dieser Arbeiten sind nicht nachgerechnet.

**Bekannt, nicht neu:** Metastabile Ausfälle durch Wiederholungen und die Abhilfen (Verwerfen, LIFO, kurze Warteschlangen) sind in der Literatur beschrieben. Diese Demo beansprucht keine Neuheit;
sie macht die Bedingungen und die Voraussetzung nachrechenbar.
"""

EXAKT_ERKLAERUNG = """
Ein **Server**, höchstens K Warteplätze, Bearbeitungszeit exponentiell mit Mittel 1 s, Zeitlimit je Versuch **exponentiell** mit Mittel D, Erstanfragen mit Rate λ. Nach jedem Scheitern wiederholt
die Webseite mit Wahrscheinlichkeit q nach einer Wartezeit Exp(ν); sonst gibt sie auf (keine feste Obergrenze der Wiederholungen). Die **stationäre Verteilung** der Markov-Kette (Zustand: die Versuche im
System und die Zahl der Wiederholer, abgeschnitten bei 60) wird exakt gelöst (`scipy.sparse`) und mit der **Simulation** dieser Demo unter denselben Annahmen verglichen. Das stützt, dass die Ereignisschleife
das Modell in diesen Fällen richtig umsetzt (in den Tests auf etwa einen Prozentpunkt); andere Fälle (mehrere Server, festes Zeitlimit, Zurückweichen, Budget) deckt die Kette nicht ab, und sie zeigt nicht, dass das Modell die Wirklichkeit trifft. Regeln der Kette: Ankunftsfolge, neueste zuerst, Verwerfen Aufgegebener, Fassung C („Abbruch“), Fassung D („Beginn“).
"""

FORMELN_EINLEITUNG = "Symbole: c Server, λ Rate der Erstanfragen (je Sekunde), ρ = λ / c die Last, D Zeitlimit (s), r Zahl der Wiederholungen, f der Faktor des Ansturms, mittlere Bearbeitungszeit 1 s."

FORMEL_SPITZE = r"\lambda_\mathrm{Spitze} = f\,\rho\,c"
FORMEL_VERSORGUNG = r"\lambda\,(r+1) \;\gtrless\; c"
FORMEL_SSTERN = r"S^{*} = \frac{c\,D}{\lambda_\mathrm{Spitze} - c}"
FORMEL_ERFOLG_EXP = r"P(\text{Erfolg}) = 1 - e^{-R}, \qquad \mathbb{E}\big[\min(S,R)\big] = 1 - e^{-R}"

FORMELN_ERKLAERUNG = """
**Versorgung.** Scheitern alle Versuche, kommen λ·(r + 1) Versuche je Sekunde an, die Server schaffen c. Über c kann der Rückstau sich selbst erhalten (Messung: Reiter „Wann bleibt die Störung?“);
darunter erholt sich der Dienst, aber langsam.

**Dosisgrenze.** Wer t Sekunden nach Beginn eines Ansturms ankommt, findet etwa (λ_Spitze − c)·t Wartende vor und wartet (λ_Spitze − c)·t / c Sekunden (Flüssigkeitsnäherung). Das erreicht D bei
t = S\\*. Im Grundfall (c = 10, λ = 7 je Sekunde, f = 2, D = 10 s) ist λ_Spitze = 14 und S\\* = 100 / 4 = 25 s; λ·(r + 1) = 28 je Sekunde gegen c = 10. Die Näherung ist **nicht bewiesen**; die Messung
(Reiter „Wann bleibt die Störung?“) zeigt, wie nah sie liegt.

**Abbruch bei exponentieller Dauer.** Bleibt einem Versuch die Restzeit R bis zum Zeitlimit, ist die Erfolgswahrscheinlichkeit 1 − e^(−R) und die belegte Server-Zeit E[min(S, R)] = 1 − e^(−R): ein
Erfolg je Sekunde Server-Arbeit, gleich wie knapp R ist (Gedächtnislosigkeit). Bei fester Dauer 1 s bringt ein Versuch mit R < 1 null Erfolge je Sekunde. Deshalb hilft der Abbruch (Fassung C) bei
exponentieller Bearbeitungszeit; bei fester hängt der Dienst in den gemessenen Lagen meist weiter (21 von 27). Für stark schwankende Dauer (hyperexponentiell) ist es gemessen (0 von 27 hängen), nicht hergeleitet.

**Orakel dieser Demo:** Ohne Wiederholungen ist der Anteil über dem Zeitlimit die Verweilzeit-Verteilung der M/M/c-Schlange (Erlang C); ohne Warteplätze und ohne Wiederholungen ist der Verlust die
Erlang-B-Formel.

**Was fehlt:** ein Beweis für S\\*, eine geschlossene Formel für die Erholungszeit, jede Aussage über geschlossene Systeme.
"""
