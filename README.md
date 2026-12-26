# Der Ansturm ist vorbei, die Störung bleibt – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-wiederholsturm-demo.streamlit.app/)**

Fall-Demo für die Website „Sebastian Hanisch – Operations Research und Machine Learning“ (`demos.html`). **Anwendungsbeispiel, keine Beratung; alle Daten sind erfunden.** Ein erfundener Online-Dienst mit eigenen Servern bekommt kurz zu viele Anfragen. Die eigene Webseite lädt nach dem Zeitlimit selbst neu (bis zu dreimal). Der Ansturm endet, die Last kehrt zurück, und der Dienst antwortet trotzdem nicht mehr rechtzeitig. Die Demo zeigt, **wann** das geschieht, **wo** man bremsen kann und **warum** eine einzelne Regel oft nicht reicht.

**Voraussetzung, die für jede Aussage dieser README gilt:** Das Zeitlimit läuft bis zur Antwort, und Server-Zeit fließt in Versuche, die nicht mehr rechtzeitig fertig werden; nur Wartende zu entfernen reicht im Grundfall nicht (0 von 20 Läufen erholt) und in 19 bis 25 von 27 gemessenen Lagen nicht (Raster unten, Fassung B). Wo diese Voraussetzung fehlt (Fassung D unten), bleibt nichts hängen.

## Warum dieses Problem

„Der Ansturm ist längst vorbei. Warum antwortet die Seite immer noch nicht?“ Der Fall ist als **metastabiler Ausfall** aus der Literatur bekannt: Ein Auslöser genügt, der Zustand erhält sich danach selbst, weil gescheiterte Versuche (bis zur Grenze r) neue erzeugen. Die Demo macht die Bedingungen nachrechenbar, mit Simulation, vorgerechneten Messtabellen und einer exakten Markov-Kette als Gegenprobe. Drei Kernfragen stehen vor dem Methodenvergleich: Erholt sich der Dienst? Wie viele Anfragen gehen verloren, verglichen mit „niemand lädt neu“? Liegt es an der Webseite oder am Server?

## Modell

Alles erfunden, Zeiteinheit = mittlere Bearbeitungszeit = 1 s. c gleiche Server, eine Warteschlange; Erstanfragen als Poisson-Strom mit Rate Last · c (offenes System); Ansturm = Faktor mal Rate ab t = 100 s. Jeder Versuch hat das Zeitlimit D ab dem Absenden; sonst folgen bis zu r Wiederholungen mit zufälligem Abstand (gleichverteilt von 0 bis zum Doppelten des Grundabstands), wahlweise verdoppelnd (Zurückweichen, *backoff*), mit Wiederholbudget (*retry budget*) und Gesamtgeduld G als Verhalten. Regeln am Server: begrenzte Warteschlange (Lastabwurf, *load shedding*), Verwerfen alter Versuche mit Reserve, neueste zuerst (LIFO). Was beim Aufgeben geschieht: A nichts, B Wartende entfernen, C auch die laufende Bearbeitung beenden, D Zeitlimit nur bis zum Beginn der Bearbeitung. Alle Formeln und die Symbole stehen im 📐-Expander der App; die Annahmen im Reiter „Simulation und Grenzen“.

**„Erholt“:** nach dem Ende des Ansturms fünf Zählfenster (je 10 s) in Folge mit mindestens 90 % Erfolg, und in den letzten 200 s des Zählfensters höchstens die Hälfte gescheitert. **„Verloren“:** Anfragen mit Erstankunft ab Ansturmbeginn im Zählfenster ohne Erfolg. Bei einer Störung, die bleibt, wächst diese Zahl mit dem Fenster; Hauptmaß ist deshalb „erholt in x von n Läufen“.

## Methodik

* **Simulation:** Ereignisschleife in reinem Python (`wds_engine.py`); alle Regeln sehen dieselben Zufallszahlen (gemeinsame Zufallszahlen). Zufall: numpy `default_rng(SeedSequence([Zufalls-Seed, Zweck]))`. Die SplitMix64-Vorlage des Portfolios brauchte 36 µs je Exponentialzahl (gemessen), ein Lauf zieht über 40 000 Zahlen; für Messreihen mit Tausenden Läufen und die Live-Rechnung (unter etwa 2 s) ist sie zu langsam. Deshalb stehen Zahlen aus Zufallsläufen in den Tests als Band, nicht exakt.
* **Vorgerechnet:** vier Messtabellen als JSON (`wds_tab_voraussetzung.json`, `wds_tab_karte.json`, `wds_tab_kunde.json`, `wds_tab_regeln.json`), erzeugt von `tools/wds_make_tabellen.py` (Minuten, höchstens 2 Prozesse); `--check` rechnet eine Stichprobe neu und vergleicht (`tests/test_tabellen.py`). Zufalls-Seeds für Auswahl und Bewertung sind getrennt (`wds_messung.py`).
* **Exakt:** stationäre Verteilung einer Markov-Kette (ein Server, höchstens 6 Warteplätze, Zeitlimit exponentiell, `scipy.sparse`) für fünf Regeln, verglichen mit der Simulation unter denselben Annahmen. Die Kette stimmt für c = 1, höchstens 6 Warteplätze, exponentielles Zeitlimit und geometrisch viele Wiederholungen auf etwa einen Prozentpunkt mit der Simulation überein (Testtoleranz: das Größere aus 0,01 und 4 Standardfehlern); andere Fälle (c > 1, festes Zeitlimit, Zurückweichen, Budget) deckt sie nicht ab. Sie stützt, dass die Ereignisschleife das Modell in diesen Fällen richtig umsetzt, und zeigt nicht, dass das Modell die Wirklichkeit trifft.
* **Formeln:** Näherung S\* = c·D / (λ_Spitze − c) für die Ansturmdauer, ab der die Wartezeit das Zeitlimit erreicht (ohne Beweis); Versorgung λ·(r + 1) gegen c; M/M/c-Verweilzeit und Erlang B als Orakel.

## Befunde (gemessen, keine Behauptungen)

Wenn nichts anderes steht: **Grundfall** = 10 Server, Last 70 %, Zeitlimit 10 s, 3 Wiederholungen nach 0,1 s (zufällig 0 bis 0,2 s), Bearbeitungszeit exponentiell, Ansturm x2 für 60 s ab t = 100 s, unbegrenzte Schlange, 20 Zufalls-Seeds. Die Zufalls-Seeds je Zeile stehen in `wds_messung.py`; Grundfall-Regeln 3000 bis 3019, Fassungen 4100 bis 4119. Jede Zahl steht in `tests/test_claims.py` und stammt aus den Tabellen oben. Voraussetzung wie oben.

| Frage | Befund (Test) |
|---|---|
| Bleibt die Störung nach dem Ansturm? | Grundfall: **0 von 20 Läufen erholt**, 4.727 verlorene Anfragen im Mittel, 4,0 Versuche je Anfrage in den letzten 200 s. Ohne Wiederholungen **20 von 20**, 866 verloren (`test_grundfall_*`) |
| Hängt das an der Voraussetzung? | Raster aus 27 Lagen (c ∈ {3, 10, 50}, Last 50/70/90 %, Zeitlimit 3/10/30 s; Ansturm 150 % der Kapazität für 6 D; 5 Zufalls-Seeds je Lage; „hängt“ = höchstens 2 von 5 erholt). **A:** hängt in 27 von 27 Lagen (alle drei Verteilungen der Bearbeitungszeit). **B** (Wartende entfernen): exponentiell 23, fest 25, stark schwankend 19 von 27. **C** (laufende Bearbeitung beenden): exponentiell 0, stark schwankend 0, **fest 21** von 27. **D** (Zeitlimit nur bis Beginn): 0 von 27 in allen drei (`test_voraussetzung_*`) |
| Grundfall in den Fassungen | A 0, B 0 von 20; **C exponentiell 20 von 20, fest 0 von 20**; D 20 von 20 (Zählung mit den Zufalls-Seeds 4100 bis 4119; 37 verlorene Anfragen im Mittel der Zufalls-Seeds 3000 bis 3019) (`test_voraussetzung_grundfall_zaehlung`, `test_grundfall_verlorene_anfragen_im_mittel`) |
| Warum hilft der Abbruch bei exponentieller Dauer? | Restzeit R: bei exponentieller (gedächtnisloser) Dauer Erfolgswahrscheinlichkeit 1 − e^(−R) und belegte Zeit E[min(S, R)] = 1 − e^(−R): ein Erfolg je Sekunde Server-Arbeit, gleich wie knapp R ist; bei fester Dauer 1 s null Erfolge für R < 1, und Fassung C hängt dort in 21 von 27 Lagen, in den übrigen 6 nicht. Für stark schwankende Dauer ist es gemessen (Fassung C: 0 von 27 hängen), nicht hergeleitet (`test_voraussetzung_abbruch_*`) |
| Hilft eine Regel am Server? | Raster aus 162 Lagen (c, Last, Zeitlimit, 1 oder 3 Wiederholungen, drei Verteilungen; Ansturm 150 % der Kapazität für 6 D; 5 Zufalls-Seeds; „verhindert“ = 5 von 5 erholt), Abstand 0,01 D: Warteschlange 0,5·c·D **158**, Verwerfen mit Reserve min(3, D/2) **161**, neueste zuerst **160**, ohne Wiederholungen 154, naiv 0 von 162; Median der Anfragen ohne Erfolg 6,0 % / 3,1 % / 4,2 % / 25,4 %. Abstand 3 D: 160 / 159 / 162, Median 1,3 % / 0,64 % / 0,81 % (`test_raster_*`) |
| Im Grundfall je Regel | Warteschlange 50: 190 verloren, 20 von 20 erholt; Verwerfen Reserve 1: 277; Reserve 3: 77; neueste zuerst: 111; **Verwerfen ohne Reserve: 0 von 20, 4.371 verloren** (Fassung B ist dasselbe) (`test_grundfall_*`) |
| Wann kippt es? | Zwei Bedingungen in den gemessenen Fällen. Versorgung (nur Ansturm x4 für 120 s, 10 Läufe je Lage, sechs Punkte; zwischen 0,9 und 1,1 nicht gemessen): λ·(r + 1)/c = 0,6 / 0,9 / 0,9 → 10 von 10 erholt, im Median nach 225 / 2.535 / 1.630 s; 1,1 / 1,35 / 1,2 → 0 von 10. Dosis: gemessene Dauer (Raster Faktor 1,15) gegen S\* **innerhalb einer Stufe in 9 von 11 Lagen** (je nach Zufalls-Seeds 9 bis 10 von 11; Ausnahme das knappe Zeitlimit 3 s) (`test_versorgung`, `test_dosisgrenze_*`) |
| Entscheidet ein Lauf? | Nahe der Dosisgrenze nicht: erholt bei 20 / 25 / 30 / 60 s Ansturm in **146 / 82 / 33 / 0 von 200** Läufen (Zufalls-Seeds 0 bis 199) (`test_ein_lauf_entscheidet_*`) |
| Knappes Zeitlimit | Ohne jeden Ansturm bleiben bei 10 Servern, Last 70 % und Zeitlimit 3 s nur **3 von 20** Läufen stabil (mit 20 anderen Zufalls-Seeds 6 von 20); bei 5 s und 10 s je 20 von 20 (`test_knappes_zeitlimit_*`) |
| Bremsen beim Wiederholen (Kundenseite), G = 3 D | 100 Kombinationen (Budget, Abstand, Verdopplung, Wiederholungen) auf 5 Zufalls-Seeds abgestimmt, auf 20 anderen bewertet; Ansturm = Dosis · 25 s. Verlorene Anfragen bei Dosis 0,8 / 1,2 / 2,4 / 4: ohne Wiederholungen 66 / 244 / 983 / 1.893; abgestimmte Regeln 61 bis 66 / 263 bis 265 / 1.008 bis 1.013 / 1.918 bis 1.924: **kein nennenswerter Gewinn** (unter 10 % weniger Verluste); bei Dosis 1,2 bis 4 sind die abgestimmten Regeln 1 bis 8 % schlechter als gar keine Wiederholung (der Suchraum enthält r = 0 nicht) (`test_kundenseite_*`) |
| Bremsen beim Wiederholen, G = 10 D | Die bei Dosis 1,2 abgestimmte Regel (eine Wiederholung, Grundabstand 10 D, zufällig 0 bis 20 D; wegen G = 10 D wird rechnerisch nur etwa jeder zweite gescheiterte Versuch wiederholt, 90 von 200 s des Abstandsbereichs) gewinnt bei Dosis 0,8 (40 statt 66), erholt bei Dosis 1,2 in 19 von 20 Läufen und bei 2,4 und 4 in **0 von 20**; bei Dosis 1,2 verliert sie auf den 20 Bewertungs-Seeds mehr als ohne Wiederholungen (571 statt 244), obwohl sie beim Abstimmen auf 5 Zufalls-Seeds besser war. Die bei Dosis 2,4 abgestimmte Regel liegt in allen vier Dosen innerhalb von etwa 25 Anfragen bei „ohne Wiederholungen“. Mittelwerte über Läufe verdecken das Kippen |
| Server-Regeln gegen die Kundenseite | Abstand 0,01 D, G = 10 D, Dosis 0,8 / 1,2 / 2,4 / 4: Warteschlange 45 / 87 / 225 / 394; Verwerfen mit Reserve 3: 0 / 5 / 93 / 269; neueste zuerst 4 / 22 / 124 / 271; je 20 von 20 erholt |
| Warteschlange ohne Wiederholungen | Auch ohne jede Wiederholung verliert eine unbegrenzte Schlange mehr (66 / 244 / 983 / 1.893) als die kurze (46 / 86 / 218 / 382): Ein Teil des Gewinns kommt nicht vom Bremsen der Wiederholungen (`test_kurze_warteschlange_*`) |
| Rangfolge der Regeln | hängt an der Gesamtgeduld: G = D: Warteschlange 189, Verwerfen 185, neueste zuerst 223 verlorene Anfragen; G = 5 D: 189 / 70 / 104 (Abstand 0,01 D; Zählfenster 100 bis 1000 s; 20 Zufalls-Seeds); die ersten beiden bei G = D praktisch gleichauf (`test_gesamtgeduld_*`) |
| Zufälliges Zeitlimit (Mittel 10 s, der Server kennt es nicht) | Verwerfen bei Alter über 7 s: gleichverteilt 5 bis 15 s 20 von 20, **exponentiell 0 von 20**; Alter über 3 s: 20 von 20 (445 verloren); Warteschlange 50: 19 von 20 (692); neueste zuerst 20 von 20 (159) (`test_zufaelliges_zeitlimit`) |
| Server auf 10 s eingestellt, wirkliches Zeitlimit anders (Ansturm 150 % für 6 D) | Warteschlange 50 kippt bei 3 s (0 von 20), Verwerfen über 7 s bei 3, 5 und 7 s; neueste zuerst erholt bei allen sechs Werten von 3 bis 30 s (je 20 von 20; bei 3 s hängt schon die naive Webseite ohne Ansturm, siehe „Knappes Zeitlimit“, und die Aussage gilt nur für diesen Ansturm, 10 Server und Last 70 %) (`test_falsch_geschaetztes_zeitlimit`) |
| Preis im Normalbetrieb (ohne Ansturm) | Last 70 %: 99,9-%-Quantil der Zeit bis zum Erfolg bei neueste zuerst 7,9 s gegen 7,0 s. Last 90 %: **25,3 s gegen 8,4 s** (langer Tail), Median dafür 0,99 s gegen 1,34 s. Last 95 %: ohne Regel liegt der Anteil der Anfragen ohne Erfolg je Lauf zwischen unter 0,1 und 100 % (Mittel 41 %; in 12 von 20 Läufen über 25 %, in 6 unter 0,1 %, ein Lauf bricht ganz zusammen; der Mittelwert mischt zwei Zustände), mit den drei Regeln 0,24 bis 0,35 % im Mittel (`test_normalbetrieb_*`) |
| Gesamtgeduld als Verhalten oder nachträglich gezählt | Ohne Wiederholungen gleich (855,7 und 855,7); sonst oft deutlich verschieden (Verwerfen bei G = D: nachträglich gezählt 391, als Verhalten 185 verlorene Anfragen), bei der Warteschlange und bei G = 5 D (Verwerfen: 70 und 70) mit Abstand 0,01 D nahezu oder ganz gleich: Die App meint „Verhalten“ (`test_gesamtgeduld_*`) |

## Befunde und Korrekturen gegenüber der ersten Rechnung

Die Zahlen oben stammen aus einer Neu-Messung mit dem Code dieser Demo (neue Zufalls-Seeds); sie weichen von der ersten Rechnung ab, die Richtung blieb:

* Dosisgrenze: **9** statt 10 von 11 Lagen innerhalb einer Stufe; außerhalb liegen Zeitlimit 3 s (Stufe −10, der Dienst kippt auch ohne Ansturm) und 3 Server (Stufe −2: Die Näherung liegt dort zu hoch).
* Knappes Zeitlimit: 3 von 20 stabil statt 7 von 20.
* Streuung nahe der Grenze: 146 / 82 / 33 von 200 statt 150 / 92 / 37.
* Raster, Abstand 3 D: 160 / 159 / 162 statt 161 / 160 / 161; Abstand 0,01 D wie zuvor 158 / 161 / 160.
* Fassung B: exponentiell 23, fest 25, stark schwankend 19 von 27 Lagen (zuvor 24 / 26 / 18).
* Zufälliges Zeitlimit, Warteschlange 50: 19 statt 20 von 20 Läufen.
* Verlorene Anfragen sind im Mittel etwa 8 bis 10 % niedriger als in der ersten Rechnung (anderes Zählfenster und andere Zufalls-Seeds).
* Last 95 % ohne Regel: 41 % statt 50 % gescheiterter Anfragen; ein Lauf von 20 hat im Messfenster keinen einzigen Erfolg (das 99,9-%-Quantil ist dort nur über die übrigen 19 Läufe gebildet).
* Zeitlimit „fest“ bei Fassung C: 21 von 27 wie zuvor. Der Grundabstand 30 D gehört zum Suchraum der Kundenregeln; die bei G = 10 D und Dosis 2,4 (60 s Ansturm) abgestimmte Regel benutzt ihn mit einer Wiederholung. Wie mehrfaches Zurückweichen mit diesem Grundabstand abschneidet, ist nicht berichtet (`test_grundabstand_30_d_ist_im_suchraum_und_in_einer_gewaehlten_regel`).
* Die kurze Warteschlange wirkt auch ohne Wiederholungen (siehe Tabelle); das war in der ersten Rechnung ein Nebenbefund und ist hier Teil der Aussage über „wo man bremst“.

## Ehrliche Grenzen

* **Erfundener Dienst, keine Betriebsdaten.** Alle Zahlen gelten für dieses Modell mit diesen Parametern; kein Parameterbereich ist als typisch zu verstehen. Keine Empfehlung für den Betrieb, keine Aussage über reale Systeme außer den zitierten Literaturangaben.
* **Offenes System** (unabhängige Erstanfragen); ein geschlossenes System mit fester Nutzerzahl ist nicht gemessen.
* **Wer steuert was?** Der Betreiber ändert Webseite und Server (so gemessen). Laden Menschen von Hand neu, sind Abstand, Budget und Zahl der Wiederholungen nicht steuerbar; dann bleiben nur die Regeln am Server. Menschliches Neuladeverhalten ist nicht gemessen.
* **Kundenseite** nur für 10 Server, Last 70 %, Zeitlimit 10 s, exponentielle Bearbeitungszeit; größere Eimer, Abstände über 30 D und die Kombination aus Kundenregel und Server-Regel (außer Abstand 3 D) sind nicht gemessen. Zufälliges und falsch geschätztes Zeitlimit nur im Grundfall bzw. bei 10 Servern und Last 70 %. Fassungen B und C nur mit 3 Wiederholungen und Abstand 0,01 D. Die Regelparameter (Reserve 3 s, Abstand 3 D, Warteschlange 0,5·c·D) sind im Grundfall gewählt, nicht je Lage abgestimmt.
* **Die Näherung S\*** hat keinen Beweis; für knappe Zeitlimits gilt sie nicht (siehe oben). Die Aussagen zur Dosisgrenze setzen voraus, dass eine längere Ansturmdauer nicht seltener hängt; bei 50 und mehr Servern nur 10 Läufe.
* **Zahlen aus Zufallsläufen** sind Zählungen über die genannten Zufalls-Seeds, keine Wahrscheinlichkeiten; „kein Unterschied“ heißt höchstens: unter der genannten Zahl der Läufe nicht aufgelöst.
* **Kein Optimum:** Es wird nie „die beste Regel“ behauptet, nur, was von den geprüften Regeln in den gemessenen Lagen geschieht.
* **Quellen:** [Bronson u. a., „Metastable Failures in Distributed Systems“, HotOS 2021](https://sigops.org/s/conferences/hotos/2021/papers/hotos21-s11-bronson.pdf) (Begriff und Muster), [Huang u. a., „Metastable Failures in the Wild“, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/huang-lexiang) (22 Ausfälle in 11 Organisationen, in über 50 % mit Wiederholungen als Ursache des Fortbestehens), [Alvaro u. a., arXiv 2510.03551](https://arxiv.org/abs/2510.03551) und [Habibi u. a., arXiv 2309.16181](https://arxiv.org/abs/2309.16181) (Modelle metastabiler Ausfälle), [Google, SRE Book, „Addressing Cascading Failures“](https://sre.google/sre-book/addressing-cascading-failures/) und [Google, SRE Book, „Handling Overload“](https://sre.google/sre-book/handling-overload/), [M. Brooker, „What is Backoff For?“, Blog 2022](https://brooker.co.za/blog/2022/08/11/backoff.html) sowie die AWS Builders' Library ([„Timeouts, retries, and backoff with jitter“](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/), [„Using load shedding to avoid overload“](https://aws.amazon.com/builders-library/using-load-shedding-to-avoid-overload/)) für die bekannten Abhilfen. Ihre Modelle sind nicht nachgerechnet; ein Literaturwert-Test existiert deshalb nicht. Bekannt, nicht neu: metastabile Ausfälle durch Wiederholungen und die Abhilfen; die Demo beansprucht keine Neuheit.

## Verifikation

- **Handwerte** (`tests/test_handwerte.py`): sieben Regeln an drei Anfragen auf einem Server (Erfolge, Zeitpunkte, Server-Zeit) gegen eine eigene Schrittrechnung; Dosis (S\* = 25 s, λ·(r + 1) = 28 gegen 10); e^(−5) ohne Wiederholungen; Abbruch während der Bearbeitung.
- **Orakel** (`tests/test_oracle_wiederholsturm.py`): M/M/c-Verweilzeit (Phasentyp-Rechnung mit Matrixexponential) und Erlang B (abgeschnittene Poisson-Summe) gegen die Engine und gegen die Formeln der Demo; Lindley-Rekursion für einen Server; **zweite Umsetzung ohne Warteschlange** (Rekursion über die freien Server) für Ankunftsfolge, Verwerfen, B, C, D, zufälliges Zeitlimit und Gesamtgeduld: 200 Zufallsinstanzen, über 100.000 Anfragen, 0 abweichende Erfolge und Versuchszahlen; **exakte Markov-Kette** gegen Simulation (fünf Regeln, zwei Lagen, Band aus 4 Standardfehlern); zweite Definition von „erholt“ (Schlange am Ende) gegen die Fensterdefinition.
- **Eigenschaften** (`tests/test_eigenschaften.py`): gleiche Ausgabe bei gleichem Zufalls-Seed; B = Verwerfen ohne Reserve; Fassung D ohne vergebliche Server-Zeit; Zeiten mal a und Raten durch a; ohne Warteschlangenbildung alle Regeln pfadgleich; jede Regel weicht im Grundfall ab.
- **Einheiten, Randfälle, Verdikte** (`tests/test_einheiten.py`, `tests/test_edge_cases.py`, `tests/test_verdicts.py`): Mini-Instanzen von Hand, c = 1, K = 0, r = 0, Ansturmdauer 0, Verwerfalter an den Grenzen, Preset ohne Wirkung, ungültiger Permalink; jede Zahl und Schwelle der Verdikte, Voraussetzung in jedem Text.
- **Claims** (`tests/test_claims.py`): jede Zahl dieser README; **Tabellen** (`tests/test_tabellen.py`): Stichprobe neu gerechnet gegen die gespeicherte.
- **Oberfläche:** AppTest-Rauchtest, jeder Reiter mit jedem Preset, jede Option jedes Auswahlreglers, Randwerte aller Zahlenregler, Regler-Maximum (`tests/test_app.py`, `tests/test_app_regler.py`, `tests/test_worst_case.py`), Layout und Footer (`tests/test_layout.py`, `tests/test_footer.py`), `modul_frisch` (`tests/test_modul_frisch.py`) und Laufzeit-Importe.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: vier Reiter, drei Kernfragen, Expander mit Regeln, Markov-Kette, Grenzen und Formeln |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit (streamlit, numpy, scipy, pandas, plotly) bzw. plus pytest |
| `wds_engine.py` | Ereignissimulation (Server, Schlange, Zeitlimit, Wiederholungen, Regeln) |
| `wds_zufall.py` | Zufallsgrößen je Lauf (Ankünfte, Bearbeitungszeiten, Abstände, Zeitlimits) |
| `wds_kennzahlen.py` | „erholt“ (zwei Definitionen), „verloren“, Verlauf, Restzeit |
| `wds_formeln.py` | S\*, Versorgung, M/M/c-Verweilzeit, Erlang B und C |
| `wds_kette.py` | exakte Markov-Kette und Simulation unter denselben Annahmen |
| `wds_messung.py` | Messlogik der vorgerechneten Tabellen (Raster, Karte, Kundenseite, Normalbetrieb) |
| `wds_frozen.py` | Zugriff auf die vier JSON-Tabellen |
| `wds_tab_*.json` | die vorgerechneten Messtabellen |
| `wds_evaluation.py` | Einstellungen, Läufe, Verdikte (reine Funktionen) |
| `wds_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `wds_texts.py` | Texte der Expander (Regeln, Modell, Grenzen, Quellen, Formeln) |
| `wds_constants.py`, `wds_presets.py`, `wds_layout.py` | Regler, Presets, Permalink, fester Kopf |
| `tools/wds_make_tabellen.py` | erzeugt und prüft die Tabellen (`--check`) |
| `tests/` | Handwerte, Orakel, Eigenschaften, Claims, Tabellen, Verdikte, Presets, Layout, AppTest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

Feste Nutzerzahl (geschlossenes System); mehrere Dienststufen hintereinander; Erkennen doppelter Anfragen; Circuit Breaker, CoDel, automatisches Hochskalieren; Prioritäten; menschliches Neuladeverhalten; Kosten; ein Optimierungsverfahren für Zulassung oder Reihenfolge; ein PDF-Export; Aussagen über reale Systeme. Für mehrfaches Zurückweichen mit Grundabstand 30 D gibt es keinen berichteten Wert.

## Nachbar-Demos

* [`erlang-a-demo`](https://github.com/sebastian-hanisch/erlang-a-demo): Warteschlange mit ungeduldigen Kunden, die nach dem Abbruch nicht wiederkommen. Hier kommen sie wieder, und der Server arbeitet an Aufgegebenem; Fassung D ist dort ein Erlang-A-System mit Wiederholern.
* [`erlang-b-demo`](https://github.com/sebastian-hanisch/erlang-b-demo): Verlustsystem; mit K = 0 und r = 0 ist die Engine hier Erlang B (Orakel).
* [`mmc-queue-demo`](https://github.com/sebastian-hanisch/mmc-queue-demo), [`mm1-queue-demo`](https://github.com/sebastian-hanisch/mm1-queue-demo): M/M/c und M/M/1; die Formel dient hier nur als Orakel.
* [`kipppunkt-bifurkation-demo`](https://github.com/sebastian-hanisch/kipppunkt-bifurkation-demo): zwei Zustände, Auslöser und Zurückfinden als Differentialgleichung mit Rauschen; hier eine Ereignissimulation einer Warteschlange.
* [`volles-netz-demo`](https://github.com/sebastian-hanisch/volles-netz-demo): ein Netz läuft trotz Auslastung unter 100 % voll (Pufferpriorität); hier entsteht die Rückkopplung durch Kunden.
* [`priority-queue-demo`](https://github.com/sebastian-hanisch/priority-queue-demo): Reihenfolge der Abfertigung; neueste zuerst ist hier nur eine Überlastregel, ohne Prioritätsklassen.
* [`pull-push-demo`](https://github.com/sebastianhanisch-net/pull-push-demo): „Begrenzung hilft“, aber ohne Zeitlimit und Wiederholer.
* [`anfragen-verdoppeln-demo`](https://github.com/sebastianhanisch-net/anfragen-verdoppeln-demo): zusätzliche Versuche erhöhen die Last; dort eine gezielte Zweitkopie gegen den Tail ohne Zeitlimit-Rückkopplung, hier das Neuladen nach Scheitern.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Die Suite umfasst **302 Tests**.

Gebaut mit Streamlit, Plotly, NumPy, SciPy und pandas.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zum Thema: [IT-Systeme und Rechenzentren](https://sebastianhanisch.net/it-systeme-rechenzentren-optimierung.html).
