"""Der Ansturm ist vorbei, die Störung bleibt - interaktive Fall-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein erfundener Online-Dienst: Wiederholungen der Webseite, Zeitlimit und Warteschlange am Server. Simulation (Ereignisschleife), vorgerechnete Messtabellen und eine
exakte Markov-Kette als Gegenprobe. Aufbau und Regeln stehen im DEMO-PLAYBOOK.md (§2).

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import time

import pandas as pd
import streamlit as st

import wds_constants as C
import wds_evaluation as E
import wds_formeln as F
import wds_frozen as FZ
import wds_kette as KT
import wds_texts as T
from wds_layout import dunkles_design, kopf_css
from wds_presets import init_session_state_defaults, load_permalink_settings, randomize_seed, sidebar_presets, sync_query_params, bounds, options
from wds_visualization import build_balken, build_karte, build_rest, build_schlange_kette, build_verlauf, build_versorgung, build_vier

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Der Ansturm ist vorbei, die Störung bleibt – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False, max_entries=200)
def _lauf(p, seed, restzeit=False):
    return E.rechne(p, seed, restzeit)


@st.cache_data(show_spinner=False, max_entries=50)
def _zehn(p, seed):
    return E.zehn_laeufe(p, seed)


@st.cache_data(show_spinner=False, max_entries=20)
def _kette_gegen_simulation(lam, D, q, nu, K, seeds, horizont):
    zeilen = []
    for regel in KT.REGELN:
        exakt = KT.kette(regel, lam, D, q, nu, K)
        sim = KT.simulation_zum_modell(regel, lam, D, q, nu, K, range(seeds), horizont)
        zeilen.append(dict(regel=regel, kette=exakt["erfolg"], simulation=sim["erfolg"], se=sim["se_erfolg"], versuche_kette=exakt["versuche"],
                           versuche_sim=sim["versuche"], zustaende=exakt["zustaende"], grenze=exakt["p_grenze"]))
    return zeilen


def de(x, nd=1):
    return E.de(x, nd)


def zeige(verdikt):
    art, text = verdikt
    getattr(st, art)(text)


FARBEN = {"gewählte Einstellung": C.COLOR_GEWAEHLT, "niemand lädt neu": C.COLOR_OHNE, "naive Webseite": C.COLOR_NAIV}
FARBEN_VERSION = {E.VERSION_NAMEN["nichts"]: C.COLOR_NAIV, E.VERSION_NAMEN["wartende"]: C.COLOR_SERVER, E.VERSION_NAMEN["alles"]: "#8e6bbf",
                  E.VERSION_NAMEN["bis_beginn"]: C.COLOR_GEWAEHLT}
FARBEN_RESERVE = {"Reserve 0 s": C.COLOR_NAIV, "Reserve 1 s": C.COLOR_SERVER, "Reserve 3 s": C.COLOR_GEWAEHLT, "Reserve 5 s": C.COLOR_OHNE}

# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in wds_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Der Ansturm ist vorbei, die Störung bleibt")
st.markdown(T.EINLEITUNG)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/wiederholsturm-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein erfundener Online-Dienst bekommt kurz zu viele Anfragen. Die Webseite sendet nach dem Zeitlimit selbst neu, und diese Wiederholungen sind zusätzliche Last. Der Ansturm endet, die normale Last kehrt zurück, und der Dienst antwortet trotzdem nicht mehr rechtzeitig, weil die Server auch Versuche bearbeiten, deren Zeitlimit schon abgelaufen ist. Das heißt metastabil: Ein Auslöser genügt, danach bleibt der Zustand von allein. Die Demo zeigt, wann das geschieht, wo man am Server oder beim Wiederholen bremsen kann und unter welcher Voraussetzung die Störung bleibt. Alle Daten sind erfunden; es ist ein Anwendungsbeispiel, keine Beratung.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/wiederholsturm-erklaert.html)
        """
    )
# erklaerseite:einfach:end
st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Dienst**")
    c = st.selectbox("Server c", options("c_select"), key="c_select", help="Gleiche Server; mittlere Bearbeitungszeit 1 s.")
    last = st.slider("Last der Erstanfragen (% der Kapazität)", *bounds("last_slider"), key="last_slider", step=C.LAST_SCHRITT,
                     help="Rate der Erstanfragen im Normalbetrieb: Last · c je Sekunde.")
    service = st.selectbox("Bearbeitungszeit", options("service_select"), key="service_select", format_func=C.SERVICE_NAMEN.get,
                           help="Verteilung der Bearbeitungszeit eines Versuchs (Mittel 1 s), je Versuch neu gezogen.")
    st.markdown("**Ansturm**")
    dauer = st.slider("Dauer des Ansturms (s)", *bounds("dauer_slider"), key="dauer_slider", step=C.DAUER_SCHRITT,
                      help="Beginn bei t = 100 s. Bei 0 gibt es keinen Ansturm.")
    faktor = st.slider("Ansturm: Faktor der Ankunftsrate", *bounds("faktor_slider"), key="faktor_slider", step=C.FAKTOR_SCHRITT,
                       disabled=dauer == 0, help="Ankunftsrate im Ansturm = Faktor mal die normale Rate.")
    st.markdown("**Webseite**")
    D = st.selectbox("Zeitlimit D je Versuch (s)", options("D_select"), key="D_select", format_func=lambda x: f"{x:g} s".replace(".", ","),
                     help="Nach D ohne Antwort gibt die Webseite den Versuch auf.")
    geduld = st.selectbox("Zeitlimit: fest oder zufällig", options("geduld_select"), key="geduld_select", format_func=C.GEDULD_NAMEN.get,
                          help="Zufällig: jedes Versuchs Zeitlimit wird gezogen (Mittel D); der Server kennt es nicht.")
    r = st.slider("Wiederholungen je Anfrage", *bounds("r_slider"), key="r_slider", step=1, help="0: niemand lädt neu.")
    ohne_r = r == 0
    abstand = st.selectbox("Grundabstand zwischen Versuchen (in D)", options("abstand_select"), key="abstand_select", disabled=ohne_r,
                           format_func=lambda x: f"{x:g} D".replace(".", ","), help="Der Abstand ist zufällig gleichverteilt zwischen 0 und dem Doppelten.")
    verdopplung = st.toggle("Zurückweichen (Abstand je Wiederholung verdoppeln)", key="verdopplung_toggle", disabled=ohne_r)
    budget = st.selectbox("Wiederholbudget", options("budget_select"), key="budget_select", format_func=C.BUDGET_NAMEN.get, disabled=ohne_r,
                          help="Eimer der Größe 10 (startet voll); jede Wiederholung kostet 1.")
    G = st.selectbox("Gesamtgeduld (in D)", options("G_select"), key="G_select", format_func=lambda x: f"{x:g} D", disabled=ohne_r,
                     help="Nach G ab dem ersten Absenden gibt es keinen neuen Versuch.")
    st.markdown("**Server**")
    K = st.selectbox("Warteschlange", options("K_select"), key="K_select", format_func=C.K_NAMEN.get,
                     help="Plätze in der Schlange, als Bruchteil von c · D (D: Zeitlimit, mit dem der Server rechnet).")
    order = st.radio("Reihenfolge", options("order_radio"), key="order_radio", format_func=C.ORDER_NAMEN.get, horizontal=True)
    reserve = st.selectbox("Verwerfen alter Versuche", options("reserve_select"), key="reserve_select", format_func=C.RESERVE_NAMEN.get,
                           help="Reserve m: Versuche, die älter als D − m sind, werden beim Entnehmen übersprungen.")
    aufgeben = st.selectbox("Was geschieht beim Aufgeben?", options("aufgeben_select"), key="aufgeben_select", format_func=C.AUFGEBEN_NAMEN.get,
                            help="Fassung A bis D der Voraussetzung (Reiter „Ansturm und danach“).")
    dsrv = st.selectbox("Zeitlimit, mit dem der Server rechnet", options("dsrv_select"), key="dsrv_select", format_func=C.DSRV_NAMEN.get,
                        help="Wirkt nur mit begrenzter Warteschlange oder Verwerfen; „wie das Zeitlimit der Webseite“ heißt: der Server kennt es richtig.")
    st.markdown("**Zufall**")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

ansicht_roh = st.session_state.get("ansicht")
ansicht = ansicht_roh if ansicht_roh in C.ANSICHTEN else C.DEFAULT_ANSICHT
sync_query_params({"c_select": c, "last_slider": last, "service_select": service, "dauer_slider": dauer, "faktor_slider": faktor, "D_select": D,
                   "geduld_select": geduld, "r_slider": r, "abstand_select": abstand, "verdopplung_toggle": verdopplung, "budget_select": budget,
                   "G_select": G, "K_select": K, "order_radio": order, "reserve_select": reserve, "aufgeben_select": aufgeben, "dsrv_select": dsrv,
                   "seed_input": int(seed), "ansicht": ansicht})

s = E.Settings(int(c), int(last), service, int(dauer), float(faktor), float(D), geduld, int(r), float(abstand), bool(verdopplung), budget, float(G), K,
               order, reserve, aufgeben, dsrv, int(seed))
p = E.zu_params(s)
d_srv = E.server_zeitlimit(s)
p_ohne = p.mit(r=0)
p_serverlos = E.ohne_server_regeln(p)

e = _lauf(p, s.seed)
e_ohne = e if s.r == 0 else _lauf(p_ohne, s.seed)
e_serverlos = e if not E.hat_server_regeln(p) else _lauf(p_serverlos, s.seed)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis dieser Einstellung")
st.caption(f"Ein Lauf mit Zufalls-Seed {s.seed}; die Zählung über viele Läufe steht in den Reitern und auf dem Knopf „{C.ZEHN_LAEUFE} Läufe“.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Erholt nach dem Ansturm?", "ja" if e.erholt else "nein", delta=f"ohne Wiederholungen: {'ja' if e_ohne.erholt else 'nein'}", delta_color="off")
m2.metric("Verlorene Anfragen", E.ganz(e.verloren), delta=f"{e.verloren - e_ohne.verloren:+,}".replace(",", ".") + " gegen niemand lädt neu", delta_color="inverse")
m3.metric("Vergebliche Server-Zeit", f"{de(100 * e.vergeblich)} %", delta="Anteil der Server-Zeit ohne zählenden Erfolg", delta_color="off")
m4.metric("Versuche je Anfrage (letzte 200 s)", de(e.versuche_spaet), delta=f"ohne Wiederholungen: {de(e_ohne.versuche_spaet)}", delta_color="off")

st.segmented_control("Ansicht", C.ANSICHTEN, key="ansicht", format_func=C.ANSICHT_NAMEN.get, selection_mode="single", label_visibility="collapsed")


def reiter_ansturm():
    st.markdown("### Ansturm und danach")
    st.caption("Grau hinterlegt: der Ansturm. Danach kehren die Ankünfte zur normalen Rate zurück.")
    st.plotly_chart(build_verlauf(p, {"gewählte Einstellung": e, "niemand lädt neu": e_ohne}, FARBEN), width="stretch", key="chart_verlauf")
    grund = streu = None
    if E.gleicht_grundfall(s):
        g1, g2 = FZ.grundfall_regel("naiv"), FZ.grundfall_regel("ohne Wiederholungen")
        grund = (g1["erholt"], g2["erholt"], g1["n"])
    if E.gleicht_grundfall(s, ausser=("seed", "dauer")) and float(s.dauer) in (20.0, 25.0, 30.0, 60.0):
        x = FZ.streuung(float(s.dauer))
        streu = (x["dauer"], x["erholt"], x["n"])
    zeige(E.verdict_ansturm(grund, streu))
    schluessel = (s,)
    if st.button(f"🎲 {C.ZEHN_LAEUFE} Läufe an dieser Einstellung", key="zehn_start"):
        t0 = time.perf_counter()
        with st.spinner(f"Rechne {C.ZEHN_LAEUFE} Läufe (Zufalls-Seeds {s.seed} bis {s.seed + C.ZEHN_LAEUFE - 1}) ..."):
            st.session_state["zehn"] = (schluessel, _zehn(p, s.seed), time.perf_counter() - t0)
    z = st.session_state.get("zehn")
    if z and z[0] == schluessel:
        st.success(f"{z[1]} von {C.ZEHN_LAEUFE} Läufen erholen sich (Zufalls-Seeds {s.seed} bis {s.seed + C.ZEHN_LAEUFE - 1}; Rechenzeit {de(z[2])} s).")

    st.markdown("### Die Voraussetzung: Was geschieht beim Aufgeben?")
    st.caption("Dieselbe Lage in den vier Fassungen A bis D, übrige Einstellungen wie in der Seitenleiste. Fassung D erfüllt die Voraussetzung nicht.")
    vier = {E.VERSION_NAMEN[f]: _lauf(p.mit(aufgeben=f), s.seed) for f in C.AUFGEBEN_OPTIONEN}
    st.plotly_chart(build_vier(p, vier, FARBEN_VERSION), width="stretch", key="chart_vier")
    st.caption(E.satz_voraussetzung_lauf(s.seed, vier[E.VERSION_NAMEN[s.aufgeben]], s.aufgeben))
    zeige(E.verdict_voraussetzung(s.aufgeben, s.service, FZ.vz_grundfall(s.service, s.aufgeben), FZ.vz_haengt(s.service, s.aufgeben)))
    tab = [dict(Fassung=E.VERSION_NAMEN[f], **{f"Grundfall: erholt von {FZ.vz_grundfall(sv, f)['n']}": FZ.vz_grundfall(sv, f)["erholt"],
                                                "Raster: Lagen mit Hängen (von 27)": FZ.vz_haengt(sv, f)[0]}) for sv in (s.service,) for f in C.AUFGEBEN_OPTIONEN]
    st.dataframe(pd.DataFrame(tab), hide_index=True, width="stretch")
    st.caption(f"Vorgerechnet, {C.SERVICE_NAMEN[s.service]}e Bearbeitungszeit: Grundfall = 10 Server, Last 70 %, Zeitlimit 10 s, 3 Wiederholungen nach 0,1 s, Ansturm x2 für 60 s, 20 Läufe. "
               "Raster = 27 Lagen (c ∈ {3, 10, 50}, Last 50/70/90 %, Zeitlimit 3/10/30 s), Ansturm 150 % der Kapazität für 6 D, 5 Zufalls-Seeds je Lage; „hängt“ = höchstens 2 von 5 Läufen erholt.")


def reiter_wann():
    st.markdown("### Wann bleibt die Störung?")
    st.caption("In den gemessenen Fällen zwei Bedingungen: Die Versorgung (λ·(r + 1) gegen c) und die Dosis (Dauer des Ansturms gegen S*). Karte und Punkte sind vorgerechnet.")
    sst = F.s_stern(s.c, s.D, s.last / 100.0, s.faktor) if s.dauer > 0 else None
    versorg = F.versorgung(s.c, s.last / 100.0, s.r)
    karte = FZ.karte(s.last / 100.0, s.r) if (s.c == 10 and s.D == 10.0 and s.r in (1, 3)) else None
    zelle = None
    marke = None
    if karte is not None:
        if s.faktor in karte["faktoren"] and float(s.dauer) in karte["dauern"]:
            zelle = (karte["erholt"][karte["faktoren"].index(s.faktor)][karte["dauern"].index(float(s.dauer))], karte["n"])
            marke = (f"{s.dauer:.0f}", f"x{s.faktor:g}".replace(".", ","))
        st.plotly_chart(build_karte(karte, marke), width="stretch", key="chart_karte")
        st.caption(f"Vorgerechnete Karte: Anteil der erholten Läufe (von {karte['n']}) bei 10 Server, Last {s.last} %, Zeitlimit 10 s, {s.r} Wiederholung(en) nach 0,1 s, "
                   "Dauer und Faktor des Ansturms wie angegeben. Das Kreuz markiert die Einstellung, wenn sie auf einem Rasterpunkt liegt.")
    else:
        st.info("Die vorgerechnete Karte gilt für 10 Server, Zeitlimit 10 s, Last 50, 70 oder 90 % und 1 oder 3 Wiederholungen; für diese Einstellung gibt es keine.")
    st.plotly_chart(build_versorgung(FZ.versorgung_zeilen(), versorg), width="stretch", key="chart_versorgung")
    st.caption("Vorgerechnet: Ansturm x4 für 120 s, Beobachtung 6000 s, 10 Läufe je Punkt (10 Server, Zeitlimit 10 s, Abstand 0,1 s, Last 30 bis 55 %, 1 bis 3 Wiederholungen). "
               "Grün: alle 10 erholt, rot: keiner.")
    zeilen = [z for z in FZ.versorgung_zeilen() if z["erholt"] == z["n"] and z["median"]]
    schnell = (min(z["median"] / 120.0 for z in zeilen), max(z["median"] / 120.0 for z in zeilen)) if zeilen else None
    ohne = FZ.ohne_ansturm(s.D) if (s.c == 10 and s.last == 70 and s.D in (3.0, 5.0, 10.0) and s.r == 3) else None
    zeige(E.verdict_wann(p, sst, versorg, zelle, schnell, (ohne["nicht_zusammengebrochen"], ohne["n"]) if ohne else None))
    st.markdown("**Dosisgrenze: Näherung S\\* gegen Messung**")
    zeilen = [{"Server": z["c"], "Zeitlimit (s)": z["D"], "Last (%)": round(100 * z["rho"]), "Faktor": z["mult"], "S* (Näherung, s)": round(z["s_stern"], 1),
               "gemessen (s)": round(z["gemessen"], 1), "Stufen (Raster 1,15)": z["stufe"], "Läufe": z["laeufe"]} for z in FZ.dosis_zeilen()]
    st.dataframe(pd.DataFrame(zeilen), hide_index=True, width="stretch")
    innen, alle = FZ.dosis_innerhalb()
    st.caption(f"„Gemessen“: kleinste Dauer im Raster (Faktor 1,15 je Stufe, ausgehend von S*), ab der höchstens die Hälfte der Läufe erholt ist; 3 Wiederholungen nach 0,1 s (0,01 D). "
               f"Innerhalb einer Stufe in {innen} von {alle} Lagen (mit anderen Zufalls-Seeds 9 bis 10 von 11). Ausnahmen: Zeitlimit 3 s (der Dienst bricht schon ohne Ansturm zusammen) und 3 Server (Näherung zu hoch).")


def reiter_wo():
    st.markdown("### Bremsen beim Wiederholen (Server unverändert)")
    naiv = E.naive_webseite(p)
    e_naiv = _lauf(naiv, s.seed)
    namen = ["gewählte Einstellung", "niemand lädt neu", "naive Webseite"]
    ergebnisse = [e, e_ohne, e_naiv]
    st.plotly_chart(build_balken(namen, [x.verloren for x in ergebnisse], [x.erholt for x in ergebnisse], "verlorene Anfragen", referenz=e_ohne.verloren,
                                 referenz_name="niemand lädt neu"), width="stretch", key="chart_bremsen")
    st.caption("Grün: in diesem Lauf erholt, rot: nicht erholt. Naive Webseite: 3 Wiederholungen nach 0,1 s ohne Zurückweichen und Budget (Gesamtgeduld wie eingestellt).")
    zeige(E.verdict_bremsen_lauf(s.seed, e, e_ohne, e_naiv, s.r))
    G_in_d = s.G
    tab = FZ.kunde_tabelle(G_in_d)
    st.markdown(f"**Vorgerechnet: Kundenseite bei Gesamtgeduld G = {G_in_d:g} D** (verlorene Anfragen; erholt von 20)")
    df = pd.DataFrame([{"Regel": z["regel"], **{f"Dosis {de(d)} ({d * C.KUNDE_S_STERN:.0f} s)": f"{z['verloren'][i]:,.0f} ({z['erholt'][i]})".replace(",", ".") for i, d in enumerate(C.KUNDE_DOSEN)}}
                       for z in tab])
    st.dataframe(df, hide_index=True, width="stretch")
    ohne = FZ.kunde_zeile(G_in_d, "ohne Wiederholungen")["verloren"]
    regeln = {z["regel"]: z["verloren"] for z in tab if z["regel"].startswith("Kundenregel")}
    erholt = {z["regel"]: z["erholt"] for z in tab if z["regel"].startswith("Kundenregel")}
    zeige(E.verdict_bremsen_tabelle(G_in_d, ohne, regeln, erholt))
    st.caption("100 Kombinationen aus Budget, Abstand, Verdopplung und Wiederholungen wurden auf 5 Zufalls-Seeds abgestimmt (Auswahl) und auf 20 anderen bewertet; "
               "10 Server, Last 70 %, Zeitlimit 10 s, exponentielle Bearbeitungszeit, Ansturm x2.")

    st.markdown("### Regeln am Server")
    kn = round(0.5 * s.c * d_srv)
    server = {"ohne Regel": E.ohne_server_regeln(p), f"Warteschlange {kn} Plätze": E.ohne_server_regeln(p).mit(K=kn),
              "Verwerfen, Reserve 3 s": E.ohne_server_regeln(p).mit(drop=d_srv - min(3.0, d_srv)), "neueste zuerst": E.ohne_server_regeln(p).mit(order="lifo")}
    laeufe = {n: _lauf(q, s.seed) for n, q in server.items()}
    st.plotly_chart(build_balken(list(laeufe), [x.verloren for x in laeufe.values()], [x.erholt for x in laeufe.values()], "verlorene Anfragen"),
                    width="stretch", key="chart_regeln")
    st.caption("Webseite wie eingestellt; der Server mit der jeweiligen Regel (Zeitlimit, mit dem der Server rechnet: "
               f"{d_srv:g} s). Grün: erholt, rot: nicht erholt.".replace(".", ","))
    zeige(E.verdict_regeln_lauf(p, s.seed, laeufe))
    a = {n: FZ.raster_zaehlung("a", n) for n in ("naiv", "ohne Wiederholungen", "Warteraum", "Verwerfen", "neueste zuerst")}
    b = {n: FZ.raster_zaehlung("b", n) for n in ("Warteraum", "Verwerfen", "neueste zuerst")}
    zeige(E.verdict_regeln_raster(a, "0,01 D"))
    zeige(E.verdict_regeln_raster(b, "3 D"))
    zeige(E.verdict_warteraum_ohne_wiederholung(FZ.kunde_zeile(10, "ohne Wiederholungen")["verloren"], FZ.kunde_zeile(10, "ohne Wiederholungen, Warteraum 0,5 c D")["verloren"]))
    gz = {G: {"Warteraum": FZ.gesamtgeduld_zeile("Warteraum 50, Abstand 0,01 D")[f"{G:g}|verhalten"], "Verwerfen": FZ.gesamtgeduld_zeile("Verwerfen, Alter > 7, Abstand 0,01 D")[f"{G:g}|verhalten"],
                "neueste zuerst": FZ.gesamtgeduld_zeile("neueste zuerst, Abstand 0,01 D")[f"{G:g}|verhalten"]} for G in (1.0, 2.0, 5.0)}
    zeige(E.verdict_rangfolge(gz))
    geduld = dict(verwerfen_exp=FZ.geduld_zeile("Verwerfen, Alter > 7")["exp"]["erholt"], lifo_exp=FZ.geduld_zeile("neueste zuerst")["exp"]["erholt"])
    fa = lambda name: FZ.falsch_zeile(name)["erholt"][FZ.falsch_zeile(name)["D"].index(3.0)]  # noqa: E731
    falsch = dict(warteraum_3=fa("Warteraum 50"), verwerfen_3=fa("Verwerfen, Alter > 7"), lifo_3=fa("neueste zuerst"))
    normal = dict(ohne=FZ.normal_zeile(0.9, "Ankunftsfolge, unbegrenzt")["quantil999"], lifo=FZ.normal_zeile(0.9, "neueste zuerst")["quantil999"])
    zeige(E.verdict_regeln_grenzen(geduld, falsch, normal))
    st.markdown("**Preis im Normalbetrieb (ohne Ansturm)**")
    st.dataframe(pd.DataFrame([{"Last (%)": round(100 * z["rho"]), "Regel": z["regel"], "Median (s)": round(z["median"], 2), "99,9-%-Quantil (s)": round(z["quantil999"], 1),
                                "Anfragen ohne Erfolg (%)": round(100 * z["ohne_erfolg"], 2)} for z in FZ.laden("regeln")["normal"]]), hide_index=True, width="stretch")
    st.caption("Vorgerechnet: 10 Server, Zeitlimit 10 s, 3 Wiederholungen nach 0,1 s, ohne Ansturm, Horizont 3000 s, 20 Zufalls-Seeds; Zeit bis zum Erfolg für Anfragen von 200 bis 2800 s.")


def reiter_verwerfen():
    st.markdown("### Warum Verwerfen ohne Reserve nicht reicht")
    st.caption("Verwerfen mit Reserve m: Der Server überspringt Versuche, die älter als D − m sind. Gezeigt: die Restzeit bis zum Zeitlimit, wenn die Bearbeitung beginnt "
               "(Beginne ab 200 s nach dem Ansturm). Ist die Restzeit kleiner als die Bearbeitungszeit, ist die Arbeit vergeblich.")
    nach = {}
    for m in (0.0, 1.0, 3.0, 5.0):
        m_eff = min(m, d_srv)
        nach[m] = _lauf(E.ohne_server_regeln(p).mit(drop=d_srv - m_eff), s.seed, True)
    namen = {m: f"Reserve {m:.0f} s" for m in nach}
    st.plotly_chart(build_rest({namen[m]: e_ for m, e_ in nach.items()}, FARBEN_RESERVE), width="stretch", key="chart_rest")
    st.dataframe(pd.DataFrame([{"Reserve (s)": f"{m:.0f}", "Erholt": "ja" if x.erholt else "nein", "Verlorene Anfragen": x.verloren, "Beginne ab 200 s nach dem Ansturm": x.rest_n,
                                "Median der Restzeit (s)": None if not x.rest_n else round(x.rest_median, 2),
                                "rechtzeitig fertig (%)": None if not x.rest_n else round(100 * x.rest_rechtzeitig, 1)} for m, x in nach.items()]), hide_index=True, width="stretch")
    zeige(E.verdict_verwerfen(p, s.seed, nach))
    st.caption("Der Server ist hier ohne Warteplatz-Grenze und in Ankunftsfolge; nur die Reserve ändert sich. Ein einzelner Lauf: „erholt“ kann beim Zufalls-Seed wechseln.")


if ansicht == "ansturm":
    reiter_ansturm()
elif ansicht == "wann":
    reiter_wann()
elif ansicht == "wo":
    reiter_wo()
else:
    reiter_verwerfen()

# --- Kernfragen ----------------------------------------------------------------------------------------------------------------------------

st.markdown("---")
st.markdown("## ❓ Die drei Kernfragen")
st.markdown("**1. Erholt sich der Dienst nach dem Ansturm?**")
zeige(E.verdict_erholt(p, s.seed, e, e_ohne))
st.markdown("**2. Wie viele Anfragen gehen verloren, verglichen mit „niemand lädt neu“?**")
zeige(E.verdict_verloren(p, s.seed, e, e_ohne))
st.markdown("**3. Woran liegt es: an der Webseite oder am Server?**")
zeige(E.verdict_ursache(p, s.seed, e, e_ohne, e_serverlos))

st.markdown("---")

# --- Methodenvergleich ---------------------------------------------------------------------------------------------------------------------

with st.expander("🔧 Wie wir das erreichen – vollständiger Methodenvergleich"):
    tab_regeln, tab_exakt, tab_grenzen = st.tabs(["Regeln", "🧮 Exakt (Markov-Kette)", "Simulation und Grenzen"])
    with tab_regeln:
        st.markdown(T.REGELN_TABELLE)
    with tab_exakt:
        st.markdown(T.EXAKT_ERKLAERUNG)
        x1, x2, x3, x4, x5 = st.columns(5)
        lam = x1.selectbox("λ je Sekunde", (0.6, 0.9), index=1, key="ex_lam", format_func=lambda v: de(v, 1))
        dd = x2.selectbox("Zeitlimit D (Mittel, s)", (4.0, 6.0), index=1, key="ex_D", format_func=lambda v: de(v, 0))
        q = x3.selectbox("Wiederholung mit Wahrscheinlichkeit q", (0.75, 0.9), index=1, key="ex_q", format_func=lambda v: de(v, 2))
        nu = x4.selectbox("Rate ν der Wartezeit", (1.0, 2.0), key="ex_nu", format_func=lambda v: de(v, 0))
        kk = x5.slider("Warteplätze K", 0, KT.K_MAX, 3, key="ex_K")
        arg = (lam, dd, q, nu, kk, 8, 10000.0)
        if st.button("Exakt lösen und simulieren", key="exact_start"):
            t0 = time.perf_counter()
            with st.spinner("Löse die Markov-Ketten und simuliere (8 Zufalls-Seeds je Regel) ..."):
                st.session_state["exact_done"] = (arg, _kette_gegen_simulation(*arg), time.perf_counter() - t0)
        fertig = st.session_state.get("exact_done")
        if fertig and fertig[0] == arg:
            zeilen = fertig[1]
            st.plotly_chart(build_schlange_kette(zeilen), width="stretch", key="chart_kette")
            st.dataframe(pd.DataFrame([{"Regel": z["regel"], "Erfolg exakt (%)": round(100 * z["kette"], 2), "Erfolg Simulation (%)": round(100 * z["simulation"], 2),
                                        "Standardfehler (Prozentpunkte)": round(100 * z["se"], 2), "Versuche je Anfrage exakt": round(z["versuche_kette"], 3),
                                        "Zustände": z["zustaende"]} for z in zeilen]), hide_index=True, width="stretch")
            st.caption(f"Rechenzeit {de(fertig[2])} s. Simulation: 8 Zufalls-Seeds, Horizont 10 000 s, Standardfehler des Mittels über die Seeds; Abschneidefehler der Kette "
                       f"(Wahrscheinlichkeit am Rand) höchstens {max(z['grenze'] for z in zeilen):.0e}.")
    with tab_grenzen:
        st.markdown("**Modell und Annahmen**")
        st.markdown(T.MODELL)
        st.markdown("**Grenzen**")
        st.markdown(T.GRENZEN)
        st.markdown("**Quellen**")
        st.markdown(T.QUELLEN)

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/wiederholsturm-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind die Zahl der Server, die Last, das Zeitlimit, die Zahl der Wiederholungen und die Stärke des Ansturms. Gesucht ist, ob sich der Dienst nach dem Ansturm erholt und wie lange der Ansturm dauern darf, bevor die Wartezeit das Zeitlimit erreicht.

| Symbol | Bedeutung |
|---|---|
| $c$ | Zahl der gleichen Server |
| $\lambda$ | Rate der Erstanfragen je Sekunde |
| $\rho$ | Last, $\rho = \lambda / c$ |
| $D$ | Zeitlimit in Sekunden |
| $r$ | Zahl der Wiederholungen |
| $f$ | Faktor des Ansturms |
| $\lambda_\mathrm{Spitze}$ | Rate der Erstanfragen während des Ansturms |
| $S^{*}$ | Ansturmdauer, ab der die Wartezeit das Zeitlimit erreicht (Näherung) |
| $S$, $R$ | Bearbeitungszeit eines Versuchs, Restzeit bis zum Zeitlimit |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/wiederholsturm-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(T.FORMELN_EINLEITUNG)
    st.latex(T.FORMEL_SPITZE)
    st.latex(T.FORMEL_VERSORGUNG)
    st.latex(T.FORMEL_SSTERN)
    st.latex(T.FORMEL_ERFOLG_EXP)
    st.markdown(T.FORMELN_ERKLAERUNG)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zum Thema: [IT-Systeme und Rechenzentren](https://sebastianhanisch.net/it-systeme-rechenzentren-optimierung.html)."
)
