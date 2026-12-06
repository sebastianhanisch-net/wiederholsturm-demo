"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben.
Achsentitel nennen die Einheit; Beschriftungen kategorialer Achsen sind Text."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import wds_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360, legend_y=-0.25):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=legend_y), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _ansturm_band(fig, p, **kw):
    """Grau hinterlegt: die Zeit des Ansturms."""
    if p.spike_len > 0:
        fig.add_vrect(x0=p.spike_start, x1=p.spike_end, fillcolor=C.COLOR_BAND, line_width=0, **kw)


def build_verlauf(p, reihen: dict, farben: dict):
    """Drei Felder untereinander über die Zeit: Erfolgsanteil, Wartende, Versuche je Anfrage. `reihen`: {Name: Ergebnis}. Grau: der Ansturm."""
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=("Anteil der Anfragen mit Antwort (je 10 s nach der Zeit der Erstankunft)", "Wartende am Server",
                                        "Versuche je Anfrage (Mittel je 10 s)"))
    for i, (name, e) in enumerate(reihen.items()):
        kw = dict(legendgroup=name, line=dict(color=farben[name], width=2))
        fig.add_trace(go.Scatter(x=e.t, y=100 * e.erfolg, name=name, showlegend=True, hovertemplate="t = %{x:.0f} s: %{y:.0f} %<extra>" + name + "</extra>", **kw), 1, 1)
        fig.add_trace(go.Scatter(x=e.schlange_t, y=e.schlange, name=name, showlegend=False, hovertemplate="t = %{x:.0f} s: %{y:.0f} Wartende<extra>" + name + "</extra>", **kw), 2, 1)
        fig.add_trace(go.Scatter(x=e.t, y=e.versuche, name=name, showlegend=False, hovertemplate="t = %{x:.0f} s: %{y:.2f} Versuche<extra>" + name + "</extra>", **kw), 3, 1)
    for row in (1, 2, 3):
        _ansturm_band(fig, p, row=row, col=1)
    fig.update_yaxes(title_text="%", range=[0, 102], row=1, col=1)
    fig.update_yaxes(title_text="Wartende", row=2, col=1, rangemode="tozero")
    fig.update_yaxes(title_text="Versuche", row=3, col=1, rangemode="tozero")
    fig.update_xaxes(title_text="Zeit t (s)", row=3, col=1)
    return _base(fig, height=620, legend_y=-0.12)


def build_vier(p, ergebnisse: dict, farben: dict):
    """E2: Erfolgsanteil über die Zeit für die vier Fassungen A bis D (links) und vergebliche Server-Zeit (rechts)."""
    fig = make_subplots(rows=1, cols=2, column_widths=[0.65, 0.35], subplot_titles=("Anteil der Anfragen mit Antwort (je 10 s)", "Vergebliche Server-Zeit"))
    for name, e in ergebnisse.items():
        fig.add_trace(go.Scatter(x=e.t, y=100 * e.erfolg, name=name, line=dict(color=farben[name], width=2),
                                 hovertemplate="t = %{x:.0f} s: %{y:.0f} %<extra>" + name + "</extra>"), 1, 1)
    _ansturm_band(fig, p, row=1, col=1)
    kurz = [n.split(":")[0] for n in ergebnisse]
    fig.add_trace(go.Bar(x=kurz, y=[100 * e.vergeblich for e in ergebnisse.values()], marker_color=[farben[n] for n in ergebnisse], showlegend=False,
                         hovertemplate="Fassung %{x}: %{y:.0f} % der Server-Zeit<extra></extra>"), 1, 2)
    fig.update_yaxes(title_text="%", range=[0, 102], row=1, col=1)
    fig.update_yaxes(title_text="% der Server-Zeit", range=[0, 100], row=1, col=2)
    fig.update_xaxes(title_text="Zeit t (s)", row=1, col=1)
    return _base(fig, height=380)


def build_balken(namen, werte, erholt, y_titel: str, referenz: float | None = None, referenz_name: str = ""):
    """Balken mit Wert je Einstellung: grün = in diesem Lauf erholt, rot = nicht erholt."""
    farben = [C.COLOR_GEWAEHLT if e else C.COLOR_NAIV for e in erholt]
    fig = go.Figure(go.Bar(x=list(namen), y=list(werte), marker_color=farben, customdata=["erholt" if e else "nicht erholt" for e in erholt],
                           hovertemplate="%{x}: %{y:,.0f} (%{customdata})<extra></extra>"))
    if referenz is not None:
        fig.add_hline(y=referenz, line_dash="dash", line_color=C.COLOR_OHNE, annotation_text=referenz_name, annotation_position="top left")
    fig.update_yaxes(title_text=y_titel, rangemode="tozero")
    fig.update_xaxes(type="category")
    return _base(fig, height=340)


def build_karte(karte: dict, marke: tuple | None):
    """Vorgerechnete Karte (Faktor mal Dauer des Ansturms): Anteil der erholten Läufe in %; Marke: die Einstellung."""
    z = 100.0 * np.array(karte["erholt"]) / karte["n"]
    fig = go.Figure(go.Heatmap(x=[f"{d:.0f}" for d in karte["dauern"]], y=[f"x{f:g}".replace(".", ",") for f in karte["faktoren"]], z=z, zmin=0, zmax=100,
                               colorscale=[[0, "#c0504d"], [0.5, "#f2e394"], [1, "#2F6B65"]], text=[[f"{v:.0f}" for v in row] for row in z], texttemplate="%{text}",
                               colorbar=dict(title="% erholt"), hovertemplate="Faktor %{y}, Dauer %{x} s: %{z:.0f} % der Läufe erholt<extra></extra>"))
    if marke is not None:
        fig.add_trace(go.Scatter(x=[marke[0]], y=[marke[1]], mode="markers", marker=dict(symbol="x", size=16, color="black"), name="Einstellung",
                                 hovertemplate="Einstellung<extra></extra>"))
    fig.update_xaxes(title_text="Dauer des Ansturms (s)", type="category")
    fig.update_yaxes(title_text="Ansturm (Faktor der Ankunftsrate)", type="category")
    return _base(fig, height=300)


def build_versorgung(zeilen: list, live: float):
    """Erholung gegen λ·(r + 1)/c: Punkte der Messung (10 Läufe je Lage), senkrechte Linie bei 1, Marke der Einstellung."""
    fig = go.Figure(go.Scatter(x=[z["lam_r_c"] for z in zeilen], y=[100 * z["erholt"] / z["n"] for z in zeilen], mode="markers",
                               marker=dict(size=12, color=[C.COLOR_GEWAEHLT if z["erholt"] == z["n"] else C.COLOR_NAIV for z in zeilen]), name="Messung",
                               hovertemplate="λ·(r + 1)/c = %{x:.2f}: %{y:.0f} % erholt<extra></extra>"))
    fig.add_vline(x=1.0, line_dash="dash", line_color=C.COLOR_GRAU, annotation_text="λ·(r + 1) = c", annotation_position="top left")
    fig.add_vline(x=live, line_color="black", annotation_text="Einstellung", annotation_position="bottom right")
    fig.update_xaxes(title_text="λ·(r + 1) / c", range=[0, max(1.6, live * 1.1)])
    fig.update_yaxes(title_text="erholte Läufe (%)", range=[-5, 105])
    return _base(fig, height=300)


def build_rest(nach_reserve: dict, farben: dict):
    """E6: Restzeit bis zum Zeitlimit beim Beginn der Bearbeitung (Beginne ab 200 s nach dem Ansturm), je Reserve ein Histogramm."""
    fig = go.Figure()
    for name, e in nach_reserve.items():
        if e.rest_werte is not None and len(e.rest_werte):
            fig.add_trace(go.Histogram(x=np.clip(e.rest_werte, -1.0, None), name=name, opacity=0.6, marker_color=farben[name], xbins=dict(start=-1, end=30, size=0.5),
                                       histnorm="percent", hovertemplate="Restzeit %{x} s: %{y:.1f} %<extra>" + name + "</extra>"))
    fig.add_vline(x=1.0, line_dash="dot", line_color=C.COLOR_GRAU, annotation_text="Bearbeitung dauert im Mittel 1 s", annotation_position="top right")
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Restzeit bis zum Zeitlimit beim Beginn (s)")
    fig.update_yaxes(title_text="Anteil der Beginne (%)")
    return _base(fig, height=340)


def build_schlange_kette(zeilen: list):
    """Exakte Kette gegen Simulation: Erfolgsanteil je Regel (Balken Kette, Punkte Simulation)."""
    namen = [z["regel"] for z in zeilen]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=namen, y=[100 * z["kette"] for z in zeilen], name="exakt (Markov-Kette)", marker_color=C.COLOR_OHNE))
    fig.add_trace(go.Scatter(x=namen, y=[100 * z["simulation"] for z in zeilen], name="Simulation", mode="markers", marker=dict(size=12, color=C.COLOR_SERVER, symbol="diamond")))
    fig.update_yaxes(title_text="Anteil der Anfragen mit Antwort (%)", range=[0, 100])
    fig.update_xaxes(type="category")
    return _base(fig, height=320)
