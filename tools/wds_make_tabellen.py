"""Erzeugt die vier gefrorenen Messtabellen der Demo (JSON im Ordner der Demo) und prüft sie.

    python tools/wds_make_tabellen.py voraussetzung|karte|kunde|regeln|alle        # rechnen und schreiben (Minuten, höchstens 2 Arbeiter)
    python tools/wds_make_tabellen.py voraussetzung|karte|kunde|regeln|alle --check   # Stichprobe neu rechnen und mit der gespeicherten vergleichen

Jede Tabelle trägt ihre Metadaten (Konstanten, Zufalls-Seeds, Laufzeit, Versionen) und eine kleine Stichprobe, die `--check` in Sekunden neu rechnet.
In App und README heißen die Tabellen „vorgerechnet“. Das Rechnen dauert wegen der vielen Läufe Minuten bis zehn Minuten."""

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ORDNER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ORDNER))

import wds_messung as M  # noqa: E402
from wds_engine import Params  # noqa: E402

VERSION = 1
DATEIEN = {"voraussetzung": "wds_tab_voraussetzung.json", "karte": "wds_tab_karte.json", "kunde": "wds_tab_kunde.json", "regeln": "wds_tab_regeln.json"}


def stichprobe(name: str) -> dict:
    """Wenige, schnelle Läufe je Tabelle, deren Werte `--check` vergleicht (seriell, ein Prozess)."""
    if name == "voraussetzung":
        p = Params(aufgeben="alles")
        return {"grundfall_C_5": M.viele(None, [p, p.mit(aufgeben="bis_beginn"), p.mit(aufgeben="wartende")], M.SEEDS_GRUNDFALL[:5])}
    if name == "karte":
        return {"zeile": M.viele(None, [Params(mult=2.0, spike_len=S) for S in (20.0, 60.0)], M.SEEDS_DOSIS[:5])}
    if name == "kunde":
        return {"zeile": M.viele(None, [M.kunde_params(1.2, 10.0, r=0), M.kunde_params(1.2, 10.0, K=50)], M.SEEDS_KUNDE_BEWERTEN[:3])}
    if name == "regeln":
        return {"zeile": M.viele(None, [Params(), Params(order="lifo"), Params(drop=7.0)], M.SEEDS_GRUNDFALL_REGELN[:5])}
    raise ValueError(name)


def erzeuge(name: str, pool) -> dict:
    t0 = time.time()
    if name == "voraussetzung":
        inhalt = M.messe_voraussetzung(pool)
    elif name == "karte":
        inhalt = dict(karten=M.messe_karte(pool), dosis=M.messe_dosis(pool), versorgung=M.messe_versorgung(pool),
                      streuung=M.messe_streuung(pool), ohne_ansturm=M.messe_ohne_ansturm(pool))
    elif name == "kunde":
        gew = M.abstimmen_kunde(pool)
        inhalt = dict(gewaehlt=gew, bewertet=M.bewerten_kunde(pool, gew))
    elif name == "regeln":
        inhalt = dict(grundfall=M.messe_grundfall_regeln(pool), raster_a=M.messe_raster(pool, 0.01, M.RASTER_REGELN_A),
                      raster_b=M.messe_raster(pool, 3.0, M.RASTER_REGELN_B), geduld=M.messe_geduld(pool), falsch=M.messe_falsch(pool),
                      normal=M.messe_normalbetrieb(pool), gesamtgeduld=M.messe_gesamtgeduld(pool))
    else:
        raise ValueError(name)
    meta = dict(version=VERSION, tabelle=name, laufzeit_s=round(time.time() - t0), python=sys.version.split()[0], numpy=np.__version__,
                zufall="numpy default_rng(SeedSequence([Zufalls-Seed, Zweck]))")
    return dict(meta=meta, stichprobe=stichprobe(name), **inhalt)


def vergleiche(a, b, pfad="") -> list[str]:
    """Abweichungen zweier geschachtelter Strukturen (Zahlen mit relativer Toleranz 1e-9)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in a for x in vergleiche(a[k], b.get(k), f"{pfad}/{k}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in vergleiche(u, v, f"{pfad}[{i}]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b)) else [f"{pfad}: {a} != {b}"]
    return [] if a == b else [f"{pfad}: {a!r} != {b!r}"]


def pruefen(name: str) -> bool:
    datei = ORDNER / DATEIEN[name]
    if not datei.is_file():
        print(f"{name}: {datei.name} fehlt")
        return False
    gespeichert = json.loads(datei.read_text(encoding="utf-8"))
    if gespeichert["meta"]["version"] != VERSION:
        print(f"{name}: Version {gespeichert['meta']['version']} statt {VERSION}")
        return False
    abw = vergleiche(gespeichert["stichprobe"], json.loads(json.dumps(stichprobe(name))))
    print(f"{name}: Stichprobe {'stimmt' if not abw else 'weicht ab'} ({datei.name})")
    for z in abw:
        print("   ", z)
    return not abw


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tabelle", choices=[*DATEIEN, "alle"])
    ap.add_argument("--check", action="store_true", help="Stichprobe neu rechnen und mit der gespeicherten vergleichen")
    ap.add_argument("--workers", type=int, default=2, help="Arbeiter (höchstens 2)")
    a = ap.parse_args(argv)
    namen = list(DATEIEN) if a.tabelle == "alle" else [a.tabelle]
    if a.check:
        return 0 if all([pruefen(n) for n in namen]) else 1
    with Pool(min(2, max(1, a.workers))) as pool:
        for n in namen:
            t0 = time.time()
            daten = erzeuge(n, pool)
            (ORDNER / DATEIEN[n]).write_text(json.dumps(daten, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
            print(f"{n}: {DATEIEN[n]} geschrieben ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
