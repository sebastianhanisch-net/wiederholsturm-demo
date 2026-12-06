"""Die vier vorgerechneten Messtabellen: Stichprobe neu rechnen und mit der gespeicherten vergleichen (`tools/wds_make_tabellen.py --check`), Aufbau der Dateien."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import wds_make_tabellen as MT  # noqa: E402


@pytest.mark.parametrize("name", list(MT.DATEIEN))
def test_stichprobe_der_tabelle_rechnet_sich_gleich_neu(name, capsys):
    assert MT.pruefen(name), capsys.readouterr().out


@pytest.mark.parametrize("name", list(MT.DATEIEN))
def test_tabelle_hat_metadaten_und_stichprobe(name):
    daten = json.loads((ROOT / MT.DATEIEN[name]).read_text(encoding="utf-8"))
    assert daten["meta"]["tabelle"] == name and daten["meta"]["version"] == MT.VERSION and daten["meta"]["laufzeit_s"] > 0
    assert "default_rng" in daten["meta"]["zufall"] and daten["stichprobe"]


def test_abweichung_in_der_stichprobe_wird_erkannt():
    a = {"x": [{"erholt": 5, "anteil": 0.5}]}
    assert not MT.vergleiche(a, json.loads(json.dumps(a)))
    assert MT.vergleiche(a, {"x": [{"erholt": 4, "anteil": 0.5}]})
    assert MT.vergleiche(a, {"x": [{"erholt": 5, "anteil": 0.5000001}]})


def test_vergleiche_toleriert_nur_rundungsfehler():
    assert not MT.vergleiche({"a": 1.0}, {"a": 1.0 + 1e-12})
