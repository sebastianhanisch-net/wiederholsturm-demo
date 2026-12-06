"""Worst-Case am Regler-Maximum (DEMO-PLAYBOOK §1c): Die größte Einstellung rechnet durch, ohne Fehler und reproduzierbar. Kein Zeitwert als Assertion (Last der Maschine),
nur eine großzügige Obergrenze, die einen Rückfall auf eine quadratische Schleife erkennt."""

import time

import wds_constants as C
import wds_evaluation as E

MAX = E.Settings(c=max(C.C_OPTIONEN), last=C.LAST_MAX, D=max(C.D_OPTIONEN), dauer=C.DAUER_MAX, faktor=C.FAKTOR_MAX, r=C.R_MAX, K="1.0", reserve="3",
                 geduld="exp", service="hyper", budget="anfrage_0.1", G=10.0)


def test_regler_maximum_rechnet_durch_und_ist_reproduzierbar():
    p = E.zu_params(MAX)
    t0 = time.perf_counter()
    a = E.rechne(p, 1, restzeit=True)
    dauer = time.perf_counter() - t0
    b = E.rechne(p, 1, restzeit=True)
    assert a.verloren == b.verloren and a.erholt == b.erholt
    assert dauer < 60.0, dauer                                           # Obergrenze, keine Messung (gemessen: unter 2 s je Lauf)


def test_regler_maximum_ohne_regeln_und_ohne_wiederholungen():
    for q in (E.zu_params(MAX).mit(r=0), E.ohne_server_regeln(E.zu_params(MAX))):
        assert 0.0 <= E.rechne(q, 2).anteil <= 1.0


def test_maximum_mit_drei_wiederholungen_ist_die_groesste_zahl_der_ereignisse():
    import wds_zufall as Z
    z = Z.ziehe(E.zu_params(MAX), 1)
    assert 20000 < len(z.ankuenfte) < 150000
