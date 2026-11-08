"""
Regressione sui nomi di colonna realmente presenti in ``RESULTS/``.

La fixture ``fixtures/real_columns.txt`` contiene i 741 nomi di colonna
distinti trovati in tutti i CSV di tutti i soggetti, raccolti **prima** della
canonicalizzazione. Serve a verificare le funzioni di rinomina su dati veri e
non solo su esempi inventati.

Cosa viene verificato:

1. ogni nome e` idempotente sotto ciascuno dei tre prefissi possibili;
2. un nome gia` canonico non viene toccato;
3. i nomi a cinque campi di ``baseline_reference_norm.csv`` passano intatti;
4. i nomi Emotiv (``pm.*``) e di inferenza neurale (``tsc.*``) passano intatti;
5. nessun nome finisce con il prefisso raddoppiato.

Per rigenerare la fixture dopo una nuova esecuzione della pipeline, il comando
e` scritto in testa al file stesso.
"""

import re
from pathlib import Path

import pytest

from modules.metrics.utils import (
    STAT_SUFFIXES,
    _remap_output_column_name,
    _remap_stats_column_name,
)

FIXTURE = Path(__file__).parent / "fixtures" / "real_columns.txt"

#: Forma canonica: <prefisso>.<metrica>.<canale> con statistica opzionale.
CANONICAL = re.compile(r"^(band|ratio)\.[^.]+\.(T7|T8|avg)(\.[A-Za-z_0-9]+)?$")

#: Colonne che non descrivono una metrica EEG e non vanno rinominate.
NON_METRIC = frozenset({
    "epoch_idx", "start_timestamp", "start_timestamp_rel", "tmin", "tmax",
    "norm_type", "LABEL", "PREDICTION", "PROB_CLASS_0", "PROB_CLASS_1",
    "start", "end", "timestamp", "timestamp_rel", "window_idx",
})

SUFFIXES = tuple(f".{s}" for s in STAT_SUFFIXES)


def _real_column_names():
    if not FIXTURE.exists():
        pytest.skip(f"fixture assente: {FIXTURE}")
    return [r.strip() for r in FIXTURE.read_text(encoding="utf-8").splitlines()
            if r.strip() and not r.startswith("#")]


NAMES = _real_column_names() if FIXTURE.exists() else []


def _apply_remap(name, prefix):
    """Applica la stessa sequenza di ``save_data_to_file``."""
    result = _remap_output_column_name(name)
    if name.endswith(SUFFIXES):
        result = _remap_stats_column_name(result, prefix)
    return result


@pytest.mark.parametrize("prefix", ["band.", "ratio.", ""])
def test_every_real_name_is_idempotent(prefix):
    """Applicare la rinomina due volte deve dare lo stesso risultato di una.

    Su tutti i nomi veri, non su una selezione.
    """
    unstable = []
    for name in NAMES:
        first_pass = _apply_remap(name, prefix)
        twice = _apply_remap(first_pass, prefix)
        if twice != first_pass:
            unstable.append((name, first_pass, twice))
    assert not unstable, f"{len(unstable)} nomi instabili, primi tre: {unstable[:3]}"


@pytest.mark.parametrize("prefix", ["band.", "ratio.", ""])
def test_already_canonical_names_are_left_alone(prefix):
    canonical = [n for n in NAMES if CANONICAL.match(n)]
    assert canonical, "la fixture non contiene nomi canonici: controllare il file"
    changed = [(n, _apply_remap(n, prefix)) for n in canonical if _apply_remap(n, prefix) != n]
    assert not changed, f"{len(changed)} nomi canonici alterati: {changed[:3]}"


@pytest.mark.parametrize("prefix", ["band.", "ratio.", ""])
def test_the_prefix_is_never_doubled(prefix):
    doubled = [n for n in NAMES
             if _apply_remap(n, prefix).count("band.") + _apply_remap(n, prefix).count("ratio.") > 1]
    assert not doubled, f"prefisso raddoppiato su: {doubled[:5]}"


#: Forma canonica del riferimento di baseline, cinque campi:
#: <prefisso>.<metrica>.<canale>.<dimensione>.<baseline|baseline_norm>
CANONICAL_BASELINE = re.compile(
    r"^(band|ratio)\.[^.]+\.(T7|T8|avg)\.[^.]+\.(baseline|baseline_norm)$")


def test_baseline_reference_names_become_canonical():
    """``bp.load.theta.T7.baseline_norm`` -> ``band.theta.T7.load.baseline_norm``.

    La dimensione cognitiva (load, att, stress) passa dopo il canale, cosi` i
    primi tre campi restano la forma canonica. Non si puo` togliere: la stessa
    banda compare sotto piu` dimensioni con intervalli di normalizzazione
    diversi, quindi ``band.alpha.T7`` da solo sarebbe ambiguo.
    """
    five_field_names = [n for n in NAMES if ".baseline" in n]
    assert five_field_names, "la fixture non contiene colonne di baseline_reference"
    for name in five_field_names:
        result = _apply_remap(name, "")
        assert CANONICAL_BASELINE.match(result), f"{name} -> {result}"


@pytest.mark.parametrize("prefix", ["band.", "ratio.", ""])
def test_baseline_reference_names_are_idempotent(prefix):
    for name in [n for n in NAMES if ".baseline" in n]:
        first_pass = _apply_remap(name, prefix)
        assert _apply_remap(first_pass, prefix) == first_pass, name


@pytest.mark.parametrize("given, expected", [
    ("bp.load.theta.T7.baseline_norm", "band.theta.T7.load.baseline_norm"),
    ("bp.stress.betaH.avg.baseline", "band.betaH.avg.stress.baseline"),
    ("ratio.load.tli.avg.baseline_norm", "ratio.tli.avg.load.baseline_norm"),
    ("ratio.att.ei.T8.baseline", "ratio.ei.T8.att.baseline"),
    # gia` canonici: invariati
    ("band.theta.T7.load.baseline_norm", "band.theta.T7.load.baseline_norm"),
    ("ratio.tli.avg.load.baseline", "ratio.tli.avg.load.baseline"),
])
def test_explicit_baseline_reference_rename(given, expected):
    assert _remap_output_column_name(given) == expected


def test_the_cognitive_dimension_stays_distinguishable():
    """Due dimensioni sulla stessa banda non devono collassare sullo stesso nome."""
    a = _remap_output_column_name("bp.load.alpha.T7.baseline_norm")
    b = _remap_output_column_name("bp.stress.alpha.T7.baseline_norm")
    assert a != b
    assert a == "band.alpha.T7.load.baseline_norm"
    assert b == "band.alpha.T7.stress.baseline_norm"


@pytest.mark.parametrize("root", ["pm.", "tsc."])
def test_emotiv_and_inference_names_pass_through_untouched(root):
    """``pm.attention.raw`` e ``tsc.stew.scaled`` hanno tre campi come una
    metrica, ma il terzo non e` una statistica di ``STAT_SUFFIXES``, quindi
    nessuna regola scatta."""
    names = [n for n in NAMES if n.startswith(root)]
    assert names, f"la fixture non contiene colonne {root}*"
    for name in names:
        assert _remap_output_column_name(name) == name, name


def test_non_metric_columns_pass_through_untouched():
    present = [n for n in NAMES if n in NON_METRIC]
    assert present, "la fixture non contiene colonne di servizio"
    for name in present:
        for prefix in ("band.", "ratio.", ""):
            assert _apply_remap(name, prefix) == name, name


def test_the_fixture_holds_the_wrong_forms_the_refactoring_fixes():
    """Controllo di sanita` sulla fixture.

    Deve contenere le due forme non canoniche che esistevano nei file prima del
    refactoring, altrimenti i test sopra non starebbero verificando niente:

    - ``T7.theta.mad``, statistiche grezze senza prefisso e col canale davanti;
    - ``ratio.T7.tli.mad``, statistiche di variazione col canale davanti.
    """
    assert any(re.match(r"^(T7|T8|avg)\.[^.]+\.(mad|min_val|max_val)$", n) for n in NAMES)
    assert any(re.match(r"^(band|ratio|bp)\.(T7|T8|avg)\.[^.]+\.", n) for n in NAMES)


def test_the_wrong_forms_become_canonical():
    wrong_forms = [n for n in NAMES if re.match(r"^(band|ratio|bp)\.(T7|T8|avg)\.[^.]+\.", n)]
    for name in wrong_forms:
        result = _apply_remap(name, "")
        if name.endswith(SUFFIXES):
            assert CANONICAL.match(result), f"{name} -> {result}"
