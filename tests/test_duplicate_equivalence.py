"""
Contratti di equivalenza fra implementazioni duplicate.
=======================================================

L'audit ha trovato la stessa logica scritta due volte in moduli diversi. Il
refactoring unifichera` ogni coppia in un'unica funzione condivisa.

Questi test servono a dimostrare, **prima** dell'unificazione, che le due copie
si comportano davvero in modo identico, e a garantire **dopo** l'unificazione
che il comportamento scelto sia ancora quello. Se una coppia non fosse
equivalente, unirla cambierebbe i risultati: il test lo rende evidente adesso
invece che a valle.

Ogni test confronta le due copie sulla stessa batteria di ingressi, inclusi i
casi limite. Non verifica che il risultato sia "giusto": verifica che sia lo
stesso.
"""

import os

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook

from modules.features.utils import is_epoch_in_valid_infos as epoca_valida_features
from modules.metrics.utils import is_epoch_in_valid_infos as epoca_valida_metrics
from modules.plotter.comparison_plotter import ComparisonPlotter
from modules.plotter.data_loader import DataLoader, get_metric_components as componenti_data_loader
from modules.plotter.metrics_plotter import MetricPlotter, get_metric_components as componenti_metrics_plotter
from modules.validation.utils import _autofit_forms_sheet as autofit_utils
from modules.validation.xlsx_style import autofit_forms_sheet


# ---------------------------------------------------------------------------
# D-5: is_epoch_in_valid_infos, in features/utils.py e in metrics/utils.py
# ---------------------------------------------------------------------------

EPOCH_CASES = [
    ({"start_timestamp_rel": 10.0}, None),
    ({"start_timestamp_rel": 10.0}, []),
    ({"start_timestamp_rel": 10.0}, [{"tmin": 8.0, "tmax": 20.0}]),
    ({"start_timestamp_rel": 10.0}, [{"tmin": 12.0, "tmax": 20.0}]),
    ({"start_timestamp_rel": 10.0}, [{"tmin": 14.0, "tmax": 20.0}]),
    ({"start_timestamp_rel": 10.0}, [{"tmin": 30.0, "tmax": 40.0}]),
    ({"start_timestamp_rel": 10.0}, [{"tmin": None, "tmax": 20.0}]),
    ({"start_timestamp_rel": 10.0}, [{"tmin": 8.0, "tmax": None}]),
    ({"start_timestamp_rel": 10.0}, [{}]),
    ({"start_timestamp_rel": 32.0}, [{"tmin": 0.0, "tmax": 5.0}, {"tmin": 30.0, "tmax": 40.0}]),
    ({}, [{"tmin": 0.0, "tmax": 100.0}]),
    ({"start_timestamp_rel": None}, [{"tmin": 0.0, "tmax": 100.0}]),
    ({"start_timestamp_rel": float("nan")}, [{"tmin": 0.0, "tmax": 100.0}]),
    ({"tmin": 10.0, "tmax": 14.0}, [{"tmin": 8.0, "tmax": 20.0}]),
    ({"start_timestamp_rel": 10.0, "tmin": 2.0, "tmax": 6.0}, [{"tmin": 8.0, "tmax": 20.0}]),
    ({"start_timestamp_rel": 0.0}, [{"tmin": 0.0, "tmax": 4.0}]),
    ({"start_timestamp_rel": -5.0}, [{"tmin": 0.0, "tmax": 4.0}]),
]


@pytest.mark.parametrize("epoch, infos", EPOCH_CASES)
def test_both_copies_of_is_epoch_in_valid_infos_agree(epoch, infos):
    assert epoca_valida_features(dict(epoch), infos) == epoca_valida_metrics(dict(epoch), infos)


def test_both_copies_have_the_same_source_code():
    """Controllo diretto: i due corpi devono essere testualmente identici.

    Se qualcuno modifica una copia e non l'altra, questo test fallisce subito,
    prima che la divergenza arrivi nei risultati.
    """
    import inspect
    import textwrap
    a = textwrap.dedent(inspect.getsource(epoca_valida_features))
    b = textwrap.dedent(inspect.getsource(epoca_valida_metrics))
    assert a == b


# ---------------------------------------------------------------------------
# D-4: get_metric_components, in metrics_plotter.py e in plotter/data_loader.py
# ---------------------------------------------------------------------------

METRIC_CASES = [
    "ratio.tli.avg", "band.betah.avg", "ratio.ei.avg",
    "band.theta.T7", "band.alpha.T8",
    "tli.avg", "tli", "", "   ratio.tli.avg   ",
    "a.b.c.d.e", 123, None,
]


@pytest.mark.parametrize("metric", METRIC_CASES)
def test_both_copies_of_get_metric_components_agree(metric):
    assert componenti_metrics_plotter(metric) == componenti_data_loader(metric)


@pytest.mark.parametrize("metric, expected", [
    ("ratio.tli.avg", ("ratio.tli", "avg", ["T7", "T8"])),
    ("band.betah.avg", ("band.betah", "avg", ["T7", "T8"])),
    ("band.theta.T7", ("band.theta", "T7", ["T7", "T8"])),
    ("tli.avg", ("tli.avg", "avg", ["T7", "T8"])),   # meno di 3 campi: default
    ("tli", ("tli", "avg", ["T7", "T8"])),
])
def test_get_metric_components_splits_base_and_channel(metric, expected):
    """Con almeno tre campi l'ultimo e` il canale; altrimenti il canale e` 'avg'."""
    assert componenti_metrics_plotter(metric) == expected


# ---------------------------------------------------------------------------
# D-2: _resolve_results_session_dir, in ComparisonPlotter e in DataLoader
# ---------------------------------------------------------------------------

PATH_CASES = [
    None,
    "",
    os.path.join("RECORDS", "Sub123"),
    os.path.join("records", "Sub123"),
    os.path.join("ReCoRdS", "Sub123"),
    os.path.join("x", "RECORDS", "Sub123", "y"),
    os.path.join("RESULTS", "Sub123"),
    os.path.join("niente", "da", "sostituire"),
    "RECORDS",
    os.sep + os.path.join("abs", "RECORDS", "Sub1"),
    os.path.join("RECORDS", "RECORDS", "Sub1"),   # solo la prima occorrenza
]


@pytest.mark.parametrize("path", PATH_CASES)
def test_both_copies_of_resolve_results_session_dir_agree(path):
    assert (ComparisonPlotter._resolve_results_session_dir(path)
            == DataLoader._resolve_results_session_dir(path))


def test_resolve_results_session_dir_swaps_records_for_results():
    inside = os.path.join("x", "RECORDS", "Sub123")
    result = os.path.join("x", "RESULTS", "Sub123")
    assert ComparisonPlotter._resolve_results_session_dir(inside) == result


def test_resolve_results_session_dir_replaces_only_the_first_match():
    inside = os.path.join("RECORDS", "RECORDS", "Sub1")
    expected = os.path.join("RESULTS", "RECORDS", "Sub1")
    assert ComparisonPlotter._resolve_results_session_dir(inside) == expected


def test_resolve_results_session_dir_without_records_returns_the_original():
    inside = os.path.join("niente", "da", "sostituire")
    assert ComparisonPlotter._resolve_results_session_dir(inside) == inside


@pytest.mark.parametrize("empty", [None, ""])
def test_resolve_results_session_dir_empty_input_passes_through(empty):
    assert ComparisonPlotter._resolve_results_session_dir(empty) == empty


# ---------------------------------------------------------------------------
# D-3: _task_result_candidates, in ComparisonPlotter e in DataLoader
# ---------------------------------------------------------------------------

TASK_CASES = [
    "stroop", "sart", "arithmetic",
    "nextmind_calibration", "NextMind Calibration",
    "vise_challenge", "visechallenge_1", "ViseChallenge",
    "nextmind", "baseline", "full_record", "",
]


@pytest.mark.parametrize("task", TASK_CASES)
def test_both_copies_of_task_result_candidates_agree(task):
    assert (ComparisonPlotter._task_result_candidates(task)
            == DataLoader._task_result_candidates(task))


# Le due _normalize_task_name NON sono equivalenti e non vanno unite.
# Il test che c'era prima qui affermava il contrario, ma passava solo perche`
# i 12 nomi di task scelti erano fra quelli su cui le due versioni concordano.
# I due test seguenti lo sostituiscono: il primo fissa i casi su cui
# concordano, il secondo documenta le divergenze.

NAMES_BOTH_AGREE_ON = [
    "stroop", "sart", "arithmetic", "0_baseline", "1_stroop",
    "nextmind_calibration", "NextMind Calibration", "vise_challenge",
    "visechallenge_1", "ViseChallenge", "nextmind", "5_nextmind_vise_1",
    "full_record", "baseline", "", "SART 2", "task 3",
]

#: (ingresso, risultato di ComparisonPlotter, risultato di DataLoader)
DIVERGENCES = [
    # ComparisonPlotter riconosce 'calibration' e 'calibrazione' da soli,
    # DataLoader pretende che compaia anche 'nextmind'.
    ("calibration", "nextmind_calibration", "calibration"),
    ("calibrazione", "nextmind_calibration", "calibrazione"),
    # ComparisonPlotter riconosce 'vise' da solo, DataLoader pretende
    # 'nextmind' oppure 'challenge'.
    ("vise", "vise_challenge", "vise"),
    # ComparisonPlotter ha tre regole in piu`: stroop, sart, arith.
    ("Arith", "arithmetic", "arith"),
    ("arith_test", "arithmetic", "arith_test"),
    # Trattamento diverso dei caratteri non alfanumerici: una usa
    # str.isalnum() carattere per carattere, l'altra re.sub(r"[^a-z0-9]+").
    ("a--b", "a__b", "a_b"),
    ("prova \u00e0\u00e8\u00ec", "prova_\u00e0\u00e8\u00ec", "prova"),
]


@pytest.mark.parametrize("task", NAMES_BOTH_AGREE_ON)
def test_both_normalize_task_name_agree_on_the_real_names(task):
    """Sui nomi di task che esistono davvero in RECORDS le due concordano.

    E` la ragione per cui la divergenza non ha mai dato problemi finora.
    """
    assert (ComparisonPlotter._normalize_task_name(task)
            == DataLoader._normalize_task_name(task))


@pytest.mark.parametrize("given, expected_comparison, expected_dataloader", DIVERGENCES)
def test_both_normalize_task_name_diverge_and_must_NOT_be_merged(
        given, expected_comparison, expected_dataloader):
    """Le sette divergenze note, registrate di proposito.

    Unificare le due funzioni cambierebbe quali file vengono cercati per quali
    task, cioe` cambierebbe i risultati dell'analisi. Prima serve decidere
    quale delle due regole e` quella corretta.

    Questo test NON dice che la situazione attuale sia giusta: serve a far
    fallire la suite se qualcuno le unisce senza una decisione esplicita.
    """
    assert ComparisonPlotter._normalize_task_name(given) == expected_comparison
    assert DataLoader._normalize_task_name(given) == expected_dataloader
    assert expected_comparison != expected_dataloader


def test_task_result_candidates_has_no_duplicates():
    """Quando nome grezzo e nome normalizzato coincidono resta un solo candidato."""
    candidates = ComparisonPlotter._task_result_candidates("stroop")
    assert len(candidates) == len(set(candidates))


def test_task_result_candidates_adds_the_calibration_file():
    candidates = ComparisonPlotter._task_result_candidates("nextmind_calibration")
    assert "nextmind_calibration_results.csv" in candidates


# ---------------------------------------------------------------------------
# D-1: _confidence_color, _result_kind, _numeric_time
#      in ComparisonPlotter e in MetricPlotter
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [
    0.0, 0.5, 1.0, 0.99, -1.0, 2.0, "0.5", "non un numero",
    None, np.nan, np.inf,
])
def test_both_copies_of_confidence_color_agree(value):
    assert (ComparisonPlotter._confidence_color(value)
            == MetricPlotter._confidence_color(value))


def test_confidence_color_interpolates_between_red_and_green():
    assert ComparisonPlotter._confidence_color(0.0) == (1.0, 0.0, 0.0)
    assert ComparisonPlotter._confidence_color(1.0) == (0.0, 0.7, 0.0)
    middle = ComparisonPlotter._confidence_color(0.5)
    assert middle == pytest.approx((0.5, 0.35, 0.0))


@pytest.mark.parametrize("value", [-5.0, 10.0, np.nan, "testo", None])
def test_confidence_color_clamps_and_handles_non_numbers(value):
    color = ComparisonPlotter._confidence_color(value)
    assert all(0.0 <= c <= 1.0 for c in color)


RESULT_COLUMNS = [
    ["maxConfidence", "trialTime"],
    ["maxConfidenceTime"],
    ["completionStatus", "wrong_selections"],
    ["MAXCONFIDENCE"],                      # il confronto ignora le maiuscole
    ["response_time", "errors"],
    [],
    ["completionStatus", "maxConfidence"],  # la calibrazione ha precedenza
]


@pytest.mark.parametrize("columns", RESULT_COLUMNS)
def test_both_copies_of_result_kind_agree(columns):
    df = pd.DataFrame(columns=columns)
    assert ComparisonPlotter._result_kind(df) == MetricPlotter._result_kind(df)


@pytest.mark.parametrize("columns, expected", [
    (["maxConfidence"], "nextmind_calibration"),
    (["maxConfidenceTime"], "nextmind_calibration"),
    (["completionStatus"], "nextmind"),
    (["response_time"], "standard"),
    ([], "standard"),
    (["completionStatus", "maxConfidence"], "nextmind_calibration"),
])
def test_result_kind_classifies_the_result_file_type(columns, expected):
    assert ComparisonPlotter._result_kind(pd.DataFrame(columns=columns)) == expected


NUMERIC_TIME_CASES = [
    ({"t": 1.5}, "t", None),
    ({"t": "2.5"}, "t", None),
    ({"t": "testo"}, "t", None),
    ({"t": None}, "t", None),
    ({"t": np.nan, "alt": 7.0}, "t", "alt"),
    ({"t": "testo", "alt": 7.0}, "t", "alt"),
    ({"t": "testo", "alt": "anche questo"}, "t", "alt"),
    ({}, "assente", None),
    ({}, "assente", "pure_assente"),
]


@pytest.mark.parametrize("row, column, fallback", NUMERIC_TIME_CASES)
def test_both_copies_of_numeric_time_agree(row, column, fallback):
    a = ComparisonPlotter._numeric_time(row, column, fallback)
    b = MetricPlotter._numeric_time(row, column, fallback)
    if isinstance(a, float) and np.isnan(a):
        assert isinstance(b, float) and np.isnan(b)
    else:
        assert a == b


def test_numeric_time_uses_the_fallback_when_the_value_is_not_numeric():
    assert ComparisonPlotter._numeric_time({"t": "testo", "alt": 7.0}, "t", "alt") == 7.0


def test_numeric_time_without_a_fallback_returns_nan():
    assert np.isnan(ComparisonPlotter._numeric_time({"t": "testo"}, "t", None))


# ---------------------------------------------------------------------------
# D-8: _autofit_forms_sheet, in questionnaire_summary.py e in validation/utils.py
# ---------------------------------------------------------------------------

def _sample_sheet():
    wb = Workbook()
    ws = wb.active
    ws["A1"] = "ID Tester"
    ws["A2"] = "Sub123__114831_26ott09"
    ws["B1"] = "NASA-TLX"
    ws["B2"] = 42
    ws["C1"] = None
    return wb, ws


def test_both_copies_of_autofit_forms_sheet_give_the_same_widths():
    """Le due copie sono state unite in xlsx_style.autofit_forms_sheet.

    Il test resta valido: verifica che il nome vecchio, ri-esportato da
    validation/utils.py, e quello nuovo diano lo stesso risultato. Serve a
    garantire che la ri-esportazione non si rompa.
    """
    wb_a, ws_a = _sample_sheet()
    wb_b, ws_b = _sample_sheet()
    autofit_forms_sheet(ws_a)
    autofit_utils(ws_b)
    for column in ("A", "B", "C"):
        assert (ws_a.column_dimensions[column].width
                == ws_b.column_dimensions[column].width), f"colonna {column}"


def test_autofit_forms_sheet_minimum_width_is_twelve():
    """Una colonna con testo corto non scende sotto 12 caratteri."""
    wb, ws = _sample_sheet()
    autofit_utils(ws)
    assert ws.column_dimensions["C"].width == 12


def test_autofit_forms_sheet_width_comes_from_the_longest_text():
    wb, ws = _sample_sheet()
    autofit_utils(ws)
    # "Sub123__114831_26ott09" sono 22 caratteri, piu` 4 di margine
    assert ws.column_dimensions["A"].width == len("Sub123__114831_26ott09") + 4
