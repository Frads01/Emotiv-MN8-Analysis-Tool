"""
Test di riferimento per ``modules/features/utils.py`` e per la classe
``Variations``.

Qui sta il cuore scientifico della pipeline: il calcolo delle statistiche di
baseline, la decisione se un'epoca ricade in un intervallo valido, e il calcolo
della variazione rispetto alla baseline nelle tre modalita` previste.

Glossario minimo usato in questo file:

- **epoca**: una finestra di 4 secondi di segnale, descritta da un dizionario
  con ``start_timestamp_rel`` (istante di inizio in secondi dall'avvio della
  registrazione) e i valori di potenza per banda e canale.
- **marker / info**: un intervallo ``{'tmin': ..., 'tmax': ...}`` in secondi che
  delimita un blocco sperimentale, per esempio uno Stroop.
- **variazione**: di quanto una metrica si discosta dal proprio valore di
  baseline, in percentuale, in decibel oppure in deviazioni standard.
"""

import numpy as np
import pytest

from modules import CONSTANTS as cst
from modules.features.utils import STAT_KEYS, _get_stats, is_epoch_in_valid_infos
from modules.features.variations import Variations


# ---------------------------------------------------------------------------
# _get_stats: statistiche descrittive su una lista di valori
# ---------------------------------------------------------------------------

def test_get_stats_known_values():
    s = _get_stats([1.0, 2.0, 3.0])
    assert s["mean"] == pytest.approx(2.0)
    assert s["median"] == pytest.approx(2.0)
    assert s["std"] == pytest.approx(np.sqrt(2.0 / 3.0))   # ddof=0, popolazione
    assert s["mad"] == pytest.approx(1.0)
    assert s["mad_scaled"] == pytest.approx(1.4826)
    assert s["q25"] == pytest.approx(1.5)
    assert s["q75"] == pytest.approx(2.5)
    assert s["iqr"] == pytest.approx(1.0)
    assert s["min_val"] == pytest.approx(1.0)
    assert s["max_val"] == pytest.approx(3.0)


def test_get_stats_drops_none_and_nan():
    s = _get_stats([1.0, None, np.nan, 3.0])
    assert s["mean"] == pytest.approx(2.0)
    assert s["min_val"] == pytest.approx(1.0)
    assert s["max_val"] == pytest.approx(3.0)


def test_get_stats_a_single_value_has_zero_spread():
    s = _get_stats([5.0])
    assert s["mean"] == pytest.approx(5.0)
    assert s["std"] == 0.0
    assert s["mad"] == 0.0
    assert s["iqr"] == 0.0


def test_get_stats_mad_scaled_is_mad_times_the_conversion_factor():
    """Il fattore 1.4826 rende la MAD confrontabile con una deviazione standard."""
    s = _get_stats([1.0, 2.0, 3.0, 4.0, 100.0])
    assert s["mad_scaled"] == pytest.approx(s["mad"] * 1.4826)


def test_get_stats_mad_resists_an_outlier_while_std_does_not():
    """Motivo per cui la pipeline usa mediana e IQR invece di media e std."""
    without_outlier = _get_stats([10.0, 11.0, 12.0, 13.0])
    with_outlier = _get_stats([10.0, 11.0, 12.0, 13.0, 10000.0])
    assert with_outlier["std"] > without_outlier["std"] * 100
    assert with_outlier["mad"] == pytest.approx(without_outlier["mad"], rel=1.0)


@pytest.mark.parametrize("data", [[], [None], [np.nan], [None, np.nan]])
def test_get_stats_without_valid_data_returns_all_nan(data):
    s = _get_stats(data)
    assert all(np.isnan(v) for v in s.values())


@pytest.mark.parametrize("data", [[], [None, np.nan], [5.0], [1.0, 2.0, 3.0]])
def test_get_stats_always_returns_the_same_keys(data):
    """Il dizionario ha la stessa forma con o senza dati validi.

    Prima i due rami di uscita erano asimmetrici: quello normale aveva 11
    chiavi, quello senza dati validi 10, perche` mancava ``slope``. Un
    chiamante che leggesse ``stats['slope']`` su una serie vuota otteneva un
    KeyError. ``slope`` e` stata rimossa del tutto, quindi i rami coincidono.
    """
    assert tuple(_get_stats(data).keys()) == STAT_KEYS
    assert len(STAT_KEYS) == 10


def test_get_stats_no_longer_computes_the_slope():
    """``slope`` e` stata rimossa: era calcolata con ``np.polyfit`` a ogni
    chiamata, per ogni banda, canale, task e soggetto, e non veniva letta da
    nessuna parte nel progetto."""
    assert "slope" not in _get_stats([1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# is_epoch_in_valid_infos: l'epoca si sovrappone a un intervallo valido?
# ---------------------------------------------------------------------------

@pytest.fixture
def epoch_sec(monkeypatch):
    """Fissa la durata dell'epoca a 4 s, per non dipendere da CONSTANTS."""
    monkeypatch.setattr(cst, "EPOCH_SEC", 4.0, raising=False)
    return 4.0


def test_epoch_valid_if_valid_infos_is_none(epoch_sec):
    """Nessun filtro richiesto: tutte le epoche passano."""
    assert is_epoch_in_valid_infos({"start_timestamp_rel": 999.0}, None) is True


def test_epoch_inside_the_interval(epoch_sec):
    # epoca 10.0 -> 14.0, intervallo 8.0 -> 20.0
    assert is_epoch_in_valid_infos(
        {"start_timestamp_rel": 10.0}, [{"tmin": 8.0, "tmax": 20.0}]) is True


def test_epoch_straddling_the_start_counts_as_valid(epoch_sec):
    """Basta una sovrapposizione parziale: l'epoca 10->14 tocca l'intervallo 12->20."""
    assert is_epoch_in_valid_infos(
        {"start_timestamp_rel": 10.0}, [{"tmin": 12.0, "tmax": 20.0}]) is True


def test_epoch_entirely_outside(epoch_sec):
    assert is_epoch_in_valid_infos(
        {"start_timestamp_rel": 10.0}, [{"tmin": 30.0, "tmax": 40.0}]) is False


def test_epoch_ending_exactly_at_the_interval_start(epoch_sec):
    """Confine: l'epoca 10->14 e l'intervallo 14->20 non si sovrappongono."""
    assert is_epoch_in_valid_infos(
        {"start_timestamp_rel": 10.0}, [{"tmin": 14.0, "tmax": 20.0}]) is False


def test_epoch_valid_if_at_least_one_interval_matches(epoch_sec):
    infos = [{"tmin": 0.0, "tmax": 5.0}, {"tmin": 30.0, "tmax": 40.0}]
    assert is_epoch_in_valid_infos({"start_timestamp_rel": 32.0}, infos) is True


@pytest.mark.parametrize("epoch", [
    {},                                  # nessun istante di inizio
    {"start_timestamp_rel": None},
    {"start_timestamp_rel": float("nan")},
])
def test_epoch_without_a_valid_start_instant_is_dropped(epoch_sec, epoch):
    assert is_epoch_in_valid_infos(epoch, [{"tmin": 0.0, "tmax": 100.0}]) is False


def test_intervals_without_bounds_are_ignored(epoch_sec):
    infos = [{"tmin": None, "tmax": 100.0}, {"tmin": 0.0, "tmax": None}]
    assert is_epoch_in_valid_infos({"start_timestamp_rel": 10.0}, infos) is False


def test_uses_tmin_when_start_timestamp_rel_is_missing(epoch_sec):
    assert is_epoch_in_valid_infos(
        {"tmin": 10.0, "tmax": 14.0}, [{"tmin": 8.0, "tmax": 20.0}]) is True


# ---------------------------------------------------------------------------
# Variations.calculate_variation: le tre modalita` di calcolo
# ---------------------------------------------------------------------------

def test_percent_variation_is_the_default_when_both_flags_are_false():
    v = Variations.calculate_variation(
        baseline_m=10.0, current_value=12.0,
        get_log_variation=False, get_std_variation=False)
    assert v == pytest.approx(20.0)      # +20% rispetto alla baseline


def test_negative_percent_variation():
    v = Variations.calculate_variation(
        baseline_m=10.0, current_value=5.0,
        get_log_variation=False, get_std_variation=False)
    assert v == pytest.approx(-50.0)


def test_percent_variation_with_a_zero_baseline_returns_the_raw_value():
    """Divisione per zero evitata: si restituisce il valore corrente cosi` com'e`."""
    v = Variations.calculate_variation(
        baseline_m=0.0, current_value=7.0,
        get_log_variation=False, get_std_variation=False)
    assert v == pytest.approx(7.0)


def test_logarithmic_variation_in_decibels():
    """Raddoppiare la potenza vale circa +3 dB."""
    v = Variations.calculate_variation(
        baseline_m=1.0, current_value=2.0,
        get_log_variation=True, get_std_variation=False)
    assert v == pytest.approx(10 * np.log10(2.0))
    assert v == pytest.approx(3.0103, abs=1e-3)


def test_logarithmic_variation_of_an_identical_value_is_zero_db():
    v = Variations.calculate_variation(
        baseline_m=5.0, current_value=5.0,
        get_log_variation=True, get_std_variation=False)
    assert v == pytest.approx(0.0)


@pytest.mark.parametrize("baseline_m, current_value, expected", [
    (1.0, 0.0, -1.0),      # valore corrente non positivo
    (1.0, -2.0, -3.0),
    (0.0, 2.0, 2.0),       # baseline non positiva
    (-1.0, 2.0, 3.0),
])
def test_logarithmic_variation_falls_back_to_the_difference_if_not_positive(
        baseline_m, current_value, expected):
    """Il logaritmo richiede valori strettamente positivi: altrimenti si usa
    la differenza semplice ``corrente - baseline``."""
    v = Variations.calculate_variation(
        baseline_m=baseline_m, current_value=current_value,
        get_log_variation=True, get_std_variation=False)
    assert v == pytest.approx(expected)


def test_standardized_variation_in_deviations():
    v = Variations.calculate_variation(
        baseline_m=10.0, current_value=13.0, baseline_s=1.5,
        get_log_variation=False, get_std_variation=True)
    assert v == pytest.approx(2.0)


@pytest.mark.parametrize("baseline_s", [None, 0.0, -1.0, float("nan"), float("inf")])
def test_standardized_variation_with_an_unusable_scale(baseline_s):
    """Scala assente o non positiva: viene sostituita da 1e-12, cioe` il
    rapporto diventa enorme invece di dare una divisione per zero."""
    v = Variations.calculate_variation(
        baseline_m=0.0, current_value=1.0, baseline_s=baseline_s,
        get_log_variation=False, get_std_variation=True)
    assert v == pytest.approx(1e12)


def test_log_and_std_together_raise_an_error():
    with pytest.raises(ValueError, match="both log and std"):
        Variations.calculate_variation(
            baseline_m=1.0, current_value=2.0,
            get_log_variation=True, get_std_variation=True)


def test_flags_left_at_none_read_the_configuration(monkeypatch):
    """Passando None, la modalita` viene letta da CONSTANTS."""
    monkeypatch.setattr(cst, "USE_LOG_FOR_VARIATION", False, raising=False)
    monkeypatch.setattr(cst, "USE_STD_FOR_VARIATION", False, raising=False)
    assert Variations.calculate_variation(baseline_m=10.0, current_value=12.0) == pytest.approx(20.0)

    monkeypatch.setattr(cst, "USE_LOG_FOR_VARIATION", True, raising=False)
    assert Variations.calculate_variation(
        baseline_m=1.0, current_value=2.0) == pytest.approx(10 * np.log10(2.0))
