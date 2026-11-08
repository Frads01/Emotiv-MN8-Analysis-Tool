"""
Equivalenza della ``Bandpower`` rifattorizzata (2026-11-06) con la versione precedente.

Il refactoring calcola la PSD una sola volta per epoca (prima fino a tre volte),
legge ``GET_RELATIVE_POWER`` / ``GET_LOG_POWER`` al momento della chiamata e
permette di passare una PSD gia` calcolata su un blocco di epoche. I valori
devono restare identici bit per bit: il confronto usa ``==``, non una tolleranza.

``_old_*`` sono copie testuali dell'implementazione precedente, tenute qui solo
come riferimento.
"""
import itertools

import numpy as np
import pytest
from mne.time_frequency import psd_array_multitaper
from scipy.integrate import simpson
from scipy.signal import welch

from modules import CONSTANTS as cst
from modules.features.bandpowers import Bandpower

SFREQ = 128.0


def _old_compute(data_2d, sfreq, relative=False, log=False):
    if cst.PSD_ALGORITHM == "multitaper":
        psds, freqs = psd_array_multitaper(
            data_2d, sfreq=sfreq, fmin=cst.FREQ_RANGE[0], fmax=cst.FREQ_RANGE[1],
            bandwidth=1.0, adaptive=False, normalization="full", verbose=False, n_jobs=-1)
    else:
        freqs, psds = welch(data_2d, fs=sfreq, nperseg=cst.WELCH_NPERSEG, noverlap=cst.WELCH_NOVERLAP,
                            window=cst.WELCH_WINDOW, detrend=cst.WELCH_DETREND,
                            scaling=cst.WELCH_SCALING, axis=-1)
        keep = (freqs >= cst.FREQ_RANGE[0]) & (freqs <= cst.FREQ_RANGE[1])
        freqs, psds = freqs[keep], psds[..., keep]
    total_power = simpson(psds, x=freqs, axis=-1)
    result = {}
    for b_name in list(cst.BANDS.keys()):
        fmin, fmax = cst.BANDS[b_name]
        idx = (freqs >= fmin) & (freqs < fmax)
        bp = simpson(psds[:, idx], x=freqs[idx], axis=-1) * 1e12
        if relative:
            vals = bp / (total_power * 1e12)
        elif log:
            vals = np.log(bp + 1e-30)
        else:
            vals = bp
        result[b_name] = {ch: float(vals[i]) for i, ch in enumerate(cst.CHANS_MN8)}
    return result


def _old_task_bandpowers(data_2d, sfreq, get_relative, get_log):
    bp_dict_abs = _old_compute(data_2d, sfreq)
    ch_keys = list(bp_dict_abs[list(cst.BANDS.keys())[0]].keys())
    result = {ch: {} for ch in ch_keys}
    if 'T7' in ch_keys and 'T8' in ch_keys:
        result['avg'] = {}
    for b in cst.BANDS:
        for ch in ch_keys:
            result[ch][b] = bp_dict_abs[b][ch]
        if 'T7' in ch_keys and 'T8' in ch_keys:
            result['avg'][b] = (bp_dict_abs[b]['T7'] + bp_dict_abs[b]['T8']) / 2.0
    if get_log:
        d = _old_compute(data_2d, sfreq, log=True)
        for b in cst.BANDS:
            for ch in ch_keys:
                result[ch][b + '_log'] = d[b][ch]
            result['avg'][b + '_log'] = (d[b]['T7'] + d[b]['T8']) / 2.0
    if get_relative:
        d = _old_compute(data_2d, sfreq, relative=True)
        for b in cst.BANDS:
            for ch in ch_keys:
                result[ch][b] = d[b][ch]
            result['avg'][b] = (d[b]['T7'] + d[b]['T8']) / 2.0
    return result


@pytest.fixture
def epochs():
    rng = np.random.default_rng(0)
    # 6 epoche da 4 s, 2 canali, ordine di grandezza EEG in volt
    return rng.standard_normal((6, 2, 512)) * 1e-5


@pytest.fixture(params=["welch", "multitaper"])
def algorithm(request, monkeypatch):
    monkeypatch.setattr(cst, "PSD_ALGORITHM", request.param)
    return request.param


@pytest.mark.parametrize("get_relative,get_log", list(itertools.product([False, True], repeat=2)))
def test_task_bandpowers_identical_to_previous(epochs, algorithm, get_relative, get_log):
    for ep in epochs:
        new = Bandpower.calculate_task_bandpowers(ep, SFREQ, get_relative=get_relative, get_log=get_log)
        old = _old_task_bandpowers(ep, SFREQ, get_relative, get_log)
        assert new == old


def test_single_epoch_helper_identical_to_previous(epochs, algorithm):
    for flags in ({}, {"relative": True}, {"log": True}):
        assert Bandpower._compute_pow_freq_bands_for_epoch(epochs[0], SFREQ, **flags) == \
            _old_compute(epochs[0], SFREQ, **flags)


def test_batched_psd_identical_to_per_epoch(epochs, monkeypatch):
    """Multitaper: la PSD su tutte le epoche insieme coincide bit per bit con quella per epoca.

    E` la condizione per cui ``calculate_bp_only`` la calcola in blocco.
    """
    monkeypatch.setattr(cst, "PSD_ALGORITHM", "multitaper")
    freqs, psds = Bandpower.compute_psd(epochs, SFREQ)
    for i, ep in enumerate(epochs):
        f1, p1 = Bandpower.compute_psd(ep, SFREQ)
        assert np.array_equal(freqs, f1)
        assert np.array_equal(psds[i], p1)
        assert Bandpower.calculate_task_bandpowers(ep, SFREQ, psd=(freqs, psds[i])) == \
            Bandpower.calculate_task_bandpowers(ep, SFREQ)


def test_flags_read_at_call_time(epochs, monkeypatch):
    """Con i default, i flag vengono letti da CONSTANTS a ogni chiamata."""
    monkeypatch.setattr(cst, "GET_RELATIVE_POWER", False)
    monkeypatch.setattr(cst, "GET_LOG_POWER", True)
    res = Bandpower.calculate_task_bandpowers(epochs[0], SFREQ)
    assert "theta_log" in res["T7"]
    monkeypatch.setattr(cst, "GET_LOG_POWER", False)
    res = Bandpower.calculate_task_bandpowers(epochs[0], SFREQ)
    assert "theta_log" not in res["T7"]


def test_welch_batched_psd_is_not_bit_identical(epochs, monkeypatch):
    """Welch su un blocco differisce nell'ultima cifra (detrend lineare su piu` epoche):
    per questo ``calculate_bp_only`` lo calcola per epoca. Se un giorno questo test
    fallisse perche` diventano identici, si puo` estendere il calcolo in blocco a Welch."""
    monkeypatch.setattr(cst, "PSD_ALGORITHM", "welch")
    _, psds = Bandpower.compute_psd(epochs, SFREQ)
    per_epoch = np.stack([Bandpower.compute_psd(ep, SFREQ)[1] for ep in epochs])
    assert np.allclose(psds, per_epoch, rtol=1e-10, atol=0)
    assert not np.array_equal(psds, per_epoch)


class _FakeEpochs:
    """Minimo indispensabile di ``mne.Epochs`` per ``calculate_bp_only``."""
    def __init__(self, data):
        self._data = data
        self.events = np.column_stack([np.arange(len(data)) * 64, np.zeros(len(data), int), np.ones(len(data), int)])
        self.info = {"sfreq": SFREQ}
        self.selection = np.arange(len(data))
        self.drop_log = tuple(() for _ in data)

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        for ep in self._data:
            yield ep.copy()


@pytest.mark.parametrize("alg", ["welch", "multitaper"])
def test_calculate_bp_only_matches_per_epoch_bandpower(epochs, alg, monkeypatch):
    """``calculate_bp_only`` (con o senza PSD in blocco) da` le stesse potenze del calcolo per epoca."""
    from modules.features.utils import calculate_bp_only
    monkeypatch.setattr(cst, "PSD_ALGORITHM", alg)
    info = {"start_timestamp": 0.0, "tmin": 0.0, "label": "test"}
    out = calculate_bp_only(_FakeEpochs(epochs), info)
    bps = [row["bandpower"] for row in out[0]] if isinstance(out, tuple) else [row["bandpower"] for row in out]
    assert len(bps) == len(epochs)
    for ep, bp in zip(epochs, bps):
        assert bp == _old_task_bandpowers(ep, SFREQ, cst.GET_RELATIVE_POWER, cst.GET_LOG_POWER)
