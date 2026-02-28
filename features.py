import numpy as np
from scipy.integrate import simpson
import mne_features
from specparam import SpectralModel

import CONSTANTS as cst


class PSD:
    @staticmethod
    def calculate_welch_psd(raw):
        """Compute Power Spectral Density using Welch method."""
        return raw.compute_psd(method='welch', verbose=False, picks="eeg")

    @staticmethod
    def calculate_multitaper_psd(raw):
        """Compute Power Spectral Density using Multitaper method."""
        return raw.compute_psd(method='multitaper', verbose=False, picks="eeg")

    @staticmethod
    def extract_periodic_psd(psd_data, freqs, freq_range=[0.5, 40.0], r2_threshold=0.85, exp_threshold=0.8):
        original_ndim = psd_data.ndim

        if original_ndim == 3:
            data_2d = psd_data[0]
        elif original_ndim == 1:
            data_2d = psd_data[np.newaxis, :]
        else:
            data_2d = psd_data

        n_channels = data_2d.shape[0]
        periodic_spectra = []
        out_freqs = None

        for ch in range(n_channels):
            if np.all(data_2d[ch] == 0) or np.isnan(data_2d[ch]).any():
                return None, freqs

            sm = SpectralModel(peak_width_limits=[1.0, 8.0], max_n_peaks=6, aperiodic_mode='fixed', verbose=False)

            try:
                sm.fit(freqs, data_2d[ch], freq_range)
                res = sm.get_results()

                if res.r_squared is None or res.r_squared < r2_threshold or res.aperiodic_params[1] < exp_threshold:
                    return None, freqs

                # Gestione compatibilità tra versioni di fooof/specparam
                modeled_spectrum = getattr(sm, 'modeled_spectrum_', getattr(sm, 'fooofed_spectrum_', None))
                ap_fit = getattr(sm, '_ap_fit', None)

                if modeled_spectrum is None or ap_fit is None:
                    return None, freqs

                peak_fit_log = modeled_spectrum - ap_fit
                periodic_spectra.append(10 ** peak_fit_log)

                if out_freqs is None:
                    out_freqs = sm.freqs
            except Exception:
                # Intercetta fallimenti di fitting matematico senza bloccare il ciclo
                return None, freqs

        periodic_data = np.array(periodic_spectra)

        if original_ndim == 3:
            periodic_data = periodic_data[np.newaxis, :, :]
        elif original_ndim == 1:
            periodic_data = periodic_data[0]

        return periodic_data, out_freqs


class Bandpower:
    @staticmethod
    def calculate_chan_bandpower(psd, freqs, band, channel, relative=cst.USE_RELATIVE_POWER,
                                 total_power=cst.TOTAL_POWER_RANGE):
        idx = np.where((freqs >= band[0]) & (freqs <= band[1]))[0]
        chan_idx = cst.CHANS_ENUM[channel]
        freq_res = freqs[1] - freqs[0]

        if psd.ndim == 2:
            abs_power = simpson(psd[chan_idx, idx], dx=freq_res)
        elif psd.ndim == 3:
            abs_power = simpson(psd[:, chan_idx, idx].mean(axis=0), dx=freq_res)
        else:
            return None

        if relative:
            if total_power is None:
                raise ValueError("total_power must be provided when calculating relative power")
            return (abs_power / total_power) * 100

        return abs_power

    @staticmethod
    def calculate_total_power(psd, freqs, channel, freq_range=(0.5, 40)):
        idx = np.where((freqs >= freq_range[0]) & (freqs <= freq_range[1]))[0]
        chan_idx = cst.CHANS_ENUM[channel]
        freq_res = freqs[1] - freqs[0]

        if psd.ndim == 2:
            return simpson(psd[chan_idx, idx], dx=freq_res)
        elif psd.ndim == 3:
            return simpson(psd[:, chan_idx, idx].mean(axis=0), dx=freq_res)
        return None

    def calculate_bandpowers(self, psd, freqs, band, relative=cst.USE_RELATIVE_POWER):
        if relative:
            t7_total = self.calculate_total_power(psd, freqs, 'T7')
            t8_total = self.calculate_total_power(psd, freqs, 'T8')

            t7_power = self.calculate_chan_bandpower(psd, freqs, band, 'T7', relative=True, total_power=t7_total)
            t8_power = self.calculate_chan_bandpower(psd, freqs, band, 'T8', relative=True, total_power=t8_total)
        else:
            t7_power = self.calculate_chan_bandpower(psd, freqs, band, 'T7')
            t8_power = self.calculate_chan_bandpower(psd, freqs, band, 'T8')

        return t7_power, t8_power

    def calculate_task_bp(self, psd, freqs, relative=cst.USE_RELATIVE_POWER):
        res = {'T7': {}, 'T8': {}}
        for b_name in cst.BANDS.keys():
            t7, t8 = self.calculate_bandpowers(psd, freqs, cst.BANDS[b_name], relative=relative)
            res['T7'][b_name], res['T8'][b_name] = t7, t8
        return res


class Indexes:
    def calculate_beta_theta_ratio(self, psds, freqs):
        t7_theta, t8_theta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['theta'])
        t7_beta, t8_beta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['beta'])
        btr_t7 = t7_beta / t7_theta
        btr_t8 = t8_beta / t8_theta

        if cst.AVG_BY_CHAN:
            avg_theta = float(np.mean([t7_theta, t8_theta]))
            avg_beta = float(np.mean([t7_beta, t8_beta]))
            btr_avg = avg_beta / avg_theta
        else:
            btr_avg = (btr_t7 + btr_t8) / 2

        return {'T7': btr_t7, 'T8': btr_t8, 'avg': btr_avg}

    def calculate_task_load_index(self, psds, freqs):
        t7_theta, t8_theta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['theta'])
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        tli_t7 = t7_theta / t7_alpha
        tli_t8 = t8_theta / t8_alpha

        if cst.AVG_BY_CHAN:
            tli_avg = (tli_t7 + tli_t8) / 2
        else:
            theta_avg = float(np.mean([t7_theta, t8_theta]))
            alpha_avg = float(np.mean([t7_alpha, t8_alpha]))
            tli_avg = theta_avg / alpha_avg

        return {'T7': tli_t7, 'T8': tli_t8, 'avg': tli_avg}

    def calculate_engagement_index(self, psds, freqs):
        t7_theta, t8_theta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['theta'])
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        t7_beta, t8_beta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['betaH'])
        ei_t7 = t7_beta / (t7_alpha + t7_theta)
        ei_t8 = t8_beta / (t8_alpha + t8_theta)

        if cst.AVG_BY_CHAN:
            ei_avg = (ei_t7 + ei_t8) / 2
        else:
            beta_avg = float(np.mean([t7_beta, t8_beta]))
            alpha_avg = float(np.mean([t7_alpha, t8_alpha]))
            theta_avg = float(np.mean([t7_theta, t8_theta]))
            ei_avg = beta_avg / (alpha_avg + theta_avg)

        return {'T7': ei_t7, 'T8': ei_t8, 'avg': ei_avg}

    def calculate_beta_alpha_ratio(self, psds, freqs):
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        t7_betaH, t8_betaH = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['betaH'])
        bar_t7 = t7_betaH / t7_alpha
        bar_t8 = t8_betaH / t8_alpha

        if cst.AVG_BY_CHAN:
            bar_avg = (bar_t7 + bar_t8) / 2
        else:
            betaH_avg = float(np.mean([t7_betaH, t8_betaH]))
            alpha_avg = float(np.mean([t7_alpha, t8_alpha]))
            bar_avg = betaH_avg / alpha_avg

        return {'T7': bar_t7, 'T8': bar_t8, 'avg': bar_avg}

    def calculate_alpha_asymmetry(self, psds, freqs):
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        aa = np.log(t8_alpha) - np.log(t7_alpha)

        return {'T7': None, 'T8': None, 'avg': float(aa)}

    def calculate_task_ratios(self, psd, freqs):
        mapping = {
            'btr': self.calculate_beta_theta_ratio,
            'tli': self.calculate_task_load_index,
            'ei': self.calculate_engagement_index,
            'bar': self.calculate_beta_alpha_ratio,
            'aa': self.calculate_alpha_asymmetry
        }
        return {r: mapping[r](psd, freqs) for r in cst.RATIOS.keys() if r in mapping}


class Variations:
    def calculate_variation(self, baseline_m_bp, epoch_bp, baseline_s_bp=None, is_std=False):
        baseline_m = np.array(baseline_m_bp, dtype=float)
        epoch = np.array(epoch_bp, dtype=float)

        # Gestione sicura per evitare computazioni su matrici con epoche NaN
        if np.isnan(epoch).any() or np.isnan(baseline_m).any():
            return {'T7': np.nan, 'T8': np.nan, 'avg': np.nan}

        if baseline_s_bp is not None and is_std:
            baseline_s = np.array(baseline_s_bp, dtype=float)
            if np.isnan(baseline_s).any():
                return {'T7': np.nan, 'T8': np.nan, 'avg': np.nan}
            values = (epoch - baseline_m) / baseline_s
        else:
            values = ((epoch - baseline_m) / baseline_m) * 100

        return {'T7': float(values[0]), 'T8': float(values[1]), 'avg': float(np.mean(values))}


# ----


def _get_stats(data):
    # Ripulisce i dati rigettati per evitare che le medie di baseline impazziscano
    clean_data = [x for x in data if x is not None and not np.isnan(x)]
    if not clean_data:
        return {'mean': np.nan, 'median': np.nan, 'std': np.nan, 'min': np.nan, 'max': np.nan}

    return {
        'mean': float(np.mean(clean_data)), 'median': float(np.median(clean_data)),
        'std': float(np.std(clean_data)), 'min': float(np.min(clean_data)), 'max': float(np.max(clean_data))
    }


def calculate_task_data(epochs, info):
    bp, ratio = [], []

    events = epochs.events
    sfreq = epochs.info['sfreq']

    for i, epoch in enumerate(epochs):
        event_time_sec = events[i, 0] / sfreq

        meta = {
            'epoch_idx': int(epochs.selection[i]),
            'start_timestamp': info['start_timestamp'] + event_time_sec,
            'start_timestamp_rel': info['tmin'] + event_time_sec,
            'tmin': event_time_sec - cst.EPOCH_SEC,
            'tmax': event_time_sec,
        }

        spec = PSD().calculate_welch_psd(epochs[i])
        data, freqs = spec.get_data(return_freqs=True)

        data, freqs = PSD().extract_periodic_psd(data, freqs, freq_range=[0.5, 40.0])

        if data is None:
            # Sostituzione con np.nan per epoche scartate (mantiene l'allineamento temporale intatto)
            nan_bp = {'T7': {b: np.nan for b in cst.BANDS.keys()}, 'T8': {b: np.nan for b in cst.BANDS.keys()}}
            nan_ratio = {r: {'T7': np.nan, 'T8': np.nan, 'avg': np.nan} for r in cst.RATIOS.keys()}

            bp.append({**meta, 'bandpower': nan_bp})
            ratio.append({**meta, 'ratios': nan_ratio})
            continue

        bp.append({**meta, 'bandpower': Bandpower().calculate_task_bp(data, freqs, relative=cst.USE_RELATIVE_POWER)})
        ratio.append({**meta, 'ratios': Indexes().calculate_task_ratios(data, freqs)})

    bp_stats = {'T7': {}, 'T8': {}}
    for ch in ['T7', 'T8']:
        for b in cst.BANDS.keys():
            bp_stats[ch][b] = _get_stats([e['bandpower'][ch][b] for e in bp])

    ratio_stats = {'T7': {}, 'T8': {}, 'avg': {}}
    for ch in ['T7', 'T8', 'avg']:
        for r in cst.RATIOS.keys():
            vals = [e['ratios'][r][ch] for e in ratio if e['ratios'][r][ch] is not None]
            if vals:
                ratio_stats[ch][r] = _get_stats(vals)
            else:
                ratio_stats[ch][r] = None

    return bp, bp_stats, ratio, ratio_stats


def calculate_task_variations_from_baseline(baseline_bp_stats, baseline_ratio_stats, task_bp, task_ratio):
    task_variations = []

    for epoch_bp, epoch_ratio in zip(task_bp, task_ratio):
        epoch_var = {k: v for k, v in epoch_bp.items() if k != 'bandpower'}

        epoch_var['bp'] = {'T7': {}, 'T8': {}}
        epoch_var['ratio'] = {'T7': {}, 'T8': {}, 'avg': {}}

        for ch in ['T7', 'T8']:
            for band in cst.BANDS.keys():
                current_val = epoch_bp['bandpower'][ch][band]
                baseline_val = baseline_bp_stats[ch][band]['median']
                baseline_std = baseline_bp_stats[ch][band]['std']

                epoch_var['bp'][ch][band] = Variations().calculate_variation(
                    [baseline_val, baseline_val],
                    [current_val, current_val],
                )[ch]

        for ch in ['T7', 'T8', 'avg']:
            for r in cst.RATIOS.keys():
                if not (r == 'aa' and (ch == 'T7' or ch == 'T8')):
                    current_val = epoch_ratio['ratios'][r][ch]
                    baseline_val = baseline_ratio_stats[ch][r]['mean']
                    baseline_std = baseline_ratio_stats[ch][r]['std']

                    epoch_var['ratio'][ch][r] = Variations().calculate_variation(
                        [baseline_val, baseline_val],
                        [current_val, current_val],
                    )[ch]

        task_variations.append(epoch_var)

    task_variations_stats = {
        'bp': {'T7': {}, 'T8': {}},
        'ratio': {'T7': {}, 'T8': {}, 'avg': {}}
    }

    for ch in ['T7', 'T8']:
        for band in cst.BANDS.keys():
            if band in task_variations[0]['bp'][ch]:
                vals = [e['bp'][ch][band] for e in task_variations]
                task_variations_stats['bp'][ch][band] = _get_stats(vals)

    for ch in ['T7', 'T8', 'avg']:
        for r in cst.RATIOS.keys():
            if r in task_variations[0]['ratio'][ch]:
                vals = [e['ratio'][ch][r] for e in task_variations]
                task_variations_stats['ratio'][ch][r] = _get_stats(vals)

    return task_variations, task_variations_stats