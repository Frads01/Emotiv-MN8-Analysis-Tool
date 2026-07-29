from . import *
from .bandpowers import Bandpower

btr_wt = 1


class Indexes:
    """
    Calcola indici cognitivi dalla potenza per banda.

    I metodi ricevono `bp_dict` (prodotto da `Bandpower.calculate_task_bp`)
    per ottimizzare il calcolo della PSD per ogni epoca.
    """

    @staticmethod
    def _get_val(bp_dict, ch, band_name):
        if ch in bp_dict and band_name in bp_dict[ch]:
            return bp_dict[ch][band_name]
        elif band_name in bp_dict and ch in bp_dict[band_name]:
            return bp_dict[band_name][ch]
        raise KeyError(f"Band '{band_name}' for channel '{ch}' not found in bp_dict.")

    def calculate_beta_theta_ratio(self, bp_dict):
        """Beta/Theta Ratio (BTR) — associato all'attenzione."""
        res = {}
        ch_list = [ch for ch in bp_dict.keys() if ch not in ('avg', 'avg_af', 'avg_all')]

        for ch in ch_list:
            theta = self._get_val(bp_dict, ch, 'theta')
            betaH = self._get_val(bp_dict, ch, 'betaH')
            theta = float(np.interp(btr_wt, [0, 1], [1, theta]))
            res[ch] = round(betaH / theta, 6)

        if 'T7' in res and 'T8' in res:
            if cst.USE_BAND_AVG:
                t7_theta = self._get_val(bp_dict, 'T7', 'theta')
                t8_theta = self._get_val(bp_dict, 'T8', 'theta')
                t7_betaH = self._get_val(bp_dict, 'T7', 'betaH')
                t8_betaH = self._get_val(bp_dict, 'T8', 'betaH')
                res['avg'] = round(float(np.mean([t7_betaH, t8_betaH])) / float(np.mean([t7_theta, t8_theta])), 6)
            else:
                res['avg'] = round((res['T7'] + res['T8']) / 2.0, 6)

        if len(ch_list) > 2:
            all_betas = [self._get_val(bp_dict, ch, 'betaH') for ch in ch_list]
            all_thetas = [self._get_val(bp_dict, ch, 'theta') for ch in ch_list]
            res['avg_all'] = round(float(np.mean(all_betas)) / float(np.mean(all_thetas)), 6)

        return res

    def calculate_task_load_index(self, bp_dict):
        """Task Load Index (TLI = Theta/Alpha) — carico cognitivo."""
        res = {}
        tli_w = float(cst.ALPHA_WEIGHTS.get('tli', 1.0))
        ch_list = [ch for ch in bp_dict.keys() if ch not in ('avg', 'avg_af', 'avg_all')]
        tli_chans = [ch for ch in ch_list if ch in ('T7', 'T8')]

        for ch in tli_chans:
            theta = self._get_val(bp_dict, ch, 'theta')
            alpha = self._get_val(bp_dict, ch, 'alpha')
            alpha = float(np.interp(tli_w, [0, 1], [1, alpha]))
            res[ch] = round(theta / alpha, 6)

        if 'T7' in res and 'T8' in res:
            if cst.USE_BAND_AVG:
                t7_theta = self._get_val(bp_dict, 'T7', 'theta')
                t8_theta = self._get_val(bp_dict, 'T8', 'theta')
                t7_alpha = self._get_val(bp_dict, 'T7', 'alpha')
                t8_alpha = self._get_val(bp_dict, 'T8', 'alpha')
                res['avg'] = round(float(np.mean([t7_theta, t8_theta])) / float(np.mean([t7_alpha, t8_alpha])), 6)
            else:
                res['avg'] = round((res['T7'] + res['T8']) / 2.0, 6)

        if 'AF3' in ch_list and 'AF4' in ch_list and 'Pz' in ch_list:
            af3_theta = self._get_val(bp_dict, 'AF3', 'theta')
            af4_theta = self._get_val(bp_dict, 'AF4', 'theta')
            pz_alpha = self._get_val(bp_dict, 'Pz', 'alpha')
            pz_alpha = float(np.interp(tli_w, [0, 1], [1, pz_alpha]))
            theta_avg_af = (af3_theta + af4_theta) / 2.0
            res['af_pz'] = round(theta_avg_af / pz_alpha, 6)

        return res

    def calculate_engagement_index(self, bp_dict):
        """Engagement Index (EI = BetaH / (Alpha + Theta)) — focus."""
        res = {}
        ei_w = float(cst.ALPHA_WEIGHTS.get('ei', 1.0))
        ch_list = [ch for ch in bp_dict.keys() if ch not in ('avg', 'avg_af', 'avg_all')]

        for ch in ch_list:
            theta = self._get_val(bp_dict, ch, 'theta')
            alpha = self._get_val(bp_dict, ch, 'alpha')
            betaH = self._get_val(bp_dict, ch, 'betaH')
            alpha = float(np.interp(ei_w, [0, 1], [0, alpha]))
            res[ch] = round(betaH / (alpha + theta), 6)

        if 'T7' in res and 'T8' in res:
            if cst.USE_BAND_AVG:
                t7_theta = self._get_val(bp_dict, 'T7', 'theta')
                t8_theta = self._get_val(bp_dict, 'T8', 'theta')
                t7_alpha = self._get_val(bp_dict, 'T7', 'alpha')
                t8_alpha = self._get_val(bp_dict, 'T8', 'alpha')
                t7_betaH = self._get_val(bp_dict, 'T7', 'betaH')
                t8_betaH = self._get_val(bp_dict, 'T8', 'betaH')
                res['avg'] = round(
                    float(np.mean([t7_betaH, t8_betaH]))
                    / float(np.mean([t7_alpha, t8_alpha]) + float(np.mean([t7_theta, t8_theta]))),
                    6
                )
            else:
                res['avg'] = round((res['T7'] + res['T8']) / 2.0, 6)

        if len(ch_list) > 2:
            all_betas = [self._get_val(bp_dict, ch, 'betaH') for ch in ch_list]
            all_alphas = [self._get_val(bp_dict, ch, 'alpha') for ch in ch_list]
            all_thetas = [self._get_val(bp_dict, ch, 'theta') for ch in ch_list]
            res['avg_all'] = round(
                float(np.mean(all_betas))
                / float(np.mean(all_alphas) + np.mean(all_thetas)),
                6
            )

        return res

    def calculate_beta_alpha_ratio(self, bp_dict):
        """Beta/Alpha Ratio (BAR = BetaH/Alpha) — rilassamento."""
        res = {}
        bar_w = float(cst.ALPHA_WEIGHTS.get('bar', 1.0))
        ch_list = [ch for ch in bp_dict.keys() if ch not in ('avg', 'avg_af', 'avg_all')]

        for ch in ch_list:
            alpha = self._get_val(bp_dict, ch, 'alpha')
            betaH = self._get_val(bp_dict, ch, 'betaH')
            alpha = float(np.interp(bar_w, [0, 1], [1, alpha]))
            res[ch] = round(betaH / alpha, 6)

        if 'T7' in res and 'T8' in res:
            if cst.USE_BAND_AVG:
                t7_alpha = self._get_val(bp_dict, 'T7', 'alpha')
                t8_alpha = self._get_val(bp_dict, 'T8', 'alpha')
                t7_betaH = self._get_val(bp_dict, 'T7', 'betaH')
                t8_betaH = self._get_val(bp_dict, 'T8', 'betaH')
                res['avg'] = round(float(np.mean([t7_betaH, t8_betaH])) / float(np.mean([t7_alpha, t8_alpha])), 6)
            else:
                res['avg'] = round((res['T7'] + res['T8']) / 2.0, 6)

        if len(ch_list) > 2:
            all_betas = [self._get_val(bp_dict, ch, 'betaH') for ch in ch_list]
            all_alphas = [self._get_val(bp_dict, ch, 'alpha') for ch in ch_list]
            res['avg_all'] = round(float(np.mean(all_betas)) / float(np.mean(all_alphas)), 6)

        return res

    def calculate_task_ratios(self, bp_dict):
        """
        Calcola tutti i ratio definiti in cst.RATIOS dal dizionario
        di bandpower pre-calcolato.
        """
        mapping = {
            'btr': self.calculate_beta_theta_ratio,
            'tli': self.calculate_task_load_index,
            'ei':  self.calculate_engagement_index,
            'bar': self.calculate_beta_alpha_ratio,
        }
        return {
            r: mapping[r](bp_dict)
            for r in cst.RATIOS.keys()
            if r in mapping
        }

    @staticmethod
    def calculate_task_indexes(bp_list):
        """
        Calcola tutti i ratio per una lista di epoche con la chiave 'bandpower'.
        """
        indexer = Indexes()
        return [
            {
                **{k: v for k, v in epoch.items() if k != 'bandpower'},
                'ratios': indexer.calculate_task_ratios(epoch['bandpower'])
            }
            for epoch in bp_list
        ]
