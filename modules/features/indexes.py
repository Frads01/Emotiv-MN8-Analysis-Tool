from . import *
from .bandpowers import Bandpower

class Indexes:
    """
    Calcola indici cognitivi dalla potenza per banda.

    Tutti i metodi ricevono `bp_dict` — il dizionario
    { band_name: { 'T7': float, 'T8': float } } già prodotto da
    `Bandpower.calculate_task_bp` — in modo da non ricalcolare mai
    la PSD più di una volta per epoca.
    """

    @staticmethod
    def _get_bandpowers(bp_dict, band_name):
        """Estrae (t7, t8) per una banda dal dizionario pre-calcolato."""
        return Bandpower.get_bandpowers(bp_dict, band_name)

    def calculate_beta_theta_ratio(self, bp_dict):
        """Beta/Theta Ratio (BTR) — associato all'attenzione."""
        t7_theta, t8_theta = self._get_bandpowers(bp_dict, 'theta')
        t7_betaH, t8_betaH = self._get_bandpowers(bp_dict, 'betaH')

        btr_t7 = t7_betaH / t7_theta
        btr_t8 = t8_betaH / t8_theta

        if cst.USE_BAND_AVG:
            btr_avg = float(np.mean([t7_betaH, t8_betaH])) / float(np.mean([t7_theta, t8_theta]))
        else:
            btr_avg = (btr_t7 + btr_t8) / 2

        return {'T7': round(btr_t7, 6), 'T8': round(btr_t8, 6), 'avg': round(btr_avg, 6)}



    def calculate_task_load_index(self, bp_dict):
        """Task Load Index (TLI = Theta/Alpha) — carico cognitivo."""
        t7_theta, t8_theta = self._get_bandpowers(bp_dict, 'theta')
        t7_alpha, t8_alpha = self._get_bandpowers(bp_dict, 'alpha')

        alpha_w = getattr(cst, "ALPHA_W", 1.0)

        tli_t7 = t7_theta / (t7_alpha * alpha_w)
        tli_t8 = t8_theta / (t8_alpha * alpha_w)

        if cst.USE_BAND_AVG:
            tli_avg = float(np.mean([t7_theta, t8_theta])) / (float(np.mean([t7_alpha, t8_alpha])) * alpha_w)
        else:
            tli_avg = (tli_t7 + tli_t8) / 2

        return {'T7': round(tli_t7, 6), 'T8': round(tli_t8, 6), 'avg': round(tli_avg, 6)}

    def calculate_engagement_index(self, bp_dict):
        """Engagement Index (EI = BetaH / (Alpha + Theta)) — focus."""
        t7_theta, t8_theta = self._get_bandpowers(bp_dict, 'theta')
        t7_alpha, t8_alpha = self._get_bandpowers(bp_dict, 'alpha')
        t7_betaH, t8_betaH = self._get_bandpowers(bp_dict, 'betaH')

        ei_t7 = t7_betaH / (t7_alpha + t7_theta)
        ei_t8 = t8_betaH / (t8_alpha + t8_theta)

        if cst.USE_BAND_AVG:
            ei_avg = (
                float(np.mean([t7_betaH, t8_betaH]))
                / (float(np.mean([t7_alpha, t8_alpha])) + float(np.mean([t7_theta, t8_theta])))
            )
        else:
            ei_avg = (ei_t7 + ei_t8) / 2

        return {'T7': round(ei_t7, 6), 'T8': round(ei_t8, 6), 'avg': round(ei_avg, 6)}

    def calculate_beta_alpha_ratio(self, bp_dict):
        """Beta/Alpha Ratio (BAR = BetaH/Alpha) — rilassamento."""
        t7_alpha,  t8_alpha  = self._get_bandpowers(bp_dict, 'alpha')
        t7_betaH,  t8_betaH  = self._get_bandpowers(bp_dict, 'betaH')

        bar_t7 = t7_betaH / t7_alpha
        bar_t8 = t8_betaH / t8_alpha

        if cst.USE_BAND_AVG:
            bar_avg = float(np.mean([t7_betaH, t8_betaH])) / float(np.mean([t7_alpha, t8_alpha]))
        else:
            bar_avg = (bar_t7 + bar_t8) / 2

        return {'T7': round(bar_t7, 6), 'T8': round(bar_t8, 6), 'avg': round(bar_avg, 6)}

    def calculate_alpha_asymmetry(self, bp_dict):
        """Alpha Asymmetry (AA = log(AlphaT8) − log(AlphaT7))."""
        t7_alpha, t8_alpha = self._get_bandpowers(bp_dict, 'alpha')
        if getattr(cst, 'GET_LOG_POWER', False):
            aa = float(t8_alpha - t7_alpha)
        else:
            aa = float(np.log(t8_alpha) - np.log(t7_alpha))
        return {'T7': None, 'T8': None, 'avg': round(aa, 6)}

    def calculate_task_ratios(self, bp_dict):
        """
        Calcola tutti i ratio definiti in cst.RATIOS dal dizionario
        di bandpower pre-calcolato.

        Args:
            bp_dict : dict { band_name: { 'T7': float, 'T8': float } }
                      Prodotto da `Bandpower.calculate_task_bp`.
        """
        mapping = {
            'btr': self.calculate_beta_theta_ratio,
            'tli': self.calculate_task_load_index,
            'ei':  self.calculate_engagement_index,
            'bar': self.calculate_beta_alpha_ratio,
            'aa':  self.calculate_alpha_asymmetry,
        }
        return {
            r: mapping[r](bp_dict)
            for r in cst.RATIOS.keys()
            if r in mapping
        }