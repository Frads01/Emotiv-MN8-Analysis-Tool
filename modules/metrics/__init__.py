"""
modules.metrics
===============
Costruzione delle metriche finali a partire dalle feature EEG.

Fa tre cose:

1. **Calcolo** - :class:`StdMetrics` combina le variazioni di bande e indici
   nelle tre dimensioni cognitive (carico, stress, attenzione), applicando lo
   smoothing configurato.
2. **Aggancio dei riferimenti esterni** - ``attach_pm_to_metrics`` allinea gli
   indici Emotiv PM alle epoche EEG; ``attach_tsc_to_metrics`` e
   ``attach_inferences_to_results`` fanno lo stesso con le predizioni delle
   reti TSception addestrate su STEW, MSD e SAM40.
3. **Esportazione** - ``save_task_results``, ``save_processed_global`` e
   ``save_norm_global`` scrivono i CSV e i JSON in ``RESULTS/``, portando i nomi
   delle colonne nella forma canonica ``band.<banda>.<canale>`` e
   ``ratio.<indice>.<canale>``.

In mezzo stanno le elaborazioni globali, cioe` quelle che guardano tutti i task
insieme invece di uno alla volta: ``global_winsorization``,
``global_normalization`` e il loro orchestratore
``apply_global_processing_pipeline``.

Questo file espone soltanto l'interfaccia pubblica del package. Non importa
librerie per conto dei sottomoduli: ciascuno dichiara le proprie dipendenze.
"""

from .std_metrics import StdMetrics
from .utils import (
    CHANNELS_AND_CLUSTERS,
    STAT_SUFFIXES,
    apply_global_processing_pipeline,
    attach_inferences_to_results,
    attach_pm_to_metrics,
    attach_tsc_to_metrics,
    filter_metric_pm_fields_for_norm,
    filter_metric_pm_fields_for_raw,
    global_normalization,
    global_winsorization,
    is_epoch_in_valid_infos,
    load_emotiv_pm,
    normalize_baseline_reference,
    save_data_to_file,
    save_norm_global,
    save_processed_global,
    save_task_results,
    smooth_raw_features,
)

__all__ = [
    "StdMetrics",
    "CHANNELS_AND_CLUSTERS",
    "STAT_SUFFIXES",
    "apply_global_processing_pipeline",
    "attach_inferences_to_results",
    "attach_pm_to_metrics",
    "attach_tsc_to_metrics",
    "filter_metric_pm_fields_for_norm",
    "filter_metric_pm_fields_for_raw",
    "global_normalization",
    "global_winsorization",
    "is_epoch_in_valid_infos",
    "load_emotiv_pm",
    "normalize_baseline_reference",
    "save_data_to_file",
    "save_norm_global",
    "save_processed_global",
    "save_task_results",
    "smooth_raw_features",
]
