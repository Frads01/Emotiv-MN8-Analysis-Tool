"""
modules.plotter
===============
Grafici e interfacce interattive, usati da ``PLOTTER.py`` e dalle opzioni di
``VALIDATION.py``.

- :class:`DataLoader` - localizza e carica i file di un soggetto da
  ``RESULTS/``, risolvendo la corrispondenza fra cartelle ``RECORDS`` e
  ``RESULTS`` e le sessioni divise su due cartelle.
- :class:`MetricPlotter` - grafici per singola metrica e per singolo task:
  andamento temporale, componenti, confronto con gli indici Emotiv.
- :class:`ComparisonPlotter` - sovrapposizione di curve EEG, indici Emotiv e
  predizioni di rete sullo stesso asse dei tempi.
- :class:`SummaryPlotter` - grafici di sintesi su tutta la coorte;
  :class:`SummaryPlotsApp` e :class:`SubjectVariationsTab` sono le finestre
  Tkinter che li mostrano, ``run_summary_plots`` le avvia.

Questo file espone soltanto l'interfaccia pubblica del package. Non importa
librerie per conto dei sottomoduli: ciascuno dichiara le proprie dipendenze.

Nota: importare questo package carica Matplotlib con il backend Tk. I moduli
di calcolo non devono dipendere da qui, altrimenti la pipeline non gira su una
macchina senza interfaccia grafica.
"""

from .metrics_plotter import MetricPlotter
from .data_loader import DataLoader
from .comparison_plotter import ComparisonPlotter
from .summary_plotter import (
    SubjectVariationsTab,
    SummaryPlotsApp,
    SummaryPlotter,
    run_summary_plots,
)
from .utils import (
    add_plot_tooltips,
    close_tk_window,
    clip_data_series,
    plot_line,
    save_metrics_plot,
)

__all__ = [
    "ComparisonPlotter",
    "DataLoader",
    "MetricPlotter",
    "SubjectVariationsTab",
    "SummaryPlotsApp",
    "SummaryPlotter",
    "add_plot_tooltips",
    "close_tk_window",
    "clip_data_series",
    "plot_line",
    "run_summary_plots",
    "save_metrics_plot",
]
