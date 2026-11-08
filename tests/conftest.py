"""
Configurazione condivisa della suite di test.
=============================================

Fa tre cose, in questo ordine, prima che qualunque test importi il progetto:

1. Mette la radice del repository in ``sys.path``, cosi` ``import modules.*``
   funziona anche lanciando ``pytest`` da una sottocartella.

2. Forza il backend matplotlib "Agg". Agg disegna su un buffer in memoria
   invece che a schermo: serve perche` i test non devono aprire finestre.

3. Solo se Tk non e` disponibile, installa degli stub minimi per ``tkinter`` e
   per ``matplotlib.backends.backend_tkagg``.

Perche` il punto 3 serve ancora:

- ``modules.plotter`` importa ``backend_tkagg`` in ``summary_plotter.py``, e
  ``modules.validation`` costruisce finestre Tkinter. Sono moduli di interfaccia:
  la dipendenza da Tk e` legittima.
- Gli entry point interattivi aprono selettori di file: ``MAIN.py`` a riga 1 e
  ``modules/validation/utils.py`` importano ``tkinter`` direttamente.

Quello che **non** dipende piu` da Tk, dopo il refactoring, e` il nucleo di
calcolo: ``modules.metrics``, ``modules.features`` e ``modules.processing`` si
importano su una macchina senza interfaccia grafica. Prima non era cosi`:
``modules.metrics`` tirava dentro tutto ``modules.plotter`` a causa di un solo
import morto in ``std_metrics.py``.

Su una normale installazione desktop Tk c'e`, quindi gli stub non vengono mai
attivati e i test girano sul codice vero. La funzione ``tk_shim_attivo`` dice in
quale delle due modalita` si sta eseguendo.
"""

import os
import sys
import types

# --- 1. radice del repository in sys.path -----------------------------------

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


# --- 2. backend matplotlib non interattivo ----------------------------------

import matplotlib  # noqa: E402  (deve venire dopo la modifica di sys.path)

matplotlib.use("Agg", force=True)


# --- 3. stub Tk, solo se Tk manca davvero -----------------------------------

def _tk_available():
    """True se la libreria Tk compilata e` importabile su questa macchina."""
    try:
        import tkinter  # noqa: F401
        import _tkinter  # noqa: F401
    except Exception:
        return False
    return True


def _install_tk_stubs():
    """Registra in sys.modules dei finti moduli Tk, sufficienti per l'import.

    Gli oggetti restituiti accettano qualunque attributo e qualunque chiamata.
    Un test che provasse a disegnare davvero otterrebbe un oggetto inerte, non
    un errore: per questo nessun test in questa suite costruisce interfacce.
    """

    class _Inert:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return _Inert()

        def __call__(self, *a, **k):
            return _Inert()

        def __bool__(self):
            return False

    def _module(name, attributes=()):
        m = types.ModuleType(name)
        m.__getattr__ = lambda _n: _Inert  # type: ignore[attr-defined]
        for a in attributes:
            setattr(m, a, _Inert)
        sys.modules[name] = m
        return m

    tk_package = _module("tkinter")
    tk_package.__path__ = []  # type: ignore[attr-defined]
    tk_package.TkVersion = 0.0  # type: ignore[attr-defined]
    tk_package._Inert = _Inert  # type: ignore[attr-defined]
    for sub in ("ttk", "filedialog", "messagebox", "simpledialog",
                "scrolledtext", "font", "colorchooser", "commondialog",
                "constants", "dnd"):
        _module(f"tkinter.{sub}")

    _module("matplotlib.backends.backend_tkagg",
            attributes=("FigureCanvasTkAgg", "NavigationToolbar2Tk"))
    _module("matplotlib.backends._backend_tk",
            attributes=("FigureCanvasTk", "NavigationToolbar2Tk"))


TK_SHIM_ACTIVE = not _tk_available()
if TK_SHIM_ACTIVE:
    _install_tk_stubs()


def tk_shim_active():
    """True se la suite sta girando con gli stub Tk invece che con Tk vero."""
    return TK_SHIM_ACTIVE
