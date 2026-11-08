"""
Shared configuration of the test suite.
=======================================

It does three things, in this order, before any test imports the project:

1. Puts the repository root in ``sys.path``, so ``import modules.*`` works
   even when ``pytest`` is launched from a subfolder.

2. Forces the "Agg" matplotlib backend. Agg draws into an in-memory buffer
   instead of the screen: the tests must not open windows.

3. Only if Tk is not available, installs minimal stubs for ``tkinter`` and
   ``matplotlib.backends.backend_tkagg``.

Why point 3 is still needed:

- ``modules.plotter`` imports ``backend_tkagg`` in ``summary_plotter.py``, and
  ``modules.validation`` builds Tkinter windows. They are interface modules:
  their dependency on Tk is legitimate.
- The interactive entry points open file pickers: ``MAIN.py`` (line 1) and
  ``modules/validation/utils.py`` import ``tkinter`` directly.

What **no longer** depends on Tk is the computation core: ``modules.metrics``,
``modules.features`` and ``modules.processing`` can be imported on a machine
without a graphical interface.

On a normal desktop installation Tk is there, so the stubs are never
activated and the tests run on the real code. The function ``tk_shim_active``
tells which of the two modes is in use.
"""

import os
import sys
import types

# --- 1. repository root in sys.path -----------------------------------------

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


# --- 2. non-interactive matplotlib backend ----------------------------------

import matplotlib  # noqa: E402  (must come after the sys.path change)

matplotlib.use("Agg", force=True)


# --- 3. Tk stubs, only if Tk is really missing ------------------------------

def _tk_available():
    """True if the compiled Tk library can be imported on this machine."""
    try:
        import tkinter  # noqa: F401
        import _tkinter  # noqa: F401
    except Exception:
        return False
    return True


def _install_tk_stubs():
    """Register fake Tk modules in sys.modules, enough for the imports to work.

    The returned objects accept any attribute and any call. A test that
    really tried to draw would get an inert object, not an error: this is why
    no test in this suite builds interfaces.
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
    """True if the suite is running with the Tk stubs instead of the real Tk."""
    return TK_SHIM_ACTIVE
