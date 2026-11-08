"""
modules.logging_utils
=====================
Diagnostic messages for the pipeline.

These four functions are the single place every warning and error goes
through, so that no module silently swallows a failure with a bare
``except: pass``. They write to ``sys.stderr``, not ``stdout``, so messages do
not mix with the output of the interactive menus and can be redirected to a
file separately.

Typical use::

    from ..logging_utils import warning

    try:
        df = pd.read_csv(path)
    except Exception as e:
        warning(f"could not read {path}: {e}")
        return None

The functions never raise: a problem in the diagnostics must not stop the
analysis.

The standard-library ``logging`` module is deliberately not used: it would
require configuring a logger in every entry point and would change where the
messages end up. The ``[LEVEL] text`` format is the one already found in the
saved outputs.
"""

import sys

__all__ = ["debug", "error", "info", "warning"]

#: Shows or hides the :func:`debug` messages. Debug messages are meant for code
#: paths that can fire many times during a single redraw, where one warning
#: per call would flood the terminal.
SHOW_DEBUG = False


def _emit(level, message):
    """Print ``[level] message`` to stderr, ignoring any failure."""
    try:
        print(f"[{level}] {message}", file=sys.stderr, flush=True)
    except Exception:
        # Diagnostics must never interrupt the analysis: if even writing the
        # message fails, carry on silently.
        pass


def warning(message):
    """Report a problem that does not stop the processing.

    Use it when some data is missing, a file cannot be read or an optional
    computation fails, and the analysis can continue without that piece.

    Args:
        message: what went wrong. Include the context and, if there is an
            exception, the exception itself: ``f"...: {e}"``.
    """
    _emit("WARNING", message)


def error(message):
    """Report a problem that prevents producing the requested result.

    Does not raise: the caller decides whether to stop or continue.
    """
    _emit("ERROR", message)


def info(message):
    """Progress information, not a problem."""
    _emit("INFO", message)


def debug(message):
    """Detail useful only while diagnosing, silent by default.

    Enable it with ``SHOW_DEBUG = True`` or with the environment variable
    ``PAT_DEBUG=1``. Meant for code paths that can fire at every redraw of a
    plot, where one warning per call would just be noise.
    """
    if SHOW_DEBUG:
        _emit("DEBUG", message)


def _debug_from_environment():
    """Return True if the ``PAT_DEBUG`` environment variable enables debug output."""
    import os
    return os.environ.get("PAT_DEBUG", "").strip() not in ("", "0", "false", "False")


if _debug_from_environment():
    SHOW_DEBUG = True
