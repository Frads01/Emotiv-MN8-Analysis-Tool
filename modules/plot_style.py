"""
modules.plot_style
==================
Global Matplotlib style shared by every plot of the project.

The font is Latin Modern Roman, the default typeface of LaTeX documents, so
that the figures match the text of the thesis. Arial is used when Latin Modern
Roman is not available.

The style is applied once, when this module is imported. ``modules.plotter``
and ``modules.validation`` import it before any of their submodules, so every
figure they create picks it up, both through ``pyplot`` and through
``matplotlib.figure.Figure``.

Note: this module imports Matplotlib. The computation modules must not depend
on it.
"""

import glob
import os

import matplotlib
from matplotlib import font_manager

PRIMARY_FONT = "Latin Modern Roman"
FALLBACK_FONT = "Arial"

# Latin Modern ships with every TeX distribution, but TeX keeps its fonts in
# its own tree and does not install them for the operating system: Matplotlib
# does not see them unless they are registered explicitly. Only the 10 pt
# design size is registered: all the optical sizes share the same family name
# and Matplotlib could not tell them apart.
_LM_FILE_PATTERN = "lmroman10-*.otf"
_LM_SEARCH_DIRS = (
    # MiKTeX (Windows): per-user install, system-wide install, package tree.
    r"%LOCALAPPDATA%\Programs\MiKTeX\fonts\opentype\public\lm",
    r"%PROGRAMFILES%\MiKTeX\fonts\opentype\public\lm",
    r"%APPDATA%\MiKTeX\fonts\opentype\public\lm",
    # TeX Live (Windows, Linux, macOS).
    r"C:\texlive\*\texmf-dist\fonts\opentype\public\lm",
    "/usr/local/texlive/*/texmf-dist/fonts/opentype/public/lm",
    "/usr/share/texlive/texmf-dist/fonts/opentype/public/lm",
    "/usr/share/texmf/fonts/opentype/public/lm",
    "/Library/TeX/Root/texmf-dist/fonts/opentype/public/lm",
)


def _is_available(family):
    """Return True if Matplotlib knows a font of the given family."""
    return any(font.name == family for font in font_manager.fontManager.ttflist)


def _register_latin_modern():
    """Register Latin Modern Roman from a TeX distribution, if one is installed."""
    for pattern in _LM_SEARCH_DIRS:
        for directory in sorted(glob.glob(os.path.expandvars(pattern)), reverse=True):
            font_files = glob.glob(os.path.join(directory, _LM_FILE_PATTERN))
            for font_file in font_files:
                font_manager.fontManager.addfont(font_file)
            if font_files:
                return


def apply_plot_style():
    """
    Set the font of all Matplotlib figures and return the family in use.

    Returns
    -------
    str
        ``PRIMARY_FONT`` if Latin Modern Roman was found, otherwise
        ``FALLBACK_FONT``, otherwise the Matplotlib default family.
    """
    if not _is_available(PRIMARY_FONT):
        _register_latin_modern()

    # Only the families that exist are listed, otherwise Matplotlib prints a
    # "font family not found" warning for every text it draws.
    families = [f for f in (PRIMARY_FONT, FALLBACK_FONT) if _is_available(f)]
    if not families:
        return matplotlib.rcParams["font.family"][0]

    # With more than one family Matplotlib falls back glyph by glyph: Latin
    # Modern Roman lacks a few symbols used in the labels (e.g. "≥"), which are
    # then taken from Arial instead of being drawn as empty boxes.
    matplotlib.rcParams["font.family"] = families

    if families[0] == PRIMARY_FONT:
        # Computer Modern is the math counterpart of Latin Modern.
        matplotlib.rcParams["mathtext.fontset"] = "cm"
    else:
        matplotlib.rcParams["mathtext.fontset"] = "custom"
        matplotlib.rcParams["mathtext.rm"] = FALLBACK_FONT
        matplotlib.rcParams["mathtext.it"] = f"{FALLBACK_FONT}:italic"
        matplotlib.rcParams["mathtext.bf"] = f"{FALLBACK_FONT}:bold"

    return families[0]


ACTIVE_FONT = apply_plot_style()
