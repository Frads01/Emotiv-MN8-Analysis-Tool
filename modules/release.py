"""Release flag: which features the shareable zip exposes.

In the repository ``RELEASE`` is False and every feature is available.
``tools/make_release.py`` writes ``RELEASE = True`` in the copy of this file
inside the zip, so the release shows only:

- VALIDATION: options 1 (comparison curves), 2 (per-subject evaluation),
  3 (global evaluation: B* by mean rank, without Wilcoxon, Friedman and Holm),
  7 (questionnaires, without PDF) and 8 (NextMind settings);
- PLOTTER: the curves and, in the summary tab, the time course of CL, CS and AT
  inside each task (with the change from start to end), with no group data.

The environment variable ``EEG_RELEASE=1`` turns the release on in the
repository too, to try it without building the zip.
"""

import os

RELEASE = False or os.environ.get("EEG_RELEASE") == "1"
