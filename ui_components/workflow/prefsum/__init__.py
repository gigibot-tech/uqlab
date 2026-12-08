"""PrefSum UI package — Facets + ExperimentPorts under the workflow tree.

Layout (read top→bottom):
  contracts.py  PrefSumContracts (data / training / evaluation)
  helpers.py    tables / job progress / small widgets
  page.py       full UI sections 0→4 + PrefSumPage
  simple_page.py  linear UI (split → dims → train → eval) + PrefSumSimplePage
  compare.py    checkpoint A/B panel

Composition roots:
  ``streamlit_app_prefsum`` → PrefSumPage (8502)
  ``streamlit_app_prefsum_simple`` → PrefSumSimplePage (8503)

Where sections are embedded + §0 Apply & freeze DI: see ``README.md``.
"""

from uqlab.ui_components.workflow.prefsum.contracts import PrefSumContracts
from uqlab.ui_components.workflow.prefsum.page import PrefSumPage
from uqlab.ui_components.workflow.prefsum.simple_page import PrefSumSimplePage

__all__ = ["PrefSumContracts", "PrefSumPage", "PrefSumSimplePage"]
