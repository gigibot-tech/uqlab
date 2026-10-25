"""PrefSum UI package — Facets + ExperimentPorts under the workflow tree.

Layout (read top→bottom):
  contracts.py  PrefSumContracts (data / training / evaluation)
  helpers.py    tables / job progress / small widgets
  page.py       UI sections 0→4 + PrefSumPage
  compare.py    checkpoint A/B panel

Composition root (DI): ``streamlit_app_prefsum.build_contracts`` →
``PrefSumPage(contracts).render()``.

Where sections are embedded + §0 Apply & freeze DI: see ``README.md``.
"""

from uqlab.ui_components.workflow.prefsum.contracts import PrefSumContracts
from uqlab.ui_components.workflow.prefsum.page import PrefSumPage

__all__ = ["PrefSumContracts", "PrefSumPage"]
