"""Stable public data-port API for PrefSum.

Implementation lives in small modules for annotation I/O, article splitting,
and preference-pair construction. The UI injects this module as its data port.
"""

from uqlab.summarization._annotated_pair_data import *  # noqa: F403

# Internal names were historically reachable through this module alias.
from uqlab.summarization._annotated_pair_data import (  # noqa: F401
    __all__,
    _article_split,
    _ArticleSplit,
    _preference_pairs,
    _PreferencePairs,
)
from uqlab.summarization._prefsum_article_split import (  # noqa: F401
    _COST_SET_SPECS,
    _DEFAULT_SCORE_SPECS,
    _DIMS,
    _load_annotation_table,
    _resolve_dataset,
)
