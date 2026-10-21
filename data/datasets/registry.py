"""Re-export image + text dataset registries (import path used by the Streamlit app)."""

from __future__ import annotations

from uqlab.data.dataset_registry import (  # noqa: F401
    CIFAR10N_NOISE_OPTIONS,
    DATASET_SPECS,
    SYNTHETIC_ONLY_NOISE,
    DatasetSpec,
    compute_dataset_stats,
    get_dataset_spec,
    list_dataset_names,
    load_classification_dataset,
    resolve_data_root,
)
from uqlab.data.text_registry import (  # noqa: F401
    PREFERENCE_SET_NAMES,
    TEXT_DATASET_SPECS,
    TextDatasetSpec,
    get_text_dataset_spec,
    list_text_dataset_names,
    resolve_text_data_root,
)

__all__ = [
    "CIFAR10N_NOISE_OPTIONS",
    "DATASET_SPECS",
    "PREFERENCE_SET_NAMES",
    "SYNTHETIC_ONLY_NOISE",
    "TEXT_DATASET_SPECS",
    "DatasetSpec",
    "TextDatasetSpec",
    "compute_dataset_stats",
    "get_dataset_spec",
    "get_text_dataset_spec",
    "list_dataset_names",
    "list_text_dataset_names",
    "load_classification_dataset",
    "resolve_data_root",
    "resolve_text_data_root",
]
