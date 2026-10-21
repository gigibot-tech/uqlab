"""Compatibility package for ``uqlab.data.datasets.registry`` imports."""

from __future__ import annotations

from uqlab.data.dataset_registry import (
    DATASET_SPECS,
    DatasetSpec,
    get_dataset_spec,
    list_dataset_names,
    load_classification_dataset,
    resolve_data_root,
)
from uqlab.data.text_registry import (
    PREFERENCE_SET_NAMES,
    TEXT_DATASET_SPECS,
    TextDatasetSpec,
    get_text_dataset_spec,
    list_text_dataset_names,
    resolve_text_data_root,
)

__all__ = [
    "DATASET_SPECS",
    "DatasetSpec",
    "PREFERENCE_SET_NAMES",
    "TEXT_DATASET_SPECS",
    "TextDatasetSpec",
    "get_dataset_spec",
    "get_text_dataset_spec",
    "list_dataset_names",
    "list_text_dataset_names",
    "load_classification_dataset",
    "resolve_data_root",
    "resolve_text_data_root",
]
