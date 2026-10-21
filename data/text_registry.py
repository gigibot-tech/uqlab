"""Text / summarization datasets beside the image classification registry.

Image loaders stay in ``dataset_registry``. These specs describe corpora used
for preference-pair training and scored-summary evaluation — they do not
implement ``ClassificationDatasetProtocol``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


PREFERENCE_SET_NAMES = ("faithfulness", "coverage", "joint", "overall")


@dataclass(frozen=True)
class TextDatasetSpec:
    name: str
    label: str
    short: str
    description: str
    kind: str  # "preference_pairs" | "scored_summaries"
    default_root: str
    languages: tuple[str, ...]
    preference_sets: tuple[str, ...] = ()


TEXT_DATASET_SPECS: Dict[str, TextDatasetSpec] = {
    "annotated_news": TextDatasetSpec(
        name="annotated_news",
        label="Annotated German news (Konvens)",
        short="Annotated news",
        description=(
            "Human pairwise ratings on Zeit Online summaries. "
            "Training data is four preference-pair files: faithfulness, coverage, "
            "joint, and overall (from d6 / d7 and the annotator choice)."
        ),
        kind="preference_pairs",
        default_root="../ai/research/annotated-news-summaries",
        languages=("de",),
        preference_sets=PREFERENCE_SET_NAMES,
    ),
    "msumbench": TextDatasetSpec(
        name="msumbench",
        label="MSumBench (multi-domain scored summaries)",
        short="MSumBench",
        description=(
            "Min et al. 2025 — English and Chinese model summaries with "
            "fv_faithfulness, ka_completeness, and ka_conciseness. "
            "Evaluation corpus only; no preference pairs are built from it."
        ),
        kind="scored_summaries",
        default_root="./data/msumbench",
        languages=("en", "zh"),
        preference_sets=(),
    ),
}


def list_text_dataset_names() -> List[str]:
    return list(TEXT_DATASET_SPECS.keys())


def get_text_dataset_spec(name: str) -> TextDatasetSpec:
    key = (name or "").lower()
    if key not in TEXT_DATASET_SPECS:
        raise ValueError(
            f"Unknown text dataset: {name!r}. Available: {list_text_dataset_names()}"
        )
    return TEXT_DATASET_SPECS[key]


def resolve_text_data_root(
    dataset_name: str,
    *,
    project_root: Optional[Path] = None,
) -> Path:
    spec = get_text_dataset_spec(dataset_name)
    root = Path(spec.default_root)
    if not root.is_absolute() and project_root is not None:
        root = (project_root / root).resolve()
    return root
