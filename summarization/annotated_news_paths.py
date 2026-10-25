"""Annotated-news project root and output path helpers (PrefSum DI shared)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from uqlab.data.text_registry import PREFERENCE_SET_NAMES
from uqlab.runtime_paths import repository_root

# Checkpoint folders may also hold tradeoff adapters.
CHECKPOINT_SET_NAMES = (*PREFERENCE_SET_NAMES, "tradeoff")




def _candidate_roots(project_root: Path) -> list[Path]:
    """Prefer sibling of uqlab-streamlit, then ai/research layout."""
    parents = [project_root, *project_root.parents]
    candidates: list[Path] = []
    for base in parents[:4]:
        candidates.extend(
            [
                base / "annotated-news-summaries",
                base / "ai" / "research" / "annotated-news-summaries",
                base / "research" / "annotated-news-summaries",
            ]
        )
    seen: set[str] = set()
    unique: list[Path] = []
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique




def annotated_news_root(project_root: Path | None = None) -> Path:
    root = project_root or repository_root()
    tried: list[Path] = []
    for candidate in _candidate_roots(root):
        tried.append(candidate)
        if (candidate / "data" / "annotations_clean.jsonl").is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "annotated-news-summaries not found. Tried: "
        + ", ".join(str(path) for path in tried)
    )




def list_facets():
    """DataPort / EvalPort: preference-set facets (four-region analogue)."""
    from uqlab.shared.experiment_ports import preference_set_facets

    return preference_set_facets()




def dpo_pairs_root(news_root: Path) -> Path:
    return news_root / "outputs" / "dpo_pairs"




def dpo_checkpoints_root(news_root: Path) -> Path:
    return news_root / "outputs" / "dpo_checkpoints"




def dpo_scores_root(news_root: Path) -> Path:
    return news_root / "outputs" / "dpo_scores"




def pair_source_dirs(news_root: Path) -> list[Path]:
    """Prefer held-out full pairs, then all-data pairs."""
    candidates = [
        news_root / "outputs" / "dpo_pairs" / "held_out" / "full",
        news_root / "outputs" / "dpo_pairs",
    ]
    return [path for path in candidates if path.is_dir()]




def find_pair_file(news_root: Path, set_name: str) -> Path | None:
    for directory in pair_source_dirs(news_root):
        path = directory / f"{set_name}.jsonl"
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None




def count_jsonl_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())




def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _overlap_pct(n_shared: int, n_denom: int) -> float:
    if n_denom <= 0:
        return 0.0
    return 100.0 * n_shared / n_denom
