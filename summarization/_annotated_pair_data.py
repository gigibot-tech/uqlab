"""PrefSum data port: split article IDs, build preference pairs, and expose catalogs.

The UI injects this module as ``PrefSumContracts.data``. Implementation is split
between ``_prefsum_article_split`` and ``_prefsum_preference_pairs``; this file
keeps the small orchestration layer and stable data-port API.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from uqlab.summarization._prefsum_article_split import (
    HUMAN_CHOICE_SETS,
    MATCHED_SETS,
    SCORE_RULE_HIGHER_OTHER_TIED,
    SCORE_RULE_HIGHER_OTHER_TIED_OR_LOWER,
    SCORE_RULES,
    SET_NAMES,
    ArticleSplit,
    _article_split,
    _ArticleSplit,
    _load_annotation_table,
    _resolve_dataset,
    article_partition,
    article_split_info,
    default_score_specs,
    delta_columns,
    delta_view_for_set,
    list_annotation_datasets,
    load_article_split,
    normalize_score_specs,
    preview_article_split,
    rating_column_names,
    score_rule_plain,
)
from uqlab.summarization._prefsum_preference_pairs import (
    PreferencePairs,
    _preference_pairs,
    _PreferencePairs,
    build_train_preference_pairs,
    explain_saved_pair_folder,
)
from uqlab.summarization.annotated_news_paths import list_facets
from uqlab.summarization.prefsum_degraded import build_degraded_pairs, write_degraded_pairs


@dataclass(frozen=True)
class PreferencePairFile:
    """A preference set and the JSONL file containing its pairs."""

    set_name: str
    path: Path
    pairs: int | None = None


def apply_article_split(
    news_root: Path,
    *,
    dataset_relpath: str,
    seed: int,
    train: float,
    val: float,
    test: float,
    rebuild_pairs: bool = True,
    size_match_seeds: list[int] | None = None,
    set_names: tuple[str, ...] | list[str] | None = None,
    write_all_data: bool = True,
    backend: str = "numpy",
) -> dict[str, Any]:
    """Freeze article IDs and optionally rebuild preference-pair files."""
    result = _article_split.apply_article_split(
        news_root,
        dataset_relpath=dataset_relpath,
        seed=int(seed),
        train=float(train),
        val=float(val),
        test=float(test),
        backend=backend,
    )
    if not rebuild_pairs:
        return result
    seeds = list(size_match_seeds) if size_match_seeds is not None else [0, 1, 2]
    built = _preference_pairs.build_train_preference_pairs(
        news_root,
        set_names=set_names,
        write_all_data=bool(write_all_data),
        size_match_seeds=seeds,
        write_full=True,
    )
    result["pairs"] = built.get("pairs") or {}
    result["set_names"] = built.get("set_names") or []
    return result


def degraded_fill_status(news_root: Path) -> dict[str, Any]:
    """Report how many training articles have matched/degraded pairs."""
    root = Path(news_root)
    frozen = ArticleSplit.from_root(root)
    train = set(frozen.train)
    matched_dir = root / "outputs" / "dpo_pairs" / "held_out" / "size_matched" / "seed_0"
    matched: set[str] = set()
    if matched_dir.is_dir():
        for path in matched_dir.glob("*.jsonl"):
            matched |= pair_file_item_ids(path)
    degraded_dir = root / "outputs" / "dpo_pairs" / "held_out" / "degraded"
    already: set[str] = set()
    if degraded_dir.is_dir():
        for path in degraded_dir.glob("*.jsonl"):
            already |= pair_file_item_ids(path)
    missing = train - matched
    return {
        "train": len(train),
        "size_matched": len(matched & train),
        "missing": len(missing),
        "degraded": len(already),
        "missing_ids": missing,
    }


def write_degraded_fill(news_root: Path) -> dict[str, Any]:
    """Fill train articles absent from size-match seed 0 with synthetic degradations."""
    root = Path(news_root)
    status = degraded_fill_status(root)
    frozen = ArticleSplit.from_root(root)
    if not frozen.exists:
        raise FileNotFoundError(f"No frozen ArticleSplit at {frozen.path}")
    missing: set[str] = status["missing_ids"]
    dataset = _resolve_dataset(root, frozen.dataset or "data/annotations_clean.jsonl")
    pairs, skipped = build_degraded_pairs(_load_annotation_table(dataset), missing)
    directory = root / "outputs" / "dpo_pairs" / "held_out" / "degraded"
    stamp = {
        "regime": "held_out_degraded",
        "dataset": frozen.dataset,
        "split_seed": frozen.seed,
        "rule": "chosen d6>=4 and d7>=4; coverage drops last sentence; faithfulness changes one number",
        "filled": len(pairs["faithfulness"]),
        "skipped_low": skipped["no summary rated 4+ on both"],
        "skipped_one_sentence": skipped["summary has one sentence"],
        "missing_from_size_match": len(missing),
    }
    write_degraded_pairs(pairs, directory, stamp)
    return {
        "filled": stamp["filled"],
        "skipped_low": stamp["skipped_low"],
        "skipped_one_sentence": stamp["skipped_one_sentence"],
        "missing": len(missing),
        "path": str(directory),
    }


def resolve_pairs_path(news_root: Path, pairs_path: str | None) -> Path | None:
    """Resolve a saved pair path, including paths after the project moved."""
    if not pairs_path:
        return None
    path = Path(pairs_path)
    if path.is_file():
        return path
    text = pairs_path.replace("\\", "/")
    marker = "outputs/dpo_pairs/"
    if marker not in text:
        return None
    candidate = news_root / "outputs" / "dpo_pairs" / text.split(marker, 1)[1]
    return candidate if candidate.is_file() else None


def pair_file_item_ids(path: Path | None) -> set[str]:
    """Return article IDs found in a preference JSONL file."""
    ids: set[str] = set()
    if path is None or not path.is_file():
        return ids
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                ids.add(str(json.loads(line).get("item_id")))
    return ids


# Catalog helpers share this data-port surface; the import stays last to avoid a cycle.
from uqlab.summarization.annotated_pair_catalog import (  # noqa: E402
    checkpoint_lineage,
    continue_pair_sources,
    continued_from_label,
    copy_preference_pairs,
    list_checkpoint_runs,
    list_pair_sources,
    pair_dirs_article_overlap,
    pair_folder_metadata_overlap,
    preference_sets_with_pair_files,
    register_preference_pairs,
)

__all__ = [
    "ArticleSplit",
    "_ArticleSplit",
    "_PreferencePairs",
    "PreferencePairFile",
    "PreferencePairs",
    "SET_NAMES",
    "MATCHED_SETS",
    "HUMAN_CHOICE_SETS",
    "SCORE_RULE_HIGHER_OTHER_TIED",
    "SCORE_RULE_HIGHER_OTHER_TIED_OR_LOWER",
    "SCORE_RULES",
    "rating_column_names",
    "default_score_specs",
    "normalize_score_specs",
    "score_rule_plain",
    "delta_columns",
    "delta_view_for_set",
    "article_split_info",
    "load_article_split",
    "article_partition",
    "list_annotation_datasets",
    "preview_article_split",
    "apply_article_split",
    "degraded_fill_status",
    "write_degraded_fill",
    "build_degraded_pairs",
    "write_degraded_pairs",
    "build_train_preference_pairs",
    "explain_saved_pair_folder",
    "resolve_pairs_path",
    "pair_file_item_ids",
    "list_facets",
    "list_checkpoint_runs",
    "list_pair_sources",
    "checkpoint_lineage",
    "continue_pair_sources",
    "continued_from_label",
    "copy_preference_pairs",
    "register_preference_pairs",
    "pair_folder_metadata_overlap",
    "pair_dirs_article_overlap",
    "preference_sets_with_pair_files",
]
