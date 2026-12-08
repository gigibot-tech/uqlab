"""Annotated-news PrefSum adapters — facade re-export.

Split for readability / DI alignment (same attrs as before):

- ``annotated_news_paths`` — project root + ``outputs/`` helpers
- ``annotated_pair_data`` — ``PrefSumContracts.data`` (``_ArticleSplit`` / ``ArticleSplit`` + catalog re-export)
- ``annotated_pair_catalog`` — pair/checkpoint catalogs, lineage (imported by data)
- ``annotated_news_eval`` — ``PrefSumContracts.evaluation`` (scores, inventory, explain)

Composition root may inject ``data`` and ``evaluation`` as separate modules, or keep
injecting this facade for both (backward compatible).
"""

from __future__ import annotations

from uqlab.summarization.annotated_news_paths import (  # noqa: F401
    CHECKPOINT_SET_NAMES,
    annotated_news_root,
    count_jsonl_rows,
    dpo_checkpoints_root,
    dpo_pairs_root,
    dpo_scores_root,
    find_pair_file,
    list_facets,
    pair_source_dirs,
)
from uqlab.summarization._annotated_pair_data import *  # noqa: F403
from uqlab.summarization.annotated_news_eval import *  # noqa: F403

# Explicit re-exports used by training / experiments (star may hide names).
from uqlab.summarization._annotated_pair_data import (  # noqa: F401
    ArticleSplit,
    PreferencePairFile,
    list_checkpoint_runs,
    list_pair_sources,
    article_split_info,
    list_annotation_datasets,
    preview_article_split,
    apply_article_split,
    build_train_preference_pairs,
    checkpoint_lineage,
    continue_pair_sources,
    continued_from_label,
    copy_preference_pairs,
    resolve_pairs_path,
    register_preference_pairs,
    pair_folder_metadata_overlap,
    pair_dirs_article_overlap,
)
from uqlab.summarization.preference_tracking import (  # noqa: F401
    AnnotatedNewsMlflowTracker,
    NoOpPreferenceTracker,
    PreferenceRunTracker,
    set_preference_run_tracker,
)
from uqlab.summarization.annotated_news_eval import (  # noqa: F401
    adapter_order,
    article_adapter_scores,
    article_by_id,
    article_places,
    checkpoint_test_overlap,
    checkpoints_with_metric,
    eval_log_status,
    eval_progress_from_log,
    explain_llm_coverage,
    find_preference_pair,
    items_scored_on_checkpoints,
    list_eval_inventory,
    list_ollama_models,
    list_score_artifacts,
    load_coverage_explain,
    means_for_checkpoint,
    means_for_score_label,
    saved_llm_judge_model,
    saved_score_rows,
    score_labels_for_checkpoint,
    scored_summary,
    set_means_by_checkpoint,
    start_checkpoint_evaluation,
)
