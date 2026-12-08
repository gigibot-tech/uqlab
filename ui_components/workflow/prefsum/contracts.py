"""PrefSum contracts — typed UI ↔ domain ports (implements ExperimentPorts).

Composition root: ``streamlit_app_prefsum.build_contracts``.
Facets: preference sets (``faithfulness`` …) — classification analogue of four regions.

Comment legend:
  UI:     Streamlit component (``page.TrainingSection``, …)
  Action: Domain module (``annotated_news_training`` / ``annotated_news``)
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, SkipValidation, field_validator

from uqlab.shared.experiment_ports import (
    DataPort,
    EvalPort,
    ExperimentPorts,
    FacetSpec,
    TrainingPort,
)
from uqlab.summarization.annotated_pair_data import ArticleSplit

# Modules (annotated_news / annotated_news_training) are the adapters. Pydantic's
# is_instance_of against @runtime_checkable Protocols rejects modules inconsistently
# under Streamlit reloads — never put Protocol types on these fields.
_PortAdapter = Annotated[Any, SkipValidation]


# =============================================================================
# ### Training port — annotated_news_training
# =============================================================================


@runtime_checkable
class PrefSumTrainingContract(TrainingPort, Protocol):
    """Train / continue / delete / download (PrefSum TrainingPort adapter)."""

    DEFAULT_BASE_MODEL: str
    SUGGESTED_BASE_MODELS: tuple[str, ...]

    # UI: TrainingSection · ``btn-start-training``
    # Action: annotated_news_training.start_training
    def start_training(
        self,
        news_root: Path,
        pairs_dir: Path,
        steps: int,
        learning_rate: float,
        *,
        base_model: str = ...,
    ) -> str: ...

    # UI: ContinueSection · ``btn-continue-eval``
    def continue_and_evaluate(
        self,
        news_root: Path,
        checkpoint_label: str,
        extra_steps: int,
        learning_rate: float,
        set_names: list[str] | None = ...,
        pairs_dir: Path | None = ...,
    ) -> str: ...

    def delete_checkpoint(self, news_root: Path, label: str) -> None: ...

    def cleanup_failed_continuations(self, news_root: Path) -> list[str]: ...

    def suggested_extra_steps(self, current: int | None) -> int: ...

    def checkpoint_run_label(
        self,
        news_root: Path,
        pairs_dir: Path,
        steps: int,
        learning_rate: float,
        *,
        base_model: str = ...,
    ) -> str: ...

    def download_trainable_base_model(self, news_root: Path, repo_id: str) -> str: ...

    def list_cached_base_models(self, news_root: Path | None = ...) -> list[str]: ...

    def list_hub_cache_base_status(self) -> list[dict[str, Any]]: ...


# =============================================================================
# ### Data port — preference pairs / ArticleSplit (annotated_pair_data)
# =============================================================================


@runtime_checkable
class PrefSumDataContract(DataPort, Protocol):
    """Annotated preference-pair artifacts (PrefSum DataPort adapter).

    Method order matches PrefSum UI: page bootstrap → §0 → §1 → §2.
    """

    # Shared Facet listing (preference sets ↔ four regions in classification)
    def list_facets(self) -> list[FacetSpec]: ...

    # PrefSumPage bootstrap
    def list_checkpoint_runs(self, news_root: Path) -> list[dict[str, Any]]: ...

    def list_pair_sources(self, news_root: Path) -> list[dict[str, Any]]: ...

    # §0 DataPreprocessingSection (info → datasets → preview → apply → lineage)
    def article_split_info(self, news_root: Path) -> ArticleSplit: ...

    def list_annotation_datasets(self, news_root: Path) -> list[dict[str, Any]]: ...

    def preview_article_split(
        self,
        news_root: Path,
        *,
        dataset_relpath: str,
        seed: int,
        train: float,
        val: float,
        test: float,
        backend: str = ...,
    ) -> dict[str, Any]: ...

    def apply_article_split(
        self,
        news_root: Path,
        *,
        dataset_relpath: str,
        seed: int,
        train: float,
        val: float,
        test: float,
        rebuild_pairs: bool = ...,
        size_match_seeds: list[int] | None = ...,
        set_names: tuple[str, ...] | list[str] | None = ...,
        write_all_data: bool = ...,
        backend: str = ...,
    ) -> dict[str, Any]: ...

    def build_train_preference_pairs(
        self,
        news_root: Path,
        *,
        set_names: tuple[str, ...] | list[str] | None = ...,
        write_all_data: bool = ...,
        size_match_seeds: list[int] | tuple[int, ...] | None = ...,
        write_full: bool = ...,
        score_specs: dict[str, dict[str, str]] | None = ...,
    ) -> dict[str, Any]: ...

    def checkpoint_lineage(
        self,
        news_root: Path,
        *,
        runs: list[dict[str, Any]] | None = ...,
        pairs_dir: Path | None = ...,
    ) -> dict[str, Any]: ...

    # §1 TrainingSection
    def resolve_pairs_path(
        self, news_root: Path, pairs_path: str | None
    ) -> Path | None: ...

    def register_preference_pairs(
        self,
        news_root: Path,
        *,
        checkpoint: str,
        set_name: str,
        pairs_path: Path,
    ) -> str: ...

    def pair_folder_metadata_overlap(
        self,
        news_root: Path,
        pairs_dir: Path,
        *,
        set_names: list[str] | None = ...,
        peer_sources: list[dict[str, Any]] | None = ...,
    ) -> dict[str, Any]: ...

    # §2 ContinueSection
    def pair_dirs_article_overlap(
        self,
        left_dir: Path,
        right_dir: Path,
        set_names: list[str],
    ) -> list[dict[str, Any]]: ...


# =============================================================================
# ### Eval port — scores / compare (annotated_news; may write explain cache)
# =============================================================================


@runtime_checkable
class PrefSumEvalContract(EvalPort, Protocol):
    """Scores + compare + LLM explain (PrefSum EvalPort adapter)."""

    def list_facets(self) -> list[FacetSpec]: ...

    def adapter_order(self, names: set[str] | list[str]) -> list[str]: ...

    def article_places(
        self, news_root: Path, metric: str, set_name: str
    ) -> dict[str, dict[str, float]]: ...

    def checkpoints_with_metric(self, news_root: Path, metric: str) -> list[str]: ...

    def checkpoint_test_overlap(
        self, news_root: Path, checkpoint: str, set_name: str
    ) -> dict[str, Any]: ...

    def article_adapter_scores(
        self, news_root: Path, checkpoint: str, item_id: str, metric: str
    ) -> dict[str, float]: ...

    def items_scored_on_checkpoints(
        self, news_root: Path, metric: str, left: str, right: str
    ) -> list[str]: ...

    def scored_summary(
        self, news_root: Path, checkpoint: str, adapter: str, item_id: str
    ) -> dict[str, Any] | None: ...

    def saved_llm_judge_model(self, news_root: Path, checkpoint: str) -> str | None: ...

    def list_ollama_models(self, base_url: str = ...) -> list[str]: ...

    def load_coverage_explain(
        self,
        news_root: Path,
        checkpoint: str,
        set_name: str,
        item_id: str,
        *,
        judge_model: str,
    ) -> dict[str, Any] | None: ...

    # May write key-fact cache under dpo_scores (collect side of collect-vs-score).
    def explain_llm_coverage(
        self,
        news_root: Path,
        *,
        checkpoint: str,
        model: str,
        item_id: str,
        summary: str,
        article: str,
        judge_model: str,
    ) -> dict[str, Any]: ...

    # UI: CheckpointComparePanel · preference pair / article body
    def find_preference_pair(
        self,
        news_root: Path,
        set_name: str,
        item_id: str,
        preferred: Path | None = ...,
    ) -> tuple[dict[str, Any] | None, Path | None]: ...

    def article_by_id(self, news_root: Path, item_id: str) -> str: ...


_TRAINING_ATTRS = (
    "DEFAULT_BASE_MODEL",
    "SUGGESTED_BASE_MODELS",
    "start_training",
    "continue_and_evaluate",
    "delete_checkpoint",
    "cleanup_failed_continuations",
    "suggested_extra_steps",
    "checkpoint_run_label",
    "download_trainable_base_model",
    "list_cached_base_models",
    "list_hub_cache_base_status",
)

_DATA_ATTRS = (
    "list_facets",
    "list_checkpoint_runs",
    "list_pair_sources",
    "article_split_info",
    "list_annotation_datasets",
    "preview_article_split",
    "apply_article_split",
    "build_train_preference_pairs",
    "checkpoint_lineage",
    "resolve_pairs_path",
    "register_preference_pairs",
    "pair_folder_metadata_overlap",
    "pair_dirs_article_overlap",
)

_EVAL_ATTRS = (
    "list_facets",
    "adapter_order",
    "article_places",
    "checkpoints_with_metric",
    "checkpoint_test_overlap",
    "article_adapter_scores",
    "items_scored_on_checkpoints",
    "scored_summary",
    "saved_llm_judge_model",
    "list_ollama_models",
    "load_coverage_explain",
    "explain_llm_coverage",
    "find_preference_pair",
    "article_by_id",
)


def _require_attrs(module: object, names: tuple[str, ...], label: str) -> object:
    missing = [name for name in names if not hasattr(module, name)]
    if missing:
        raise ValueError(f"{label} missing: {', '.join(missing)}")
    return module


class PairSource(BaseModel):
    """PairSource : folder of PreferencePairFile under dpo_pairs.

    label   : RelPath label          # e.g. held_out/full
    path    : Path                   # outputs/dpo_pairs/…
    regime  : Regime | ⊥             # held_out_full | size_matched | all_data
    counts  : SetName → ℕ            # |rows| per preference-set jsonl
    """

    model_config = ConfigDict(extra="allow")

    label: str
    path: Path
    regime: str | None = None
    counts: dict[str, int] = Field(default_factory=dict)


class CheckpointRun(BaseModel):
    """CheckpointRun : trained adapters + lineage to PairSource.

    label         : CheckpointLabel
    sets          : Seq(SetName)           # adapters on disk
    max_steps     : ℕ | ⊥
    learning_rate : ℝ | ⊥
    pairs_paths   : SetName → RelPath      # PreferencePairFile used at train
    pair_counts   : SetName → ℕ
    base_model    : HubId | ⊥
    """

    model_config = ConfigDict(extra="allow")

    label: str
    sets: list[str] = Field(default_factory=list)
    max_steps: int | None = None
    learning_rate: float | None = None
    pairs_paths: dict[str, str] = Field(default_factory=dict)
    pair_counts: dict[str, int] = Field(default_factory=dict)
    base_model: str | None = None


class PrefSumContracts(ExperimentPorts):
    """PrefSum injection: ExperimentPorts with PrefSum-specific port protocols.

    ``root`` = annotated-news project path (also available as ``.news``).
    ``data`` + ``evaluation`` may be the same ``annotated_news`` module object.

    Prefer ``PrefSumContracts.create(...)`` from the composition root so module
    adapters never hit Protocol ``is_instance_of`` checks.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    data: _PortAdapter
    training: _PortAdapter
    evaluation: _PortAdapter

    @property
    def news(self) -> Path:
        """Alias for annotated-news root (historical PrefSum name)."""
        return self.root

    @classmethod
    def create(
        cls,
        root: Path,
        data: object,
        training: object,
        evaluation: object,
    ) -> PrefSumContracts:
        """Wire ports after attribute checks (safe for module adapters)."""
        return cls.model_construct(
            root=Path(root),
            data=_require_attrs(data, _DATA_ATTRS, "data"),
            training=_require_attrs(training, _TRAINING_ATTRS, "training"),
            evaluation=_require_attrs(evaluation, _EVAL_ATTRS, "evaluation"),
        )

    @field_validator("training")
    @classmethod
    def _training_surface(cls, value: object) -> object:
        return _require_attrs(value, _TRAINING_ATTRS, "training")

    @field_validator("data")
    @classmethod
    def _data_surface(cls, value: object) -> object:
        return _require_attrs(value, _DATA_ATTRS, "data")

    @field_validator("evaluation")
    @classmethod
    def _eval_surface(cls, value: object) -> object:
        return _require_attrs(value, _EVAL_ATTRS, "evaluation")
