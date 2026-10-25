"""Create and list summarization runs under ``data/experiments/<id>/``.

Also holds the PrefSum experiment-cube selection helpers (checkpoint × adapter × metric).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from uqlab.data.text_registry import PREFERENCE_SET_NAMES, get_text_dataset_spec
from uqlab.runtime_paths import experiment_dir, experiment_results_dir, experiments_root
from uqlab.summarization.annotated_news import (
    CHECKPOINT_SET_NAMES,
    adapter_order,
    annotated_news_root,
    copy_preference_pairs,
    count_jsonl_rows,
    list_checkpoint_runs,
    set_means_by_checkpoint,
)
from uqlab.summarization.metrics import METRICS


DEFAULT_BASE_MODEL = "ibm-granite/granite-3.3-2b-instruct"


@dataclass(frozen=True)
class SummarizationRunStore:
    """Paths for one summarization experiment folder."""

    experiment_id: str
    root: Path

    @property
    def config_path(self) -> Path:
        return self.root / "config.yaml"

    @property
    def meta_path(self) -> Path:
        return self.root / "run_meta.json"

    @property
    def pairs_dir(self) -> Path:
        return self.root / "pairs"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    def adapter_dir(self, set_name: str) -> Path:
        return self.results_dir / set_name / "adapter"

    def set_dir(self, set_name: str) -> Path:
        return self.results_dir / set_name

    def pair_path(self, set_name: str) -> Path:
        return self.pairs_dir / f"{set_name}.jsonl"

    def eval_dir(self) -> Path:
        path = self.results_dir / "eval"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def ensure_layout(self) -> None:
        self.pairs_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        for name in CHECKPOINT_SET_NAMES:
            self.set_dir(name).mkdir(parents=True, exist_ok=True)
        self.eval_dir()

    def read_meta(self) -> dict[str, Any]:
        if not self.meta_path.is_file():
            return {}
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    def pair_counts(self) -> dict[str, int]:
        return {
            name: count_jsonl_rows(self.pair_path(name)) for name in PREFERENCE_SET_NAMES
        }

    def adapter_sets(self) -> list[str]:
        return [
            name
            for name in CHECKPOINT_SET_NAMES
            if (self.adapter_dir(name)).is_dir()
            and any(self.adapter_dir(name).iterdir())
        ]


def create_summarization_run(
    *,
    run_name: str | None = None,
    base_model: str = DEFAULT_BASE_MODEL,
    max_steps: int = 200,
    learning_rate: float = 2e-4,
    seed: int = 42,
    copy_pairs: bool = True,
    news_root: Path | None = None,
    pair_source_dir: Path | None = None,
    attach_checkpoint_label: str | None = None,
) -> SummarizationRunStore:
    """Allocate ``data/experiments/<id>/`` with config, pairs, and results layout."""
    experiment_id = run_name or f"sum_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
    root = experiment_dir(experiment_id)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Experiment already exists: {root}")
    store = SummarizationRunStore(experiment_id=experiment_id, root=root)
    store.ensure_layout()

    news = news_root or annotated_news_root()
    pair_paths: dict[str, Path] = {}
    if copy_pairs:
        pair_paths = copy_preference_pairs(
            news, store.pairs_dir, source_dir=pair_source_dir
        )

    pair_counts = {
        name: count_jsonl_rows(pair_paths.get(name, store.pair_path(name)))
        for name in PREFERENCE_SET_NAMES
    }
    config = {
        "task": "summarization_dpo",
        "dataset_name": "annotated_news",
        "base_model": base_model,
        "preference_sets": list(PREFERENCE_SET_NAMES),
        "max_steps": max_steps,
        "learning_rate": learning_rate,
        "seed": seed,
        "annotated_news_root": str(news),
        "pair_counts": pair_counts,
    }
    # YAML-compatible JSON dump (no PyYAML required for create)
    config_text = (
        "task: summarization_dpo\n"
        "dataset_name: annotated_news\n"
        f"base_model: {base_model}\n"
        "preference_sets:\n"
        + "".join(f"  - {name}\n" for name in PREFERENCE_SET_NAMES)
        + f"max_steps: {max_steps}\n"
        f"learning_rate: {learning_rate}\n"
        f"seed: {seed}\n"
        f"annotated_news_root: {news}\n"
        "pair_counts:\n"
        + "".join(f"  {name}: {pair_counts[name]}\n" for name in PREFERENCE_SET_NAMES)
    )
    store.config_path.write_text(config_text, encoding="utf-8")

    meta = {
        "experiment_id": experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": get_text_dataset_spec("annotated_news").name,
        "kind": "preference_pairs",
        "base_model": base_model,
        "max_steps": max_steps,
        "learning_rate": learning_rate,
        "seed": seed,
        "pair_counts": pair_counts,
        "pairs_dir": str(store.pairs_dir),
        "results_dir": str(store.results_dir),
        "config": config,
    }
    store.meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    summary = {
        "experiment_id": experiment_id,
        "task": "summarization_dpo",
        "dataset_name": "annotated_news",
        "base_model": base_model,
        "pair_counts": pair_counts,
        "adapters": [],
        "status": "pairs_ready",
    }
    (store.results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if attach_checkpoint_label:
        attach_checkpoint_run(store, attach_checkpoint_label, news_root=news)
    return store


def list_summarization_runs() -> list[dict[str, Any]]:
    """Newest summarization experiments first."""
    root = experiments_root()
    found: list[dict[str, Any]] = []
    if not root.is_dir():
        return found
    for path in root.iterdir():
        if not path.is_dir():
            continue
        meta_path = path / "run_meta.json"
        pairs_dir = path / "pairs"
        if not meta_path.is_file() and not pairs_dir.is_dir():
            continue
        store = SummarizationRunStore(experiment_id=path.name, root=path)
        meta = store.read_meta()
        if meta.get("task") and meta.get("task") != "summarization_dpo":
            continue
        has_pairs = any(store.pair_path(name).is_file() for name in PREFERENCE_SET_NAMES)
        if not meta and not has_pairs:
            continue
        stamp = meta.get("created_at") or ""
        mtime = path.stat().st_mtime
        found.append(
            {
                "experiment_id": path.name,
                "path": path,
                "created_at": stamp,
                "mtime": mtime,
                "base_model": meta.get("base_model") or meta.get("config", {}).get("base_model"),
                "pair_counts": meta.get("pair_counts") or store.pair_counts(),
                "adapters": store.adapter_sets(),
                "results_dir": experiment_results_dir(path.name),
            }
        )
    found.sort(key=lambda item: item["mtime"], reverse=True)
    return found


def register_adapter_from_news(
    store: SummarizationRunStore,
    set_name: str,
    *,
    news_checkpoint_dir: Path,
) -> Path:
    """Copy a LoRA adapter from annotated-news into this experiment's results."""
    if set_name not in CHECKPOINT_SET_NAMES:
        raise ValueError(f"Unknown preference set {set_name!r}")
    adapter_src = news_checkpoint_dir / set_name / "adapter"
    if not adapter_src.is_dir():
        raise FileNotFoundError(adapter_src)
    destination = store.adapter_dir(set_name)
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(adapter_src, destination)
    ckpt_src = news_checkpoint_dir / set_name / "checkpoint.pt"
    if ckpt_src.is_file():
        shutil.copy2(ckpt_src, store.set_dir(set_name) / "checkpoint.pt")
    summary_src = news_checkpoint_dir / set_name / "summary.json"
    if summary_src.is_file():
        shutil.copy2(summary_src, store.set_dir(set_name) / "summary.json")
    meta_src = news_checkpoint_dir / set_name / "run_meta.json"
    if meta_src.is_file():
        shutil.copy2(meta_src, store.set_dir(set_name) / "run_meta.json")
    return destination


def attach_checkpoint_run(
    store: SummarizationRunStore,
    checkpoint_label: str,
    *,
    news_root: Path | None = None,
) -> list[str]:
    """Copy every available adapter from a news checkpoint batch into this experiment."""
    news = news_root or annotated_news_root()
    runs = {item["label"]: item for item in list_checkpoint_runs(news)}
    run = runs.get(checkpoint_label)
    if run is None:
        raise FileNotFoundError(f"No checkpoint run named {checkpoint_label!r}")
    attached: list[str] = []
    for set_name in run["sets"]:
        register_adapter_from_news(store, set_name, news_checkpoint_dir=run["path"])
        attached.append(set_name)
    meta = store.read_meta()
    meta["attached_checkpoint"] = checkpoint_label
    meta["attached_checkpoint_path"] = str(run["path"])
    meta["attached_sets"] = attached
    meta["pairs_paths"] = run.get("pairs_paths") or {}
    store.meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary_path = store.results_dir / "summary.json"
    summary = {}
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["adapters"] = store.adapter_sets()
    summary["attached_checkpoint"] = checkpoint_label
    summary["status"] = "adapters_attached"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return attached


def load_summarization_run(experiment_id: str) -> SummarizationRunStore:
    root = experiment_dir(experiment_id)
    if not root.is_dir():
        raise FileNotFoundError(root)
    return SummarizationRunStore(experiment_id=experiment_id, root=root)


# --- Experiment data cube (selection only; UI stays in summarization_runs) ---


@dataclass(frozen=True)
class CubeSelection:
    """One cell: metric (Z) × checkpoint (X) × adapter (Y); optional article drill-down."""

    metric: str
    checkpoint: str | None = None
    adapter: str | None = None
    item_id: str | None = None


def default_cube_selection() -> CubeSelection:
    return CubeSelection(metric=METRICS[0].key)


def cube_means_slice(news_root: Path, metric: str) -> pd.DataFrame:
    """Checkpoint × adapter means for one metric. Empty if unscored."""
    means = set_means_by_checkpoint(news_root, metric)
    if not means:
        return pd.DataFrame()
    adapters = adapter_order({name for scores in means.values() for name in scores})
    checkpoints = sorted(means.keys())
    return pd.DataFrame(
        {
            name: [means[ckpt].get(name, float("nan")) for ckpt in checkpoints]
            for name in adapters
        },
        index=checkpoints,
    )


def cube_cell_value(news_root: Path, selection: CubeSelection) -> float | None:
    """Mean for ``(checkpoint, adapter, metric)``, or None if missing."""
    if not selection.checkpoint or not selection.adapter:
        return None
    frame = cube_means_slice(news_root, selection.metric)
    if frame.empty or selection.checkpoint not in frame.index:
        return None
    if selection.adapter not in frame.columns:
        return None
    value = frame.loc[selection.checkpoint, selection.adapter]
    if value != value:
        return None
    return float(value)
