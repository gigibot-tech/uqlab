"""Locate the annotated-news-summaries project, pair files, and DPO checkpoints."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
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


@dataclass(frozen=True)
class PreferenceDataset:
    """One preference-set jsonl tied to one checkpoint."""

    name: str
    path: Path
    pairs: int | None
    checkpoint: str

    def source(self, news_root: Path) -> str:
        try:
            return self.path.resolve().relative_to(news_root.resolve()).as_posix()
        except ValueError:
            return str(self.path)

    def register(self, news_root: Path) -> str:
        """Record this file on the checkpoint's MLflow run. Uses the news project venv."""
        python = news_root / ".venv" / "bin" / "python"
        if not python.is_file():
            raise FileNotFoundError(f"No project Python at {python}")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(news_root)
        env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        completed = subprocess.run(
            [
                str(python),
                "-c",
                "import sys\n"
                "from pathlib import Path\n"
                "from features.run_tracking import register_preference_dataset\n"
                "print(register_preference_dataset("
                "Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])))\n",
                str(news_root),
                self.checkpoint,
                self.name,
                str(self.path),
            ],
            cwd=str(news_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(detail or f"register failed ({completed.returncode})")
        return completed.stdout.strip()

    def evaluation(self, news_root: Path) -> dict[str, dict[str, float]]:
        """Mean scores on the test articles. Includes LLM-judge columns when that file exists."""
        rows = saved_score_rows(news_root).get(self.checkpoint) or []
        if rows:
            return _means_from_rows(rows)
        rename = {
            "coverage": "lexical_coverage",
            "faithfulness_proxy": "lexical_faithfulness",
            "f_score": "lexical_f_score",
        }
        merged: dict[str, dict[str, float]] = {}
        for model, metrics in read_means_csv(news_root, self.checkpoint, llm=False).items():
            merged[model] = {rename.get(name, name): value for name, value in metrics.items()}
        for model, metrics in read_means_csv(news_root, self.checkpoint, llm=True).items():
            merged.setdefault(model, {}).update(metrics)
        return merged

    def start_evaluation(self, news_root: Path, *, llm: bool) -> str:
        """Start held-out scoring in the background. Lexical first; LLM judge uses saved summaries."""
        python = news_root / ".venv" / "bin" / "python"
        script = news_root / "scripts" / "eval_heldout.py"
        if not python.is_file() or not script.is_file():
            raise FileNotFoundError("eval_heldout.py is not next to the news project venv")
        scores = dpo_scores_root(news_root)
        scores.mkdir(parents=True, exist_ok=True)
        kind = "llm" if llm else "lexical"
        log_path = scores / f"{self.checkpoint}_{kind}_eval.log"
        command = [str(python), str(script), "--run", self.checkpoint]
        if llm:
            command.append("--llm")
            if (scores / f"{self.checkpoint}.jsonl").is_file():
                command.append("--rescore")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(news_root)
        env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        process = subprocess.Popen(
            command,
            cwd=str(news_root),
            env=env,
            stdout=log_path.open("a", encoding="utf-8"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        _track_job(
            news_root,
            {
                "pid": process.pid,
                "kind": "eval",
                "label": f"{self.checkpoint} {kind}",
                "log": str(log_path),
                "total_steps": 0,
            },
        )
        return f"Started {kind} evaluation (pid {process.pid}). Log: {log_path.name}"


def start_training(news_root: Path, pairs_dir: Path, steps: int, learning_rate: float) -> str:
    """Train one new checkpoint folder on the jsonl files in ``pairs_dir``."""
    names = [name for name in CHECKPOINT_SET_NAMES if (pairs_dir / f"{name}.jsonl").is_file()]
    if not names:
        raise FileNotFoundError(f"No preference jsonl files in {pairs_dir}")
    python = news_root / ".venv" / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(f"No project Python at {python}")
    relative = pairs_dir.resolve().relative_to((news_root / "outputs" / "dpo_pairs").resolve())
    slug = "all_data" if str(relative) == "." else str(relative).replace("/", "_")
    label = f"{slug}_s{int(steps)}_lr{learning_rate:g}"
    destination = news_root / "outputs" / "dpo_checkpoints" / label
    if destination.exists():
        raise FileExistsError(f"{label} already exists")
    log_path = news_root / "outputs" / "dpo_logs" / f"{label}_train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(news_root)
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    process = subprocess.Popen(
        [
            str(python),
            "-c",
            "import sys\n"
            "from pathlib import Path\n"
            "from features import Data, DpoTrainConfig, DpoTrainerRunner\n"
            "news = Path(sys.argv[1])\n"
            "pairs = Path(sys.argv[2])\n"
            "label = sys.argv[3]\n"
            "names = tuple(sys.argv[6].split(','))\n"
            "paths = Data.load(news).paths\n"
            "config = DpoTrainConfig(max_steps=int(sys.argv[4]), learning_rate=float(sys.argv[5]), seed=0)\n"
            "DpoTrainerRunner(paths, config).train_all(\n"
            "    set_names=names,\n"
            "    pairs_dir=pairs,\n"
            "    checkpoint_root=paths.dpo_checkpoints_dir / label,\n"
            "    logs_dir=paths.dpo_logs_dir / label,\n"
            ")\n",
            str(news_root),
            str(pairs_dir),
            label,
            str(int(steps)),
            str(learning_rate),
            ",".join(names),
        ],
        cwd=str(news_root),
        env=env,
        stdout=log_path.open("a", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    _track_job(
        news_root,
        {
            "pid": process.pid,
            "kind": "train",
            "label": label,
            "log": str(log_path),
            "steps_dir": str(news_root / "outputs" / "dpo_logs" / label),
            "total_steps": int(steps) * len(names),
        },
    )
    return (
        f"Started {label} on {', '.join(names)} (pid {process.pid}). "
        f"Log: {log_path.name}"
    )


def suggested_extra_steps(current: int | None) -> int:
    """200 if the run is already at the standard length, otherwise the steps left to reach 200."""
    done = int(current or 0)
    if done >= 200:
        return 200
    return max(200 - done, 1)


def continue_and_evaluate(
    news_root: Path,
    checkpoint_label: str,
    extra_steps: int,
    learning_rate: float,
) -> str:
    """More steps from the saved adapters, then word-overlap scoring and the LLM judge."""
    if checkpoint_label == "all_data_20step":
        old_root = news_root / "outputs" / "dpo_checkpoints"
    else:
        old_root = news_root / "outputs" / "dpo_checkpoints" / checkpoint_label
    if not old_root.is_dir():
        raise FileNotFoundError(old_root)
    new_label = f"{checkpoint_label}_plus{int(extra_steps)}"
    new_root = news_root / "outputs" / "dpo_checkpoints" / new_label
    if new_root.exists():
        raise FileExistsError(f"{new_label} already exists")
    python = news_root / ".venv" / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(python)
    log_path = news_root / "outputs" / "dpo_logs" / f"{new_label}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(news_root)
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    process = subprocess.Popen(
        [
            str(python),
            "-c",
            "import sys\n"
            "from pathlib import Path\n"
            "from features import Data, DpoTrainConfig, DpoTrainerRunner\n"
            "from features.dpo_eval import (\n"
            "    rescore_checkpoint_run_llm,\n"
            "    score_checkpoint_run,\n"
            "    test_articles_from_split,\n"
            ")\n"
            "news = Path(sys.argv[1])\n"
            "old_root = Path(sys.argv[2])\n"
            "new_label = sys.argv[3]\n"
            "paths = Data.load(news).paths\n"
            "new_root = paths.dpo_checkpoints_dir / new_label\n"
            "config = DpoTrainConfig(\n"
            "    max_steps=int(sys.argv[4]), learning_rate=float(sys.argv[5]), seed=0\n"
            ")\n"
            "DpoTrainerRunner(paths, config).continue_run(\n"
            "    old_root, new_root, paths.dpo_logs_dir / new_label\n"
            ")\n"
            "articles = test_articles_from_split(paths, Data.load(news).df)\n"
            "score_checkpoint_run(paths, new_root, articles, label=new_label)\n"
            "rescore_checkpoint_run_llm(paths, new_label, articles)\n"
            "print('evaluated', new_label, flush=True)\n",
            str(news_root),
            str(old_root),
            new_label,
            str(int(extra_steps)),
            str(learning_rate),
        ],
        cwd=str(news_root),
        env=env,
        stdout=log_path.open("a", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    n_sets = sum(1 for path in old_root.iterdir() if (path / "adapter").is_dir())
    _track_job(
        news_root,
        {
            "pid": process.pid,
            "kind": "continue",
            "label": new_label,
            "log": str(log_path),
            "steps_dir": str(news_root / "outputs" / "dpo_logs" / new_label),
            "total_steps": int(extra_steps) * max(n_sets, 1),
        },
    )
    return (
        f"Continuing into {new_label} for {int(extra_steps)} steps at lr {learning_rate:g}, "
        f"then word-overlap and LLM-judge evaluation (pid {process.pid}). "
        f"Log: {log_path.name}"
    )


def _track_job(news_root: Path, job: dict) -> None:
    path = news_root / "outputs" / "dpo_logs" / "prefsum_job.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(job), encoding="utf-8")


def resolve_pairs_path(news_root: Path, pairs_path: str | None) -> Path | None:
    """Open the jsonl named in run_meta, including after the project folder moved."""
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
    if candidate.is_file():
        return candidate
    return None


def count_jsonl_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def copy_preference_pairs(
    news_root: Path,
    pairs_dir: Path,
    *,
    source_dir: Path | None = None,
) -> dict[str, Path]:
    """Copy preference jsonl files into an experiment ``pairs/`` folder."""
    pairs_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    missing: list[str] = []
    for name in PREFERENCE_SET_NAMES:
        source: Path | None
        if source_dir is not None:
            candidate = source_dir / f"{name}.jsonl"
            source = candidate if candidate.is_file() and candidate.stat().st_size > 0 else None
        else:
            source = find_pair_file(news_root, name)
        if source is None:
            missing.append(name)
            continue
        destination = pairs_dir / f"{name}.jsonl"
        shutil.copy2(source, destination)
        written[name] = destination
    if missing:
        raise FileNotFoundError(
            "Missing preference pair files for "
            f"{missing}. Build them in annotated-news-summaries first "
            "(notebooks 04 / 06)."
        )
    return written


def list_pair_sources(news_root: Path) -> list[dict[str, Any]]:
    """Catalog preference-pair folders under ``outputs/dpo_pairs``."""
    root = dpo_pairs_root(news_root)
    if not root.is_dir():
        return []
    found: list[dict[str, Any]] = []

    def _counts(directory: Path) -> dict[str, int]:
        return {
            name: count_jsonl_rows(directory / f"{name}.jsonl")
            for name in CHECKPOINT_SET_NAMES
            if (directory / f"{name}.jsonl").is_file()
        }

    # all-data files directly under dpo_pairs/
    top_counts = _counts(root)
    if any(top_counts.values()):
        found.append(
            {
                "label": "all_data",
                "path": root,
                "regime": "all_data",
                "counts": {k: v for k, v in top_counts.items() if v},
                "mtime": root.stat().st_mtime,
            }
        )

    held = root / "held_out"
    full = held / "full"
    if full.is_dir() and any(_counts(full).values()):
        counts = {k: v for k, v in _counts(full).items() if v}
        found.append(
            {
                "label": "held_out/full",
                "path": full,
                "regime": "held_out_full",
                "counts": counts,
                "mtime": full.stat().st_mtime,
            }
        )

    matched = held / "size_matched"
    if matched.is_dir():
        for seed_dir in sorted(matched.iterdir()):
            if not seed_dir.is_dir():
                continue
            counts = {k: v for k, v in _counts(seed_dir).items() if v}
            if not counts:
                continue
            found.append(
                {
                    "label": f"held_out/size_matched/{seed_dir.name}",
                    "path": seed_dir,
                    "regime": "held_out_size_matched",
                    "counts": counts,
                    "mtime": seed_dir.stat().st_mtime,
                }
            )

    found.sort(key=lambda item: item["mtime"], reverse=True)
    return found


def preview_pairs(path: Path, *, limit: int = 5) -> list[dict[str, Any]]:
    """Read the first ``limit`` preference pairs for UI preview."""
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(
                {
                    "item_id": row.get("item_id"),
                    "chosen_model": row.get("chosen_model"),
                    "rejected_model": row.get("rejected_model"),
                    "chosen": (row.get("chosen") or "")[:400],
                    "rejected": (row.get("rejected") or "")[:400],
                    "article": (row.get("article") or "")[:300],
                }
            )
            if len(rows) >= limit:
                break
    return rows


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _checkpoint_entry(news_root: Path, path: Path, label: str) -> dict[str, Any] | None:
    sets = [
        name for name in CHECKPOINT_SET_NAMES if (path / name / "adapter").is_dir()
    ]
    if not sets:
        return None
    stamps = [(path / name / "adapter").stat().st_mtime for name in sets]
    newest = max(stamps)
    metas = {name: _read_json(path / name / "run_meta.json") for name in sets}
    summaries = {name: _read_json(path / name / "summary.json") for name in sets}
    pairs_paths = {
        name: meta.get("pairs_path")
        for name, meta in metas.items()
        if meta.get("pairs_path")
    }
    pair_counts = {
        name: meta.get("pairs") or summaries.get(name, {}).get("pairs")
        for name, meta in metas.items()
    }
    sample = next((meta for meta in metas.values() if meta), {}) or next(
        (summary for summary in summaries.values() if summary), {}
    )
    return {
        "label": label,
        "path": path,
        "sets": sets,
        "modified": datetime.fromtimestamp(newest).strftime("%Y-%m-%d %H:%M"),
        "mtime": newest,
        "base_model": sample.get("base_model"),
        "max_steps": sample.get("max_steps"),
        "learning_rate": sample.get("learning_rate"),
        "pairs_paths": pairs_paths,
        "pair_counts": {k: v for k, v in pair_counts.items() if v is not None},
        "has_lexical_scores": (dpo_scores_root(news_root) / f"{label}_means.csv").is_file(),
        "has_llm_scores": (dpo_scores_root(news_root) / f"{label}_llm_means.csv").is_file(),
    }


def list_checkpoint_runs(news_root: Path) -> list[dict[str, Any]]:
    """DPO adapter batches under ``outputs/dpo_checkpoints``, newest first."""
    root = dpo_checkpoints_root(news_root)
    if not root.is_dir():
        return []
    found: list[dict[str, Any]] = []
    legacy = _checkpoint_entry(news_root, root, "all_data_20step")
    if legacy is not None:
        found.append(legacy)
    for path in root.iterdir():
        if not path.is_dir():
            continue
        # skip top-level set folders that belong to the legacy layout
        if path.name in CHECKPOINT_SET_NAMES:
            continue
        entry = _checkpoint_entry(news_root, path, path.name)
        if entry is not None:
            found.append(entry)
    found.sort(key=lambda item: item["mtime"], reverse=True)
    return found


METRIC_NAMES = {
    "coverage": "lexical_coverage",
    "faithfulness_proxy": "lexical_faithfulness",
    "f_score": "lexical_f_score",
    "lexical_coverage": "lexical_coverage",
    "lexical_faithfulness": "lexical_faithfulness",
    "lexical_f_score": "lexical_f_score",
    "llm_coverage": "llm_coverage",
    "llm_faithfulness": "llm_faithfulness",
    "sentences": "sentences",
    "words": "words",
}


def _score_numbers(row: dict[str, Any]) -> dict[str, float]:
    numbers: dict[str, float] = {}
    for key, value in row.items():
        name = METRIC_NAMES.get(key)
        if name is None or isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if value != value:
            continue
        numbers[name] = float(value)
    return numbers


def _read_score_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(
                {
                    "model": str(row.get("model")),
                    "item_id": str(row.get("item_id")),
                    "metrics": _score_numbers(row),
                }
            )
    return rows


def saved_score_rows(news_root: Path) -> dict[str, list[dict[str, Any]]]:
    """Per-article scores already saved, keyed by checkpoint label."""
    root = dpo_scores_root(news_root)
    if not root.is_dir():
        return {}
    found: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    for path in sorted(root.glob("*.jsonl")):
        label = path.name.removesuffix(".jsonl")
        llm = label.endswith("_llm")
        if llm:
            label = label.removesuffix("_llm")
        bucket = found.setdefault(label, {})
        for row in _read_score_jsonl(path):
            key = (row["model"], row["item_id"])
            current = bucket.setdefault(key, {})
            if llm:
                current.update(
                    {name: value for name, value in row["metrics"].items() if name.startswith("llm_")}
                )
            else:
                current.update(row["metrics"])
    return {
        label: [
            {"model": model, "item_id": item_id, "metrics": metrics}
            for (model, item_id), metrics in rows.items()
        ]
        for label, rows in found.items()
    }


def _means_from_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        bucket = grouped.setdefault(row["model"], {})
        for name, value in row["metrics"].items():
            bucket.setdefault(name, []).append(value)
    return {
        model: {name: sum(values) / len(values) for name, values in metrics.items() if values}
        for model, metrics in grouped.items()
    }


def article_places(
    news_root: Path,
    metric: str,
    set_name: str,
) -> dict[str, dict[str, float]]:
    """item_id -> checkpoint -> score, for one preference set and one metric."""
    table: dict[str, dict[str, float]] = {}
    for label, rows in saved_score_rows(news_root).items():
        for row in rows:
            if row["model"] != set_name:
                continue
            value = row["metrics"].get(metric)
            if value is None:
                continue
            table.setdefault(row["item_id"], {})[label] = value
    return table


def read_means_csv(news_root: Path, label: str, *, llm: bool = False) -> dict[str, dict[str, float]]:
    """Parse a held-out means CSV into model → metric → value."""
    name = f"{label}_llm_means.csv" if llm else f"{label}_means.csv"
    path = dpo_scores_root(news_root) / name
    if not path.is_file():
        return {}
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) < 2:
        return {}
    header = lines[0].split(",")
    table: dict[str, dict[str, float]] = {}
    for line in lines[1:]:
        cells = line.split(",")
        table[cells[0]] = {
            header[index]: float(cells[index]) for index in range(1, len(header))
        }
    return table
