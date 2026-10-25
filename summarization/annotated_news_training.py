"""PrefSum training launchers: train / continue / delete / download base models.

Split from ``annotated_news`` (catalog + scores). UI injects this as ``training`` port.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from uqlab.summarization.annotated_news import CHECKPOINT_SET_NAMES

# Smallest open instruct among PrefSum laptop picks (Gemma-2-2B is gated on HF).
DEFAULT_BASE_MODEL = "ibm-granite/granite-3.3-2b-instruct"


def _model_slug(base_model: str) -> str:
    """Short filesystem-safe tag from a Hugging Face repo id."""
    return (base_model or "model").split("/")[-1].replace(" ", "_")[:48]


def checkpoint_run_label(
    news_root: Path,
    pairs_dir: Path,
    steps: int,
    learning_rate: float,
    *,
    base_model: str = DEFAULT_BASE_MODEL,
) -> str:
    """Folder name under ``dpo_checkpoints`` — keeps path bits like ``seed_2``."""
    pairs_root = (news_root / "outputs" / "dpo_pairs").resolve()
    resolved = pairs_dir.resolve()
    try:
        relative = resolved.relative_to(pairs_root)
    except ValueError as exc:
        raise ValueError(f"{pairs_dir} is not under {pairs_root}") from exc
    if str(relative) in {".", ""}:
        slug = "all_data"
    else:
        # held_out/size_matched/seed_2 → held_out_size_matched_seed_2
        slug = str(relative).replace("\\", "/").replace("/", "_")
    # held_out/full has no folder seed — stamp the frozen article_split seed so runs
    # from different §0 freezes do not collide silently.
    if slug == "held_out_full":
        split_path = news_root / "outputs" / "dpo_splits" / "article_split.json"
        split_seed = "?"
        if split_path.is_file():
            try:
                split_seed = json.loads(split_path.read_text(encoding="utf-8")).get(
                    "seed", "?"
                )
            except (OSError, json.JSONDecodeError, TypeError):
                split_seed = "?"
        slug = f"held_out_full_splitseed{split_seed}"
    return f"{slug}_s{int(steps)}_lr{learning_rate:g}_{_model_slug(base_model)}"


def _hub_dir_to_repo_id(hub_dir: Path) -> str | None:
    name = hub_dir.name
    if not name.startswith("models--"):
        return None
    parts = name.split("--")
    if len(parts) < 3:
        return None
    return f"{parts[1]}/{'--'.join(parts[2:])}"


def _hub_repo_looks_trainable(hub_dir: Path) -> bool:
    """True when a cached HF repo has a transformers config (not only GGUF/templates)."""
    snapshots = hub_dir / "snapshots"
    if not snapshots.is_dir():
        return False
    for snap in snapshots.iterdir():
        if not snap.is_dir():
            continue
        config_path = snap / "config.json"
        if not config_path.is_file():
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if config.get("model_type") or config.get("architectures"):
            return True
    return False


def _hub_skip_reason(hub_dir: Path) -> str | None:
    """Why a cached hub folder is not offered as a DPO base model, or None if usable."""
    upper = hub_dir.name.upper()
    if "GGUF" in upper:
        return "GGUF quant — llama.cpp / Ollama style, not Transformers DPO"
    if "MLX" in upper:
        return "MLX quant — Apple MLX weights, not Transformers DPO"
    if "CHAT-TEMPLATES" in upper or "CHAT_TEMPLATES" in upper:
        return "chat templates only — no model weights"
    if not _hub_repo_looks_trainable(hub_dir):
        return "no transformers config.json / incomplete download"
    return None


def list_hub_cache_base_status() -> list[dict[str, Any]]:
    """Every models--* entry in the HF hub cache with trainable vs skip reason."""
    rows: list[dict[str, Any]] = []
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    if not hub.is_dir():
        return rows
    for path in sorted(hub.iterdir()):
        repo_id = _hub_dir_to_repo_id(path)
        if repo_id is None:
            continue
        reason = _hub_skip_reason(path)
        rows.append(
            {
                "repo_id": repo_id,
                "trainable": reason is None,
                "reason": reason or "transformers weights (usable for DPO)",
                "cache_dir": str(path),
            }
        )
    return rows


def list_cached_base_models(news_root: Path | None = None) -> list[str]:
    """Selectable bases: suggested bake-off list, then HF cache + checkpoint history."""
    found: list[str] = []
    for row in list_hub_cache_base_status():
        if row["trainable"]:
            found.append(str(row["repo_id"]))
    if news_root is not None:
        from uqlab.summarization.annotated_news import list_checkpoint_runs

        for run in list_checkpoint_runs(news_root):
            base = run.get("base_model")
            if base:
                found.append(str(base))
    ordered: list[str] = []
    for name in (*SUGGESTED_BASE_MODELS, DEFAULT_BASE_MODEL, *found):
        if name not in ordered:
            ordered.append(name)
    return ordered


# Same four for the val-article bake-off (Granite first = default / start here).
# Qwen3-1.7B is the official chat checkpoint (no separate -Instruct id).
# Ministral BF16 is listed for download; VL arch may need a newer transformers.
SUGGESTED_BASE_MODELS = (
    DEFAULT_BASE_MODEL,  # ibm-granite/granite-3.3-2b-instruct
    "HuggingFaceTB/SmolLM3-3B",
    "Qwen/Qwen3-1.7B",
    "mistralai/Ministral-3-3B-Instruct-2512-BF16",
)


def download_trainable_base_model(news_root: Path, repo_id: str) -> str:
    """Download a Transformers causal-LM repo into the HF hub cache (weights + config).

    Uses the annotated-news project venv. Does **not** download GGUF quants — those
    cannot be loaded by ``AutoModelForCausalLM`` / the DPO trainer.
    """
    repo = (repo_id or "").strip().strip("/")
    if not repo or "/" not in repo:
        raise ValueError("Enter a Hugging Face repo id like org/model-name")
    upper = repo.upper()
    if "GGUF" in upper or "MLX" in upper:
        raise ValueError(
            f"`{repo}` looks like a GGUF/MLX pack. Download a normal Transformers "
            "repo (safetensors + config.json), e.g. HuggingFaceTB/SmolLM2-360M-Instruct."
        )
    python = news_root / ".venv" / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(f"No project Python at {python}")
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from huggingface_hub import snapshot_download\n"
        "repo = sys.argv[1]\n"
        "path = Path(snapshot_download(repo_id=repo))\n"
        "cfg = path / 'config.json'\n"
        "if not cfg.is_file():\n"
        "    raise SystemExit(f'Downloaded {repo} but no config.json at {path}')\n"
        "data = json.loads(cfg.read_text())\n"
        "if not (data.get('model_type') or data.get('architectures')):\n"
        "    raise SystemExit(f'{repo} config.json is not a Transformers model config')\n"
        "print(path, flush=True)\n"
    )
    result = subprocess.run(
        [str(python), "-c", script, repo],
        cwd=str(news_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip() or f"exit {result.returncode}"
        raise RuntimeError(f"Download failed for `{repo}`: {detail[-2000:]}")
    return f"Downloaded `{repo}` into the Hugging Face cache."


def start_training(
    news_root: Path,
    pairs_dir: Path,
    steps: int,
    learning_rate: float,
    *,
    base_model: str = DEFAULT_BASE_MODEL,
) -> str:
    """Train one new checkpoint folder on the jsonl files in ``pairs_dir``."""
    names = [name for name in CHECKPOINT_SET_NAMES if (pairs_dir / f"{name}.jsonl").is_file()]
    if not names:
        raise FileNotFoundError(f"No preference jsonl files in {pairs_dir}")
    python = news_root / ".venv" / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(f"No project Python at {python}")
    model = base_model or DEFAULT_BASE_MODEL
    label = checkpoint_run_label(
        news_root, pairs_dir, int(steps), float(learning_rate), base_model=model
    )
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
            "base_model = sys.argv[7]\n"
            "paths = Data.load(news).paths\n"
            "config = DpoTrainConfig(\n"
            "    max_steps=int(sys.argv[4]), learning_rate=float(sys.argv[5]),\n"
            "    seed=0, base_model=base_model, torch_dtype='auto',\n"
            ")\n"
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
            model,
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
        f"Started {label} on {', '.join(names)} with `{model}` "
        f"(pid {process.pid}). Log: {log_path.name}"
    )


def delete_checkpoint(news_root: Path, label: str) -> None:
    """Remove one checkpoint folder and its log. Refuses the all-data root."""
    if not label or label == "all_data_20step" or "/" in label or label.startswith("."):
        raise ValueError(f"Refusing to delete {label!r}")
    root = (news_root / "outputs" / "dpo_checkpoints").resolve()
    target = (root / label).resolve()
    if target.parent != root or not target.is_dir():
        raise FileNotFoundError(label)
    shutil.rmtree(target)
    for extra in (
        news_root / "outputs" / "dpo_logs" / label,
        news_root / "outputs" / "dpo_logs" / f"{label}.log",
        news_root / "outputs" / "dpo_logs" / f"{label}_train.log",
    ):
        if extra.is_dir():
            shutil.rmtree(extra)
        elif extra.is_file():
            extra.unlink()


def cleanup_failed_continuations(news_root: Path) -> list[str]:
    """Delete unfinished ``_plus`` folders when the checkpoint they continued from is still there."""
    import re

    root = news_root / "outputs" / "dpo_checkpoints"
    if not root.is_dir():
        return []
    removed: list[str] = []
    for path in sorted(root.iterdir(), key=lambda item: len(item.name), reverse=True):
        match = re.fullmatch(r"(.+)_plus\d+", path.name)
        if match is None or not path.is_dir():
            continue
        parent = root / match.group(1)
        if not parent.is_dir():
            continue
        child_sets = {item.name for item in path.iterdir() if (item / "adapter").is_dir()}
        parent_sets = {item.name for item in parent.iterdir() if (item / "adapter").is_dir()}
        if not child_sets or child_sets >= parent_sets:
            continue
        log_path = news_root / "outputs" / "dpo_logs" / f"{path.name}.log"
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        failed = "Traceback" in log_text or "No space left" in log_text or "disk is full" in log_text
        if not failed:
            continue
        delete_checkpoint(news_root, path.name)
        removed.append(path.name)
    return removed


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
    set_names: list[str] | None = None,
    pairs_dir: Path | None = None,
) -> str:
    """More steps from the saved adapters, then word-overlap scoring and the LLM judge.

    ``pairs_dir`` is the PrefSum step-1 preference folder; when set, continue uses
    those jsonl files instead of the paths stored in run_meta.
    """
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
    names_arg = ",".join(set_names) if set_names else ""
    pairs_arg = str(pairs_dir) if pairs_dir is not None else ""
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
            "names = [n for n in sys.argv[6].split(',') if n] or None\n"
            "pairs_dir = Path(sys.argv[7]) if sys.argv[7] else None\n"
            "paths = Data.load(news).paths\n"
            "new_root = paths.dpo_checkpoints_dir / new_label\n"
            "config = DpoTrainConfig(\n"
            "    max_steps=int(sys.argv[4]), learning_rate=float(sys.argv[5]), seed=0\n"
            ")\n"
            "DpoTrainerRunner(paths, config).continue_run(\n"
            "    old_root, new_root, paths.dpo_logs_dir / new_label,\n"
            "    set_names=names, pairs_dir=pairs_dir,\n"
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
            names_arg,
            pairs_arg,
        ],
        cwd=str(news_root),
        env=env,
        stdout=log_path.open("a", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    if set_names is not None:
        n_sets = len(set_names)
    else:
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
    which = ", ".join(set_names) if set_names else "all adapters"
    data_note = f" on `{pairs_dir}`" if pairs_dir is not None else ""
    return (
        f"Continuing into {new_label} ({which}){data_note} for {int(extra_steps)} steps at lr "
        f"{learning_rate:g}, then word-overlap and LLM-judge evaluation "
        f"(pid {process.pid}). Log: {log_path.name}"
    )



def _track_job(news_root: Path, job: dict) -> None:
    path = news_root / "outputs" / "dpo_logs" / "prefsum_job.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(job), encoding="utf-8")


