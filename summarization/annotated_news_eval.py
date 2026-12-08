"""PrefSum evaluation port: scores, means, inventory, LLM explain.

Injected as ``PrefSumContracts.evaluation`` (may share the data module facade).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uqlab.summarization.metrics import alias_to_key, looks_complete, repair_display_text
from uqlab.summarization.annotated_news_paths import (
    CHECKPOINT_SET_NAMES,
    dpo_pairs_root,
    dpo_scores_root,
    list_facets,  # PrefSumEvalContract surface
    _overlap_pct,
)
from uqlab.summarization._annotated_pair_data import (
    list_checkpoint_runs,
    load_article_split,
    pair_file_item_ids,
    resolve_pairs_path,
)




def checkpoint_test_overlap(
    news_root: Path,
    checkpoint: str,
    set_name: str,
) -> dict[str, Any]:
    """How much of the held-out test set appears in this checkpoint's training pairs.

    Held-out full / size-matched runs should be 0%. All-data pair files overlap a
    large share of the test articles (those ids were trained on, then scored again).
    """
    test = load_article_split(news_root).get("test") or set()
    empty = {
        "checkpoint": checkpoint,
        "set_name": set_name,
        "test_size": len(test),
        "train_size": 0,
        "train_ids": set(),
        "overlap_count": 0,
        "overlap_pct": 0.0,
        "leaked_ids": set(),
        "pairs_path": None,
        "clean": True,
    }
    runs = {run["label"]: run for run in list_checkpoint_runs(news_root)}
    run = runs.get(checkpoint)
    pairs_path = None
    if run is not None:
        pairs_path = resolve_pairs_path(
            news_root, (run.get("pairs_paths") or {}).get(set_name)
        )
    elif checkpoint == "all_data_20step":
        # Legacy root adapters trained on the unsplit all-data pair files.
        pairs_path = resolve_pairs_path(
            news_root, str(dpo_pairs_root(news_root) / f"{set_name}.jsonl")
        )
    train_ids = pair_file_item_ids(pairs_path)
    leaked = train_ids & test if test else set()
    return {
        "checkpoint": checkpoint,
        "set_name": set_name,
        "test_size": len(test),
        "train_size": len(train_ids),
        "train_ids": train_ids,
        "overlap_count": len(leaked),
        "overlap_pct": (100.0 * len(leaked) / len(test)) if test else 0.0,
        "leaked_ids": leaked,
        "pairs_path": pairs_path,
        "clean": len(leaked) == 0,
    }




def scored_summary(
    news_root: Path,
    checkpoint: str,
    model: str,
    item_id: str,
) -> dict[str, Any] | None:
    """One generated summary + metrics from a score jsonl."""
    root = dpo_scores_root(news_root)
    paths = [root / f"{checkpoint}.jsonl", root / f"{checkpoint}_llm.jsonl"]
    found: dict[str, Any] | None = None
    metrics: dict[str, float] = {}
    for path in paths:
        if not path.is_file():
            continue
        llm = path.name.endswith("_llm.jsonl")
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if str(row.get("model")) != model or str(row.get("item_id")) != str(item_id):
                    continue
                numbers = _score_numbers(row)
                if llm:
                    metrics.update(
                        {name: value for name, value in numbers.items() if name.startswith("llm_")}
                    )
                else:
                    metrics.update(numbers)
                    summary = repair_display_text(row.get("summary") or "")
                    found = {
                        "checkpoint": checkpoint,
                        "model": model,
                        "item_id": str(item_id),
                        "summary": summary,
                        "complete": looks_complete(summary),
                    }
                break
    if found is None and not metrics:
        return None
    if found is None:
        found = {
            "checkpoint": checkpoint,
            "model": model,
            "item_id": str(item_id),
            "summary": "",
            "complete": False,
        }
    found["metrics"] = metrics
    return found




def _judge_slug(judge_model: str) -> str:
    return (judge_model or "default").replace("/", "_").replace(":", "_")




def coverage_explain_path(
    news_root: Path,
    checkpoint: str,
    model: str,
    item_id: str,
    *,
    judge_model: str = "qwen3.5:2b",
) -> Path:
    slug = _judge_slug(judge_model)
    return (
        dpo_scores_root(news_root)
        / "coverage_explain"
        / f"{checkpoint}__{model}__{item_id}__{slug}.json"
    )




def load_coverage_explain(
    news_root: Path,
    checkpoint: str,
    model: str,
    item_id: str,
    *,
    judge_model: str = "qwen3.5:2b",
) -> dict[str, Any] | None:
    """Load key-fact cache only when it was built with the same judge model."""
    path = coverage_explain_path(
        news_root, checkpoint, model, item_id, judge_model=judge_model
    )
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("llm_judge_model", judge_model) == judge_model:
            return payload
    # Legacy cache without judge in the filename.
    legacy = (
        dpo_scores_root(news_root)
        / "coverage_explain"
        / f"{checkpoint}__{model}__{item_id}.json"
    )
    if legacy.is_file():
        payload = json.loads(legacy.read_text(encoding="utf-8"))
        if payload.get("llm_judge_model") == judge_model:
            return payload
    return None




def saved_llm_judge_model(news_root: Path, checkpoint: str) -> str | None:
    """Judge model recorded in ``*_llm.jsonl`` for a checkpoint (first row)."""
    path = dpo_scores_root(news_root) / f"{checkpoint}_llm.jsonl"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            judge = row.get("llm_judge_model")
            if judge:
                return str(judge)
            break
    return None




def list_ollama_models(base_url: str = "http://127.0.0.1:11434") -> list[str]:
    """Local Ollama tags, or empty when the daemon is down."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=2) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return []
    names = [str(item.get("name") or "") for item in body.get("models") or []]
    return [name for name in names if name]




def explain_llm_coverage(
    news_root: Path,
    *,
    checkpoint: str,
    model: str,
    item_id: str,
    summary: str,
    article: str,
    judge_model: str = "qwen3.5:2b",
) -> dict[str, Any]:
    """Article key facts + which ones this summary covers (FeedSum C4). Cached on disk."""
    cached = load_coverage_explain(
        news_root, checkpoint, model, item_id, judge_model=judge_model
    )
    if cached is not None:
        return cached

    cache_dir = dpo_scores_root(news_root) / "coverage_explain"
    cache_dir.mkdir(parents=True, exist_ok=True)
    facts_path = cache_dir / f"article_{item_id}_facts__{_judge_slug(judge_model)}.json"
    align_path = coverage_explain_path(
        news_root, checkpoint, model, item_id, judge_model=judge_model
    )

    python = news_root / ".venv" / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(f"No project Python at {python}")
    payload = {
        "article": article,
        "summary": summary,
        "facts_path": str(facts_path),
        "out_path": str(align_path),
        "judge_model": judge_model,
    }
    payload_path = cache_dir / f"_request_{checkpoint}__{model}__{item_id}__{_judge_slug(judge_model)}.json"
    payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(news_root)
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    completed = subprocess.run(
        [
            str(python),
            "-c",
            "import json, sys\n"
            "from pathlib import Path\n"
            "from features.paths import ProjectPaths\n"
            "from features.llm_metrics import extract_key_facts, explain_llm_coverage\n"
            "req = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
            "paths = ProjectPaths(Path(sys.argv[2]))\n"
            "judge = req.get('judge_model') or 'qwen3.5:2b'\n"
            "facts_path = Path(req['facts_path'])\n"
            "if facts_path.is_file():\n"
            "    blob = json.loads(facts_path.read_text(encoding='utf-8'))\n"
            "    key_facts = blob.get('key_facts') or []\n"
            "    if blob.get('llm_judge_model') and blob.get('llm_judge_model') != judge:\n"
            "        key_facts = []\n"
            "else:\n"
            "    key_facts = []\n"
            "if not key_facts:\n"
            "    key_facts = extract_key_facts(req['article'], paths, model=judge)\n"
            "    facts_path.write_text(json.dumps({'key_facts': key_facts, 'llm_judge_model': judge}, ensure_ascii=False, indent=2), encoding='utf-8')\n"
            "result = explain_llm_coverage(req['summary'], req['article'], paths, key_facts=key_facts, model=judge)\n"
            "Path(req['out_path']).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')\n"
            "print(json.dumps({'ok': True, 'covered': len(result.get('covered') or []), 'total': len(result.get('key_facts') or []), 'judge': judge}))\n",
            str(payload_path),
            str(news_root),
        ],
        cwd=str(news_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    payload_path.unlink(missing_ok=True)
    if completed.returncode != 0 or not align_path.is_file():
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(detail or f"coverage explain failed ({completed.returncode})")
    return json.loads(align_path.read_text(encoding="utf-8"))




def _score_numbers(row: dict[str, Any]) -> dict[str, float]:
    names = alias_to_key()
    numbers: dict[str, float] = {}
    for key, value in row.items():
        name = names.get(key)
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




def set_means_by_checkpoint(
    news_root: Path,
    metric: str,
) -> dict[str, dict[str, float]]:
    """checkpoint → adapter (preference set or base) → mean of one metric on the test articles."""
    bucket: dict[str, dict[str, list[float]]] = {}
    for label, rows in saved_score_rows(news_root).items():
        for row in rows:
            value = row["metrics"].get(metric)
            if value is None or value != value:
                continue
            bucket.setdefault(label, {}).setdefault(row["model"], []).append(value)
    return {
        label: {model: sum(values) / len(values) for model, values in models.items()}
        for label, models in bucket.items()
    }




def adapter_order(names: set[str] | list[str]) -> list[str]:
    """Prefer base, then the known preference sets, then anything else."""
    preferred = ("base", *CHECKPOINT_SET_NAMES)
    seen = set(names)
    ordered = [name for name in preferred if name in seen]
    ordered.extend(sorted(seen - set(ordered)))
    return ordered




def checkpoints_with_metric(news_root: Path, metric: str) -> list[str]:
    """Checkpoint labels that have at least one saved score for ``metric``."""
    found: list[str] = []
    for label, rows in saved_score_rows(news_root).items():
        if any(metric in row["metrics"] for row in rows):
            found.append(label)
    return sorted(found)




def items_scored_on_checkpoints(
    news_root: Path,
    metric: str,
    left: str,
    right: str,
) -> list[str]:
    """Test article ids scored under ``metric`` on both checkpoints (any adapter)."""
    left_ids: set[str] = set()
    right_ids: set[str] = set()
    for label, rows in saved_score_rows(news_root).items():
        if label not in {left, right}:
            continue
        for row in rows:
            if metric not in row["metrics"]:
                continue
            if label == left:
                left_ids.add(row["item_id"])
            else:
                right_ids.add(row["item_id"])
    shared = left_ids & right_ids
    return sorted(shared, key=lambda item: (int(item) if item.isdigit() else 10**12, item))




def article_adapter_scores(
    news_root: Path,
    checkpoint: str,
    item_id: str,
    metric: str,
) -> dict[str, float]:
    """adapter → metric value for one article in one checkpoint."""
    target = str(item_id)
    scores: dict[str, float] = {}
    for row in saved_score_rows(news_root).get(checkpoint) or []:
        if row["item_id"] != target:
            continue
        value = row["metrics"].get(metric)
        if value is None or value != value:
            continue
        scores[row["model"]] = value
    return scores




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




def _score_stem_from_filename(name: str) -> str | None:
    """Map a dpo_scores filename to its score label (without _means / _llm / .ext)."""
    if name.endswith("_lexical_eval.log") or name.endswith("_llm_eval.log"):
        return None
    if name.endswith(".log"):
        return None
    stem = Path(name).stem
    if stem.endswith("_llm_means"):
        return stem.removesuffix("_llm_means")
    if stem.endswith("_means"):
        return stem.removesuffix("_means")
    if stem.endswith("_llm"):
        return stem.removesuffix("_llm")
    if Path(name).suffix == ".jsonl":
        return stem
    return None




def list_score_artifacts(news_root: Path) -> list[dict[str, Any]]:
    """Saved score labels under ``outputs/dpo_scores`` (jsonl / means), newest first."""
    return [
        item
        for item in list_eval_inventory(news_root)
        if item.get("has_jsonl") or item.get("has_means") or item.get("has_llm_means")
    ]




def list_eval_inventory(news_root: Path) -> list[dict[str, Any]]:
    """Saved + in-progress evals under ``outputs/dpo_scores`` (includes log-only runs)."""
    root = dpo_scores_root(news_root)
    if not root.is_dir():
        return []
    by_label: dict[str, dict[str, Any]] = {}

    def _ensure(label: str) -> dict[str, Any]:
        return by_label.setdefault(
            label,
            {
                "label": label,
                "mtime": 0.0,
                "has_jsonl": False,
                "has_means": False,
                "has_llm_means": False,
                "has_log": False,
                "running": False,
                "is_insample_leak": "insample_LEAK" in label,
            },
        )

    for path in root.iterdir():
        if not path.is_file():
            continue
        name = path.name
        if name.endswith("_lexical_eval.log") or name.endswith("_llm_eval.log"):
            kind = "llm" if name.endswith("_llm_eval.log") else "lexical"
            label = name.removesuffix(f"_{kind}_eval.log")
            entry = _ensure(label)
            entry["mtime"] = max(float(entry["mtime"]), path.stat().st_mtime)
            entry["has_log"] = True
            status = eval_log_status(news_root, label, kind=kind)
            entry["running"] = bool(entry.get("running") or status.get("running"))
            if status.get("tail"):
                entry["log_tail"] = status["tail"]
            continue
        label = _score_stem_from_filename(name)
        if not label:
            continue
        entry = _ensure(label)
        entry["mtime"] = max(float(entry["mtime"]), path.stat().st_mtime)
        if path.suffix == ".jsonl" and not name.endswith("_llm.jsonl"):
            entry["has_jsonl"] = True
        if name == f"{label}_means.csv":
            entry["has_means"] = True
        if name == f"{label}_llm_means.csv":
            entry["has_llm_means"] = True
        if name == f"{label}_llm.jsonl":
            entry["has_jsonl"] = True
    found = [
        item
        for item in by_label.values()
        if item["has_jsonl"]
        or item["has_means"]
        or item["has_llm_means"]
        or item["has_log"]
    ]
    found.sort(key=lambda item: (0 if item.get("running") else 1, -item["mtime"]))
    for item in found:
        item["modified"] = datetime.fromtimestamp(item["mtime"]).strftime("%Y-%m-%d %H:%M")
        bits = []
        if item.get("running"):
            bits.append("running")
        elif item.get("has_means") or item.get("has_llm_means") or item.get("has_jsonl"):
            bits.append("saved")
        elif item.get("has_log"):
            bits.append("log only")
        if item.get("is_insample_leak"):
            bits.append("LEAK")
        kinds = []
        if item.get("has_means") or (
            item.get("has_jsonl") and not item.get("has_llm_means")
        ):
            kinds.append("lexical")
        if item.get("has_llm_means"):
            kinds.append("llm")
        if kinds:
            bits.append("+".join(kinds))
        item["status"] = " · ".join(bits) if bits else "?"
    return found



def score_labels_for_checkpoint(news_root: Path, checkpoint: str) -> list[str]:
    """Preferred score labels for a train checkpoint (fair first, then insample LEAK)."""
    # Bare label = val bake-off; ``_test`` = 85-article held-out test (eval_heldout --split test).
    ordered: list[str] = [checkpoint, f"{checkpoint}_test"]
    for split in ("val", "test"):
        ordered.append(f"{checkpoint}_insample_LEAK_{split}")
    root = dpo_scores_root(news_root)
    if root.is_dir():
        for path in root.glob(f"{checkpoint}_insample_LEAK_*"):
            label = _score_stem_from_filename(path.name)
            if label and label not in ordered:
                ordered.append(label)
        test_label = f"{checkpoint}_test"
        if any(root.glob(f"{test_label}*")) and test_label not in ordered:
            ordered.append(test_label)
    # Prefer labels that actually have artifacts first for UI defaults.
    present = {item["label"] for item in list_score_artifacts(news_root)}
    with_data = [name for name in ordered if name in present]
    without = [name for name in ordered if name not in present]
    return with_data + without




def _has_means_for_checkpoint(news_root: Path, label: str, *, llm: bool) -> bool:
    for candidate in score_labels_for_checkpoint(news_root, label):
        means = read_means_csv(news_root, candidate, llm=llm)
        if means:
            return True
        rows = saved_score_rows(news_root).get(candidate) or []
        if not rows:
            continue
        if llm:
            if any(any(k.startswith("llm_") for k in row["metrics"]) for row in rows):
                return True
        else:
            return True
    return False




def means_for_score_label(news_root: Path, label: str) -> dict[str, dict[str, float]]:
    """Adapter → metrics means for one score artifact label (jsonl preferred, else CSV)."""
    rows = saved_score_rows(news_root).get(label) or []
    if rows:
        return _means_from_rows(rows)
    rename = {
        "coverage": "lexical_coverage",
        "faithfulness_proxy": "lexical_faithfulness",
        "f_score": "lexical_f_score",
    }
    merged: dict[str, dict[str, float]] = {}
    for model, metrics in read_means_csv(news_root, label, llm=False).items():
        merged[model] = {rename.get(name, name): value for name, value in metrics.items()}
    for model, metrics in read_means_csv(news_root, label, llm=True).items():
        merged.setdefault(model, {}).update(metrics)
    return merged




def eval_progress_from_log(tail_or_text: str) -> str | None:
    """Best-effort ``adapter i/n`` line from an eval log (for interim UI)."""
    import re

    progress = None
    for line in tail_or_text.replace("\r", "\n").splitlines():
        match = re.search(r"scoring\s+(\S+)\s+(\d+)/(\d+)\s+item", line)
        if match:
            progress = f"{match.group(1)} {match.group(2)}/{match.group(3)}"
            continue
        match = re.search(r"partial means · (\S+) (\d+)/(\d+)", line)
        if match:
            progress = f"{match.group(1)} {match.group(2)}/{match.group(3)} · interim means"
    return progress




def eval_log_status(news_root: Path, score_tag: str, *, kind: str = "lexical") -> dict[str, Any]:
    """Whether a matching eval log is present / recently active for ``score_tag``."""
    path = dpo_scores_root(news_root) / f"{score_tag}_{kind}_eval.log"
    if not path.is_file():
        return {"exists": False, "path": path, "running": False, "tail": ""}
    age = time.time() - path.stat().st_mtime
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [line.strip() for line in text.replace("\r", "\n").splitlines() if line.strip()]
    done = any(
        line.startswith("wrote ") or "means →" in line or line.startswith("saved means")
        for line in lines[-20:]
    )
    tail = "\n".join(lines[-8:])
    return {
        "exists": True,
        "path": path,
        "running": age < 180 and not done,
        "age_s": age,
        "tail": tail,
        "progress": eval_progress_from_log("\n".join(lines[-40:])),
        "done": done,
    }


def means_for_checkpoint(
    news_root: Path, checkpoint: str
) -> dict[str, dict[str, float]]:
    """Adapter → metrics for ``checkpoint`` (fair scores, else newest insample LEAK)."""
    for label in score_labels_for_checkpoint(news_root, checkpoint):
        means = means_for_score_label(news_root, label)
        if means:
            return means
    return {}


def start_checkpoint_evaluation(
    news_root: Path,
    checkpoint: str,
    *,
    llm: bool = False,
    allow_leak: bool = False,
    split: str = "val",
    metric: str | None = None,
) -> str:
    """Background ``eval_heldout`` for one checkpoint (fair or in-sample LEAK).

    ``metric``: ``bert`` (default offline) | ``llm`` | ``lexical``.
    ``llm=True`` keeps the old call shape (same as ``metric="llm"``).
    """
    from uqlab.summarization._annotated_pair_data import (
        article_split_info,
        list_checkpoint_runs,
    )
    from uqlab.summarization.annotated_news_training import _track_job

    python = news_root / ".venv" / "bin" / "python"
    script = news_root / "scripts" / "eval_heldout.py"
    if not python.is_file() or not script.is_file():
        raise FileNotFoundError("eval_heldout.py is not next to the news project venv")
    if split not in {"val", "test"}:
        raise ValueError(f"split must be val or test, got {split!r}")
    kind = metric or ("llm" if llm else "bert")
    if kind not in {"bert", "llm", "lexical"}:
        raise ValueError(f"metric must be bert|llm|lexical, got {kind!r}")
    split_info = article_split_info(news_root)
    if not split_info.exists:
        raise RuntimeError(
            "No frozen `outputs/dpo_splits/article_split.json`. "
            "PrefSum §0 must Apply & freeze a split before leakage-aware eval."
        )
    runs = {run["label"]: run for run in list_checkpoint_runs(news_root)}
    run = runs.get(checkpoint) or {}
    is_leak = run.get("held_out_eval_ok") is False
    if is_leak and not allow_leak:
        raise RuntimeError(
            f"LEAK: `{checkpoint}` trained on all_data (val/test pairs in train). "
            "Fair held-out eval is disabled. Retrain on `held_out/full`, "
            "or start in-sample scoring with allow_leak (PrefSum §4 curiosity)."
        )
    if allow_leak and not is_leak:
        raise RuntimeError(
            "allow_leak is only for LEAK / all_data checkpoints — "
            "this run is already clean for held-out scoring."
        )
    scores = dpo_scores_root(news_root)
    scores.mkdir(parents=True, exist_ok=True)
    score_tag = (
        f"{checkpoint}_insample_LEAK_{split}" if allow_leak else checkpoint
    )
    log_path = scores / f"{score_tag}_{kind}_eval.log"
    command = [
        str(python),
        str(script),
        "--run",
        checkpoint,
        "--split",
        split,
    ]
    if allow_leak:
        command.append("--allow-leak")
    if kind == "llm":
        command.append("--llm")
        if (scores / f"{score_tag}.jsonl").is_file():
            command.append("--rescore")
    elif kind == "lexical":
        command.append("--lexical-only")
    else:
        # bert: rescore saved summaries when present (no regeneration)
        if (scores / f"{score_tag}.jsonl").is_file():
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
    label_txt = f"{score_tag} {kind}" + (" LEAK" if allow_leak else "")
    _track_job(
        news_root,
        {
            "pid": process.pid,
            "kind": "eval",
            "label": label_txt,
            "log": str(log_path),
            "total_steps": 0,
        },
    )
    prefix = "Started in-sample LEAK" if allow_leak else "Started"
    return f"{prefix} {kind} evaluation (pid {process.pid}). Log: {log_path.name}"


# --- §4 compare: preference-pair / article lookup (display) -----------------


def _pair_row(row: dict[str, Any]) -> dict[str, Any]:
    chosen = repair_display_text(row.get("chosen") or "")
    rejected = repair_display_text(row.get("rejected") or "")
    return {
        "item_id": str(row.get("item_id")),
        "chosen_model": row.get("chosen_model"),
        "rejected_model": row.get("rejected_model"),
        "chosen": chosen,
        "rejected": rejected,
        "article": repair_display_text(row.get("article") or ""),
        "chosen_complete": looks_complete(chosen),
        "rejected_complete": looks_complete(rejected),
    }


def pair_by_item_id(path: Path, item_id: str) -> dict[str, Any] | None:
    """One preference pair for ``item_id``, or None."""
    if not path.is_file():
        return None
    target = str(item_id)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("item_id")) == target:
                return _pair_row(row)
    return None


def find_preference_pair(
    news_root: Path,
    set_name: str,
    item_id: str,
    preferred: Path | None = None,
) -> tuple[dict[str, Any] | None, Path | None]:
    """§4 compare: chosen/rejected for an article id from preference jsonls."""
    from uqlab.summarization.annotated_news_paths import pair_source_dirs

    candidates: list[Path] = []
    if preferred is not None:
        candidates.append(preferred)
    for directory in pair_source_dirs(news_root):
        candidates.append(directory / f"{set_name}.jsonl")
    candidates.append(dpo_pairs_root(news_root) / f"{set_name}.jsonl")
    seen: set[str] = set()
    for path in candidates:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        pair = pair_by_item_id(path, item_id)
        if pair is not None:
            return pair, path
    return None, None


def article_by_id(news_root: Path, item_id: str) -> str:
    """§4 compare: article body from annotations_clean.jsonl."""
    path = news_root / "data" / "annotations_clean.jsonl"
    if not path.is_file():
        return ""
    target = str(item_id)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("item_id")) == target:
                return repair_display_text(str(row.get("article") or ""))
    return ""
