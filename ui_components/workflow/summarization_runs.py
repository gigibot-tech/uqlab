"""PrefSum: one checkpoint, the preference files it trained on, one pair."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from uqlab.summarization.annotated_news import (
    METRIC_NAMES,
    PreferenceDataset,
    annotated_news_root,
    article_places,
    list_checkpoint_runs,
    continue_and_evaluate,
    list_pair_sources,
    preview_pairs,
    resolve_pairs_path,
    start_training,
    suggested_extra_steps,
)


def _news_root() -> Path | None:
    try:
        return annotated_news_root()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return None


_METRIC_ORDER = (
    "lexical_coverage",
    "lexical_faithfulness",
    "lexical_f_score",
    "llm_coverage",
    "llm_faithfulness",
    "sentences",
    "words",
)


def _means_frame(table: dict[str, dict[str, float]]) -> pd.DataFrame | None:
    if not table:
        return None
    frame = pd.DataFrame(table).T
    for name in ("llm_coverage", "llm_faithfulness"):
        if name not in frame.columns:
            frame[name] = pd.NA
    ordered = [name for name in _METRIC_ORDER if name in frame.columns]
    extra = [name for name in frame.columns if name not in ordered]
    return frame[ordered + extra]


def _place_frame(table: dict[str, dict[str, float]]) -> pd.DataFrame:
    """One row per test article. Checkpoint columns are scores. Best is its own column."""
    checkpoints = sorted({name for scores in table.values() for name in scores})
    records = []
    for item_id, scores in table.items():
        values = [scores[name] for name in checkpoints if name in scores]
        record = {"item": item_id, "best": max(values) if values else float("nan")}
        for name in checkpoints:
            record[name] = scores.get(name, float("nan"))
        records.append(record)
    frame = pd.DataFrame(records).sort_values("best", ascending=False)
    return frame.set_index("item")


def _paint_places(frame: pd.DataFrame):
    score_cols = [name for name in frame.columns if name != "best"]
    return (
        frame.style.format("{:.3f}", na_rep="—")
        .background_gradient(subset=score_cols, axis=1, cmap="RdYlGn")
    )


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _step_lines(steps_dir: str) -> int:
    folder = Path(steps_dir)
    if not folder.is_dir():
        return 0
    done = 0
    for path in folder.glob("*.jsonl"):
        done += sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return done


def _log_lines(path: str) -> list[str]:
    file = Path(path)
    if not file.is_file():
        return []
    text = file.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    return [line.strip() for line in text.splitlines() if line.strip()]


def _log_tail(path: str, limit: int = 12) -> str:
    return "\n".join(_log_lines(path)[-limit:])


def _bar_from_line(line: str) -> tuple[float, str] | None:
    parts = line.split()
    for part in parts:
        if "/" not in part:
            continue
        current, whole = part.split("/", 1)
        if current.isdigit() and whole.isdigit() and int(whole) > 0:
            return min(int(current) / int(whole), 1.0), line
    return None


def _job_progress(job: dict) -> tuple[float, str]:
    label = job.get("label") or "run"
    lines = _log_lines(job.get("log") or "")
    total = int(job.get("total_steps") or 0)
    done = _step_lines(job["steps_dir"]) if job.get("steps_dir") else 0
    if total > 0 and done > 0:
        fraction = min(done / total, 1.0)
        text = f"{label} — training step {done}/{total}"
        if job.get("kind") == "continue" and done >= total:
            text = f"{label} — training finished, scoring test articles"
            fraction = 0.75
        return fraction, text
    for line in reversed(lines):
        parsed = _bar_from_line(line)
        if parsed is None:
            continue
        if line.startswith(("scoring ", "llm judge ")) or "|" in line:
            fraction, detail = parsed
            return fraction, f"{label} — {detail}"
    if lines:
        return 0.0, f"{label} — {lines[-1][:160]}"
    return 0.0, f"{label} — waiting for the log"


def _current_jobs(news: Path) -> list[dict]:
    jobs: list[dict] = []
    seen: set[str] = set()
    tracked = news / "outputs" / "dpo_logs" / "prefsum_job.json"
    if tracked.is_file():
        job = json.loads(tracked.read_text(encoding="utf-8"))
        seen.add(str(job.get("log")))
        jobs.append(job)
    folders = (news / "outputs" / "dpo_logs", news / "outputs" / "dpo_scores")
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.log"), key=lambda item: item.stat().st_mtime, reverse=True):
            if str(path) in seen:
                continue
            if path.stat().st_mtime < __import__("time").time() - 6 * 3600:
                continue
            jobs.append(
                {
                    "pid": 0,
                    "kind": "log",
                    "label": path.stem,
                    "log": str(path),
                    "total_steps": 0,
                }
            )
    return jobs


def _render_current_runs(news: Path) -> None:
    header, refresh = st.columns([4, 1])
    header.markdown("**Current runs**")
    if refresh.button("Refresh"):
        st.rerun()
    jobs = _current_jobs(news)
    if not jobs:
        st.caption("No training or evaluation running.")
        return
    for job in jobs:
        alive = _pid_alive(int(job.get("pid") or 0))
        fraction, text = _job_progress(job)
        tail = _log_tail(job.get("log") or "", 8)
        failed = (not alive) and ("Traceback" in tail or "No space left" in tail or "Error" in tail)
        if alive:
            state = "running"
        elif failed:
            state = "error"
            text = f"{job.get('label')} — stopped"
        else:
            state = "complete"
        with st.status(text, state=state, expanded=alive):
            st.progress(fraction, text=text)
            if tail:
                st.code(tail, language="text")


def render_summarization_runs() -> None:
    st.title("PrefSum")
    st.caption("Pick a DPO checkpoint. See the preference file it trained on, then one pair.")

    news = _news_root()
    if news is None:
        return

    st.markdown("**Create a training run**")
    sources = list_pair_sources(news)
    if not sources:
        st.warning("No preference-set folders under outputs/dpo_pairs.")
    else:
        with st.form("create_run"):
            source_label = st.selectbox(
                "Preference files",
                [item["label"] for item in sources],
            )
            step_col, rate_col = st.columns(2)
            steps = step_col.number_input("Steps", min_value=1, value=200, step=10)
            learning_rate = rate_col.number_input(
                "Learning rate", min_value=1e-6, value=5e-5, format="%.6f"
            )
            create = st.form_submit_button("Start training")
        if create:
            source = next(item for item in sources if item["label"] == source_label)
            try:
                st.success(start_training(news, Path(source["path"]), int(steps), float(learning_rate)))
            except Exception as exc:
                st.error(str(exc))

    runs = list_checkpoint_runs(news)
    st.markdown("**Preference dataset**")
    if not sources:
        st.info("No preference-set folders yet.")
        picked_set = None
    else:
        dataset_source = st.selectbox(
            "Pair folder",
            [item["label"] for item in sources],
            key="dataset_folder",
        )
        folder = next(item for item in sources if item["label"] == dataset_source)
        set_names = list(folder["counts"])
        picked_set = st.selectbox("Preference set", set_names, key="dataset_set")
        pair_file = Path(folder["path"]) / f"{picked_set}.jsonl"
        st.write(f"**{picked_set}** — {folder['counts'][picked_set]} training pairs")
        st.caption(pair_file.resolve().relative_to(news.resolve()).as_posix())
        with st.expander("Register this pair file as the MLflow dataset"):
            if not runs:
                st.info("Train a checkpoint first. Registration attaches this file to a checkpoint run.")
            else:
                register_labels = [item["label"] for item in runs]
                register_label = st.selectbox(
                    "Checkpoint to attach it to",
                    register_labels,
                    key="register_checkpoint",
                )
                st.write(
                    f"Attaches `{picked_set}.jsonl` from `{dataset_source}` "
                    f"to the MLflow run `{register_label}`."
                )
                if st.button(f"Register {picked_set}.jsonl"):
                    try:
                        st.success(
                            PreferenceDataset(
                                name=picked_set,
                                path=pair_file,
                                pairs=folder["counts"][picked_set],
                                checkpoint=register_label,
                            ).register(news)
                        )
                    except Exception as exc:
                        st.error(str(exc))

    st.markdown("**Checkpoint**")
    if not runs:
        st.warning(f"No checkpoints under `{news / 'outputs' / 'dpo_checkpoints'}`.")
        return

    labels = [
        f"{run['label']} — {run.get('max_steps') or '?'} steps, {len(run['sets'])} sets"
        for run in runs
    ]
    run = runs[labels.index(st.selectbox("Checkpoint", labels))]
    current_steps = int(run.get("max_steps") or 0)
    suggested = suggested_extra_steps(current_steps)
    rate = float(run.get("learning_rate") or 5e-5)
    extra = st.number_input(
        "Additional steps",
        min_value=1,
        value=suggested,
        step=10,
        key=f"extra-{run['label']}",
    )
    if current_steps >= 200:
        st.caption(
            f"Suggested {suggested} more steps. This run is already {current_steps} steps "
            f"at learning rate {rate:g}. Another block of the same length, same rate, "
            f"then evaluation. New checkpoint: `{run['label']}_plus{int(extra)}`."
        )
    else:
        st.caption(
            f"Suggested {suggested} more steps so this run reaches 200, "
            f"at the same learning rate {rate:g}. Then evaluation. "
            f"New checkpoint: `{run['label']}_plus{int(extra)}`."
        )
    if st.button("Continue, then evaluate"):
        try:
            st.success(continue_and_evaluate(news, run["label"], int(extra), rate))
        except Exception as exc:
            st.error(str(exc))
    _render_current_runs(news)

    set_options = run["sets"]
    set_index = set_options.index(picked_set) if picked_set in set_options else 0
    set_name = st.selectbox("Preference set", set_options, index=set_index)
    pair_path = resolve_pairs_path(news, (run.get("pairs_paths") or {}).get(set_name))
    if pair_path is None:
        st.info("This set has no pair file next to the current project.")
        return

    dataset = PreferenceDataset(
        name=set_name,
        path=pair_path,
        pairs=(run.get("pair_counts") or {}).get(set_name),
        checkpoint=run["label"],
    )
    st.markdown("**Evaluation**")
    word_col, judge_col = st.columns(2)
    if word_col.button("Run word-overlap evaluation"):
        try:
            st.success(dataset.start_evaluation(news, llm=False))
        except Exception as exc:
            st.error(str(exc))
    if judge_col.button("Run LLM-judge evaluation"):
        try:
            st.success(dataset.start_evaluation(news, llm=True))
        except Exception as exc:
            st.error(str(exc))
    st.caption(
        "Word overlap is lexical coverage, lexical faithfulness, and their F-score. "
        "llm_coverage and llm_faithfulness are the FeedSum judge, 1–5, "
        "not the lexical overlap columns. Empty cells mean that judge has not finished."
    )

    scores = dataset.evaluation(news)
    if scores:
        st.dataframe(_means_frame(scores), width="stretch")
    else:
        st.warning("No saved evaluation for this checkpoint yet.")

    st.markdown(f"**{dataset.name} across checkpoints**")
    metric_names = [name for name in _METRIC_ORDER if name in set(METRIC_NAMES.values())]
    metric_col, switch_col = st.columns([2, 1])
    metric = metric_col.selectbox("Metric", metric_names)
    per_article = switch_col.toggle("Each test article", value=False)
    places = article_places(news, metric, dataset.name)
    if not places:
        st.info("No saved scores for this metric yet.")
    elif not per_article:
        by_checkpoint: dict[str, list[float]] = {}
        for scores in places.values():
            for checkpoint, value in scores.items():
                by_checkpoint.setdefault(checkpoint, []).append(value)
        averages = {
            checkpoint: sum(values) / len(values)
            for checkpoint, values in by_checkpoint.items()
        }
        best = max(averages.values())
        frame = pd.DataFrame(
            [
                {"checkpoint": name, "average": value, "best": best}
                for name, value in sorted(averages.items(), key=lambda item: item[1], reverse=True)
            ]
        ).set_index("checkpoint")
        st.caption("Average on the test articles. Higher is greener. Best is the highest average.")
        st.dataframe(
            frame.style.format("{:.3f}").background_gradient(subset=["average"], cmap="RdYlGn"),
            width="stretch",
        )
    else:
        frame = _place_frame(places)
        st.caption("One row per test article. Higher is greener. Best is the highest saved score.")
        st.dataframe(_paint_places(frame), width="stretch")

    shown = preview_pairs(pair_path, limit=1)
    if not shown:
        st.info("The pair file is empty.")
    else:
        pair = shown[0]
        st.markdown(
            f"Article `{pair['item_id']}` · "
            f"chosen `{pair['chosen_model']}` · rejected `{pair['rejected_model']}`"
        )
        chosen, rejected = st.columns(2)
        chosen.markdown("**Chosen**")
        chosen.write(pair["chosen"])
        rejected.markdown("**Rejected**")
        rejected.write(pair["rejected"])
        with st.expander("Article"):
            st.write(pair["article"])
