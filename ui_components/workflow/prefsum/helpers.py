"""PrefSum helpers (tables, run progress, name align, small Streamlit widgets).

No page composition here — ``page.py`` reads top→bottom as UI components.
Domain: ``annotated_news`` (data/eval) + ``annotated_news_training``.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import streamlit as st

from uqlab.summarization.annotated_news import (
    adapter_order,
    annotated_news_root,
    checkpoint_test_overlap,
    set_means_by_checkpoint,
)
from uqlab.summarization.annotated_pair_data import ArticleSplit
from uqlab.summarization.metrics import METRICS, metric_keys, metric_labels
from uqlab.ui_components.workflow.prefsum.contracts import PrefSumContracts, PrefSumTrainingContract


# Re-export for the composition root (not a pass-through method — alias).
resolve_news_root = annotated_news_root


# =============================================================================
# ### Name alignment (adapters vs preference-set jsonl names)
# =============================================================================


@dataclass(frozen=True)
class NameAlignment:
    shared: list[str]
    only_adapters: list[str]
    only_sets: list[str]
    union: list[str]

    @property
    def mismatch(self) -> bool:
        return bool(self.only_adapters or self.only_sets)


def align_adapter_and_set_names(
    adapters: list[str],
    preference_sets: list[str],
) -> NameAlignment:
    left = [str(name) for name in adapters]
    right = [str(name) for name in preference_sets]
    only_adapters = sorted(set(left) - set(right))
    only_sets = sorted(set(right) - set(left))
    shared = [name for name in left if name in set(right)]
    union = list(dict.fromkeys([*left, *right]))
    return NameAlignment(
        shared=shared,
        only_adapters=only_adapters,
        only_sets=only_sets,
        union=union,
    )


def active_names_for_mode(
    alignment: NameAlignment,
    mode: Literal["intersection", "union"],
) -> list[str]:
    return alignment.shared if mode == "intersection" else alignment.union


# =============================================================================
# ### Score tables (pandas view-models for the UI)
# =============================================================================


def means_frame(table: dict[str, dict[str, float]]) -> pd.DataFrame | None:
    if not table:
        return None
    frame = pd.DataFrame(table).T
    frame = frame.reindex(adapter_order(list(frame.index)))
    for name in metric_keys():
        if name not in frame.columns:
            frame[name] = pd.NA
    ordered = [name for name in metric_keys() if name in frame.columns]
    extra = [name for name in frame.columns if name not in ordered]
    return frame[ordered + extra].rename(columns=metric_labels())


def sets_across_checkpoints_frame(
    news: Path,
    metric_key: str,
    *,
    append_dimension: bool = True,
) -> pd.DataFrame | None:
    """One row per checkpoint; columns = every scored adapter for this metric.

    Row index is ``{checkpoint} · {metric label}`` when ``append_dimension`` is on
    so multi-metric stacks stay unambiguous.
    """
    means = set_means_by_checkpoint(news, metric_key)
    if not means:
        return None
    adapters = adapter_order({name for scores in means.values() for name in scores})
    dim = metric_labels().get(metric_key, metric_key)
    rows = []
    for checkpoint, scores in means.items():
        probe = next(
            (name for name in adapters if name != "base" and name in scores),
            "faithfulness",
        )
        info = checkpoint_test_overlap(news, checkpoint, probe)
        label = f"{checkpoint} · {dim}" if append_dimension else checkpoint
        row = {
            "checkpoint": label,
            "test_overlap_%": info["overlap_pct"],
            "status": "clean" if info["clean"] else "LEAK",
        }
        for name in adapters:
            row[name] = scores.get(name, float("nan"))
        rows.append(row)
    rows.sort(
        key=lambda row: (
            0 if row["status"] == "clean" else 1,
            row["test_overlap_%"],
            -(
                row.get("faithfulness")
                if row.get("faithfulness") == row.get("faithfulness")
                else -1
            ),
        )
    )
    return pd.DataFrame(rows).set_index("checkpoint")


def sets_across_checkpoints_all_metrics_frame(news: Path) -> pd.DataFrame | None:
    """Stack every metric: rows = ``checkpoint · dimension``, columns = adapters."""
    frames: list[pd.DataFrame] = []
    for metric in METRICS:
        frame = sets_across_checkpoints_frame(news, metric.key, append_dimension=True)
        if frame is not None and not frame.empty:
            frames.append(frame)
    if not frames:
        return None
    combined = pd.concat(frames, axis=0)
    label_order = {metric.label: index for index, metric in enumerate(METRICS)}

    def _sort_key(name: object) -> tuple:
        text = str(name)
        if " · " in text:
            ckpt, dim = text.rsplit(" · ", 1)
        else:
            ckpt, dim = text, ""
        return (ckpt, label_order.get(dim, 99), dim)

    return combined.reindex(sorted(combined.index, key=_sort_key))


def place_frame(table: dict[str, dict[str, float]]) -> pd.DataFrame:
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


def all_metrics_ab_frame(
    left_metrics: dict,
    right_metrics: dict,
    left_name: str,
    right_name: str,
) -> pd.DataFrame:
    rows = []
    for metric in METRICS:
        left_v = (left_metrics or {}).get(metric.key)
        right_v = (right_metrics or {}).get(metric.key)
        if left_v is None and right_v is None:
            continue
        rows.append(
            {
                "metric": metric.key,
                "label": metric.label,
                left_name: left_v if left_v is not None else float("nan"),
                right_name: right_v if right_v is not None else float("nan"),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("metric")


def format_word_list(words: list[str], *, limit: int = 40) -> str:
    if not words:
        return "—"
    shown = words[:limit]
    text = ", ".join(shown)
    if len(words) > limit:
        text += f" · +{len(words) - limit} more"
    return text


def format_metric_value(key: str, value: float) -> str:
    if value != value:
        return "—"
    if key.startswith("llm_"):
        return f"{value:.0f}/5"
    if key in {"sentences", "words"}:
        return f"{value:.0f}"
    return f"{value:.3f}"


def overlap_label(info: dict) -> str:
    pct = info.get("overlap_pct") or 0.0
    count = info.get("overlap_count") or 0
    test_size = info.get("test_size") or 0
    if info.get("clean"):
        return f"0% test overlap (0/{test_size})"
    return f"LEAK {pct:.1f}% test overlap ({count}/{test_size})"


def preference_folder_gate(
    source: dict[str, Any],
    split_info: ArticleSplit,
) -> dict[str, Any]:
    """How a §1 preference folder relates to §0 val/test (for leak UI)."""
    counts = split_info.counts or {}
    n_val = counts.get("val")
    n_test = counts.get("test")
    n_train = counts.get("train")
    regime = str(source.get("regime") or "unknown")
    label = str(source.get("label") or "")
    split_ok = bool(split_info.exists)
    if not split_ok:
        return {
            "label": label,
            "regime": regime,
            "status": "unknown",
            "held_out_eval_ok": False,
            "badge": "NO SPLIT",
            "select_label": f"{label} · NO SPLIT metadata",
            "message": (
                "No frozen `article_split.json` from §0. PrefSum cannot tell train vs "
                "val/test leakage — freeze a split before training or evaluating."
            ),
            "n_train": n_train,
            "n_val": n_val,
            "n_test": n_test,
        }
    if regime == "all_data":
        return {
            "label": label,
            "regime": regime,
            "status": "LEAK",
            "held_out_eval_ok": False,
            "badge": "LEAK",
            "select_label": (
                f"{label} · LEAK (pairs may include val={n_val}/test={n_test})"
            ),
            "message": (
                f"Regime `all_data` includes val ({n_val}) and test ({n_test}) articles "
                "from §0. Held-out eval is blocked. Prefer `held_out/full`."
            ),
            "n_train": n_train,
            "n_val": n_val,
            "n_test": n_test,
        }
    if regime.startswith("held_out"):
        split_seed = split_info.seed
        split_seed_txt = str(split_seed) if split_seed is not None else "?"
        built = source.get("built_split_seed")
        built_txt = str(built) if built is not None else "unknown"
        stale = bool(source.get("stale_vs_split"))
        if "size_matched" in regime:
            pair_seed = source.get("pair_seed") or label.rsplit("/", 1)[-1]
            kind = (
                f"size-matched · built under split seed={built_txt} · {pair_seed}"
            )
            message = (
                f"Two seeds: (1) article_split that built this folder = **{built_txt}**, "
                f"(2) pair pick = **{pair_seed}**. "
                f"Current §0 freeze is seed={split_seed_txt} "
                f"(train={n_train}, val={n_val}, test={n_test})."
            )
        else:
            kind = f"train-only · built under split seed={built_txt}"
            message = (
                f"`held_out/full` = all train pairs for the article_split that built it "
                f"(**seed={built_txt}**). Current §0 freeze seed={split_seed_txt} "
                f"(train={n_train}, val={n_val}, test={n_test}). "
                "No second folder seed."
            )
        if stale:
            message = (
                f"**STALE:** folder was built for article_split seed={built_txt}, "
                f"but §0 is now seed={split_seed_txt}. "
                "Re-Apply §0 with rebuild (and the size_matched seeds you want). "
                + message
            )
            return {
                "label": label,
                "regime": regime,
                "status": "STALE",
                "held_out_eval_ok": False,
                "badge": "STALE",
                "select_label": (
                    f"{label} · STALE (built split seed={built_txt}, "
                    f"§0 now={split_seed_txt})"
                ),
                "message": message,
                "n_train": n_train,
                "n_val": n_val,
                "n_test": n_test,
                "split_seed": split_seed,
            }
        return {
            "label": label,
            "regime": regime,
            "status": "clean",
            "held_out_eval_ok": True,
            "badge": "clean",
            "select_label": (
                f"{label} · clean ({kind}) · score val={n_val} / test={n_test}"
            ),
            "message": message,
            "n_train": n_train,
            "n_val": n_val,
            "n_test": n_test,
            "split_seed": split_seed,
        }
    return {
        "label": label,
        "regime": regime,
        "status": "unknown",
        "held_out_eval_ok": False,
        "badge": "?",
        "select_label": f"{label} · unknown regime",
        "message": f"Unrecognized regime `{regime}` — treat leakage as unknown.",
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
    }


def render_split_leak_banner(
    *,
    gate: dict[str, Any] | None = None,
    split_info: ArticleSplit | None = None,
    checkpoint: dict[str, Any] | None = None,
    where: str = "training",
) -> None:
    """Top-of-section warning for missing split / LEAK / clean."""
    if split_info is None or not split_info.exists:
        st.error(
            f"**§0 split metadata missing** — cannot judge leakage for {where}. "
            "Open **0 · Data preprocessing**, pick dataset/seed/fractions, **Apply & freeze**."
        )
        return
    counts = split_info.counts or {}
    if checkpoint is not None and checkpoint.get("held_out_eval_ok") is False:
        if where == "evaluation":
            # Compact: §4 has its own LEAK curiosity controls — avoid repeating the label.
            st.warning(
                f"**LEAK** · regime `{checkpoint.get('regime')}` · fair held-out bake-off "
                f"blocked (pairs may include §0 val={counts.get('val')}/"
                f"test={counts.get('test')}). In-sample scoring is available below."
            )
            return
        st.error(
            f"**LEAK checkpoint** `{checkpoint.get('label')}` "
            f"(regime `{checkpoint.get('regime')}`). "
            f"Val={counts.get('val')} / test={counts.get('test')} from §0 are **not** "
            "held-out for this run — eval buttons stay blocked."
        )
        return
    if gate is None:
        st.success(
            f"§0 split ready · train={counts.get('train')} · "
            f"val={counts.get('val')} · test={counts.get('test')} "
            f"(seed={split_info.seed})."
        )
        return
    status = gate.get("status")
    if status == "LEAK":
        st.error(gate.get("message") or "LEAK preference folder.")
    elif status == "STALE":
        st.warning(gate.get("message") or "STALE vs current §0 split seed.")
    elif status == "unknown":
        st.warning(gate.get("message") or "Cannot determine leakage.")
    else:
        st.success(gate.get("message") or "Clean vs §0 val/test.")


def short_checkpoint_status(
    run: dict[str, Any],
    split_info: ArticleSplit,
) -> tuple[str, str]:
    """Return (level, one-line status) for §4 — no repeated checkpoint label."""
    counts = split_info.counts or {}
    regime = run.get("regime") or "?"
    if not split_info.exists:
        return (
            "error",
            "§0 split missing — freeze a split before scoring or judging leakage.",
        )
    if run.get("held_out_eval_ok") is False:
        return (
            "warning",
            f"LEAK · `{regime}` · fair bake-off blocked "
            f"(val={counts.get('val')}/test={counts.get('test')} may be in train). "
            "Curiosity path: in-sample LEAK scoring below.",
        )
    return (
        "success",
        f"Clean · `{regime}` · score §0 val={counts.get('val')} / "
        f"test={counts.get('test')} (seed={split_info.seed}).",
    )


def render_eval_inventory_table(items: list[dict[str, Any]], *, highlight: str | None = None) -> None:
    """Compact inventory of dpo_scores artifacts / running evals."""
    if not items:
        st.caption("No files yet under `outputs/dpo_scores/`.")
        return
    rows = []
    for item in items[:24]:
        label = str(item.get("label") or "")
        mark = "← " if highlight and label == highlight else ""
        rows.append(
            {
                "artifact": f"{mark}{label}",
                "status": item.get("status") or "?",
                "modified": item.get("modified") or "—",
            }
        )
    st.dataframe(pd.DataFrame(rows).set_index("artifact"), width="stretch")


# =============================================================================
# ### Current-run job progress (log / pid polling for the UI)
# =============================================================================


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def step_lines(steps_dir: str) -> int:
    folder = Path(steps_dir)
    if not folder.is_dir():
        return 0
    done = 0
    for path in folder.glob("*.jsonl"):
        done += sum(
            1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    return done


def log_lines(path: str) -> list[str]:
    file = Path(path)
    if not file.is_file():
        return []
    text = file.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    return [line.strip() for line in text.splitlines() if line.strip()]


def log_tail(path: str, limit: int = 12) -> str:
    return "\n".join(log_lines(path)[-limit:])


def bar_from_line(line: str) -> tuple[float, str] | None:
    parts = line.split()
    for part in parts:
        if "/" not in part:
            continue
        current, whole = part.split("/", 1)
        if current.isdigit() and whole.isdigit() and int(whole) > 0:
            return min(int(current) / int(whole), 1.0), line
    return None


def job_progress(job: dict) -> tuple[float, str]:
    label = job.get("label") or "run"
    lines = log_lines(job.get("log") or "")
    total = int(job.get("total_steps") or 0)
    done = step_lines(job["steps_dir"]) if job.get("steps_dir") else 0
    if total > 0 and done > 0:
        fraction = min(done / total, 1.0)
        text = f"{label} — training step {done}/{total}"
        if job.get("kind") == "continue" and done >= total:
            text = f"{label} — training finished, scoring test articles"
            fraction = 0.75
        return fraction, text
    for line in reversed(lines):
        parsed = bar_from_line(line)
        if parsed is None:
            continue
        if line.startswith(("scoring ", "llm judge ")) or "|" in line:
            fraction, detail = parsed
            return fraction, f"{label} — {detail}"
    if lines:
        return 0.0, f"{label} — {lines[-1][:160]}"
    return 0.0, f"{label} — waiting for the log"


def current_jobs(news: Path) -> list[dict]:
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
        for path in sorted(
            folder.glob("*.log"), key=lambda item: item.stat().st_mtime, reverse=True
        ):
            if str(path) in seen:
                continue
            if path.stat().st_mtime < time.time() - 6 * 3600:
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


# =============================================================================
# ### Small Streamlit widgets (shared by page sections)
# =============================================================================


def section(title: str, blurb: str) -> None:
    st.divider()
    st.subheader(title)
    st.caption(blurb)


def paint_places(frame: pd.DataFrame):
    score_cols = [name for name in frame.columns if name != "best"]
    return (
        frame.style.format("{:.3f}", na_rep="—")
        .background_gradient(subset=score_cols, axis=1, cmap="RdYlGn")
    )


def align_name_sets_ui(
    adapters: list[str],
    preference_sets: list[str],
    *,
    key: str,
    adapters_label: str = "adapters",
    sets_label: str = "preference sets",
) -> list[str]:
    alignment = align_adapter_and_set_names(adapters, preference_sets)

    def _names(items: list[str]) -> str:
        return ", ".join(f"`{name}`" for name in items) if items else "—"

    if alignment.mismatch:
        st.warning(f"Name mismatch between {adapters_label} and {sets_label}.")
        st.markdown(
            f"- Only in {adapters_label}: {_names(alignment.only_adapters)}\n"
            f"- Only in {sets_label}: {_names(alignment.only_sets)}\n"
            f"- Shared: {_names(alignment.shared)}"
        )
        mode = st.radio(
            "Use which names?",
            ("intersection", "union"),
            horizontal=True,
            key=f"align-mode-{key}",
            help="Intersection = only matching names. Union = every name from either side.",
        )
    else:
        mode = "intersection"
        st.caption(f"{adapters_label} and {sets_label} match: {_names(alignment.shared)}.")
    chosen = active_names_for_mode(alignment, mode)  # type: ignore[arg-type]
    if not chosen:
        st.error("Intersection is empty — pick union, or fix the preference files / adapters.")
    else:
        st.caption(f"Active names ({mode}): {_names(chosen)}.")
    return chosen


@st.dialog("Download base model (Transformers)", width="large")
def base_model_download_dialog(contracts: PrefSumContracts) -> None:
    training: PrefSumTrainingContract = contracts.training
    news: Path = contracts.root
    st.markdown(
        "Bake-off bases (same 42 val articles after train): "
        "**Granite 3.3 2B**, SmolLM3-3B, Qwen3-1.7B, Ministral 3 3B BF16. "
        "Needs a normal HF **Transformers** repo (`config.json` + safetensors). "
        "GGUF/MLX packs cannot train DPO here."
    )
    pick = st.selectbox(
        "Suggested models", list(training.SUGGESTED_BASE_MODELS), key="dl-base-suggest"
    )
    custom = st.text_input(
        "Or paste any HF repo id", value="", placeholder="org/model-name", key="dl-base-custom"
    )
    repo_id = (custom.strip() or pick).strip()
    st.caption(f"Will download: `{repo_id}`")
    col_go, col_close = st.columns(2)
    if col_go.button("Start download", type="primary", key="dl-base-go"):
        with st.spinner(f"Downloading `{repo_id}`…"):
            try:
                st.success(training.download_trainable_base_model(news, repo_id))
                st.session_state.pop("prefsum_model_download_open", None)
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    if col_close.button("Close", key="dl-base-close"):
        st.session_state.pop("prefsum_model_download_open", None)
        st.rerun()
