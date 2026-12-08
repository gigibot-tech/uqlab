"""PrefSum simple UI — ArticleSplit → held_out train pairs → DPO → val/test eval.

Same contracts as ``page.py``. Docs: ``docs/features/prefsum-held-out.md``.

Goal of §1: write ``outputs/dpo_pairs/held_out/…`` (train-only preference jsonls).
``held_out`` ≠ train/val/test — it means “pairs that leave val/test out of training”.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pydantic import BaseModel, ConfigDict

from uqlab.summarization.annotated_news import (
    means_for_score_label,
    pair_file_item_ids,
    score_labels_for_checkpoint,
    start_checkpoint_evaluation,
)
from uqlab.summarization.annotated_pair_data import (
    ArticleSplit,
    PreferencePairs,
    SCORE_RULES,
    default_score_specs,
    delta_view_for_set,
    degraded_fill_status,
    explain_saved_pair_folder,
    normalize_score_specs,
    rating_column_names,
    score_rule_plain,
    write_degraded_fill,
)
from uqlab.ui_components.workflow.prefsum.contracts import (
    PrefSumContracts,
    PrefSumDataContract,
    PrefSumTrainingContract,
)
from uqlab.ui_components.workflow.prefsum.article_explorer import (
    default_eval_checkpoint_index,
    render_article_explorer,
)
from uqlab.ui_components.workflow.prefsum.helpers import (
    base_model_download_dialog,
    current_jobs,
    job_progress,
    log_tail,
    means_frame,
    section,
    short_checkpoint_status,
)

# PreferencePairs owns dimensions; one jsonl → one LoRA (clustered in one checkpoint).
PREFERENCE_DIMS = PreferencePairs.SET_NAMES
MATCHED_DIMS = PreferencePairs.MATCHED_SETS
# On-disk names kept for checkpoint compat; clearer mental aliases:
#   dpo_splits/     → article id partition
#   dpo_pairs/held_out/ → train preference pairs (fair)
HELD_OUT_FULL = "held_out/full"


DEFAULT_ARTICLE_COLUMN = "item_id"


def _jsonl_columns(path: Path) -> list[str]:
    """Top-level keys of the first row. ``item_id`` stays first when it exists."""
    if not path.is_file():
        return [DEFAULT_ARTICLE_COLUMN]
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                keys = list(row.keys())
                if DEFAULT_ARTICLE_COLUMN in keys:
                    keys = [DEFAULT_ARTICLE_COLUMN] + [
                        key for key in keys if key != DEFAULT_ARTICLE_COLUMN
                    ]
                return keys or [DEFAULT_ARTICLE_COLUMN]
    except (OSError, json.JSONDecodeError):
        return [DEFAULT_ARTICLE_COLUMN]
    return [DEFAULT_ARTICLE_COLUMN]


def _saved_pair_folders(news: Path) -> list[tuple[str, Path]]:
    """held_out/full plus every size_matched/seed_* directory already on disk."""
    root = news / "outputs" / "dpo_pairs" / "held_out"
    found: list[tuple[str, Path]] = []
    full = root / "full"
    if full.is_dir():
        found.append(("full", full))
    matched = root / "size_matched"
    if matched.is_dir():
        seeds = [
            path
            for path in matched.iterdir()
            if path.is_dir() and path.name.startswith("seed_")
        ]

        def _seed_key(path: Path) -> tuple[int, str]:
            raw = path.name.removeprefix("seed_")
            return (int(raw) if raw.isdigit() else 10**9, path.name)

        for path in sorted(seeds, key=_seed_key):
            found.append((path.name, path))
    return found


def _folder_article_ids(folder: Path) -> set[str]:
    ids: set[str] = set()
    if not folder.is_dir():
        return ids
    for path in folder.glob("*.jsonl"):
        ids |= pair_file_item_ids(path)
    return ids


def _choice_index(options: list[str], value: str) -> int:
    return options.index(value) if value in options else 0


def _pair_jsonl_names(folder: Path) -> list[str]:
    """Preference jsonl stems in a folder, known rules first."""
    stems = {path.stem for path in folder.glob("*.jsonl")}
    order = list(PreferencePairs.SET_NAMES) + ["faithfulness_or_cost", "coverage_or_cost"]
    names = [name for name in order if name in stems]
    names.extend(sorted(stems - set(names)))
    return names


def _folder_dim_frame(folder: Path | None) -> pd.DataFrame | None:
    """One row per pair jsonl actually in the folder."""
    if folder is None or not folder.is_dir():
        return None
    rows = []
    for name in _pair_jsonl_names(folder):
        path = folder / f"{name}.jsonl"
        ids: set[str] = set()
        n_pairs = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                n_pairs += 1
                ids.add(str(json.loads(line).get("item_id")))
        rows.append({"dimension": name, "pairs": n_pairs, "articles": len(ids)})
    if not rows:
        return None
    return pd.DataFrame(rows).set_index("dimension")


def _folder_score_specs(folder: Path) -> dict | None:
    path = folder / "SPLIT_PROVENANCE.json"
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    specs = raw.get("score_specs")
    return specs if isinstance(specs, dict) else None


def _score_specs_from_state() -> dict[str, dict[str, str]]:
    specs = default_score_specs()
    for name, prefix in (("faithfulness", "simple_faith"), ("coverage", "simple_cov")):
        current = specs[name]
        specs[name] = {
            "attribute": str(st.session_state.get(f"{prefix}_attr") or current["attribute"]),
            "other": str(st.session_state.get(f"{prefix}_other") or current["other"]),
            "rule": str(st.session_state.get(f"{prefix}_rule") or current["rule"]),
        }
    return specs


@st.cache_data(show_spinner=False)
def _cached_rating_scores(
    path_str: str, mtime_ns: int, item_ids: tuple[str, ...]
) -> pd.DataFrame:
    """Train (or all) d6/d7 ratings. ``mtime_ns`` is part of the cache key."""
    del mtime_ns
    keep = set(item_ids)
    rows: list[dict[str, int | str]] = []
    with Path(path_str).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            item_id = str(row.get("item_id"))
            if keep and item_id not in keep:
                continue
            if "d6" not in row or "d7" not in row:
                continue
            rows.append(
                {
                    "d6": int(row["d6"]),
                    "d7": int(row["d7"]),
                    "preferred": int(row.get("preferred") or 0),
                }
            )
    return pd.DataFrame(rows)


def _render_score_violins(news: Path, dataset_relpath: str, frozen: ArticleSplit) -> None:
    """1–7 coverage (d6) and faithfulness (d7) on the frozen train articles."""
    path = news / dataset_relpath
    if not path.is_file():
        st.caption("No annotation file for the score distribution.")
        return
    item_ids = tuple(frozen.train) if frozen.exists else ()
    frame = _cached_rating_scores(str(path), path.stat().st_mtime_ns, item_ids)
    if frame.empty:
        st.caption("No d6/d7 ratings in this file.")
        return
    figure = go.Figure()
    for label, column, color in (
        ("coverage · d6", "d6", "#3b6ea5"),
        ("faithfulness · d7", "d7", "#c23b22"),
    ):
        figure.add_trace(
            go.Violin(
                y=frame[column],
                name=label,
                box_visible=True,
                meanline_visible=True,
                points=False,
                line_color=color,
                fillcolor=color,
                opacity=0.45,
                scalemode="width",
            )
        )
    figure.update_layout(
        height=230,
        margin={"l": 36, "r": 8, "t": 28, "b": 8},
        yaxis={"title": "score 1–7", "dtick": 1, "range": [0.5, 7.5]},
        showlegend=True,
        legend={"orientation": "h", "y": 1.18, "x": 0},
        violingap=0.3,
    )
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
    n = len(frame)
    chosen = frame[frame["preferred"] == 1]
    st.caption(
        f"Train ratings, n={n}. Low 1–3: coverage {int((frame['d6'] <= 3).sum())}, "
        f"faithfulness {int((frame['d7'] <= 3).sum())}. "
        f"Chosen side low 1–3: coverage {int((chosen['d6'] <= 3).sum())}, "
        f"faithfulness {int((chosen['d7'] <= 3).sum())}."
    )


def _init_split_fractions(frac: dict) -> None:
    defaults = {
        "simple_train_f": float(frac.get("train") or 0.70),
        "simple_val_f": float(frac.get("val") or 0.10),
        "simple_test_f": float(frac.get("test") or 0.20),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "_split_frac_last" not in st.session_state:
        st.session_state["_split_frac_last"] = {
            "train": float(st.session_state["simple_train_f"]),
            "val": float(st.session_state["simple_val_f"]),
            "test": float(st.session_state["simple_test_f"]),
        }


def _rebalance_split(changed: str) -> None:
    """One step on one split; half of that change goes to each of the other two."""
    keys = {"train": "simple_train_f", "val": "simple_val_f", "test": "simple_test_f"}
    limits = {"train": (0.10, 0.90), "val": (0.0, 0.90), "test": (0.10, 0.90)}
    last = dict(st.session_state.get("_split_frac_last") or {})
    current = {name: round(float(st.session_state[key]), 2) for name, key in keys.items()}
    delta = round(current[changed] - float(last.get(changed, current[changed])), 2)
    if abs(delta) < 0.01:
        st.session_state["_split_frac_last"] = current
        return
    share = round(-delta / 2, 2)
    others = [name for name in ("train", "val", "test") if name != changed]
    for name in others:
        low, high = limits[name]
        st.session_state[keys[name]] = round(min(high, max(low, float(last.get(name, current[name])) + share)), 2)
    total = round(sum(float(st.session_state[keys[name]]) for name in keys), 2)
    drift = round(total - 1.0, 2)
    if abs(drift) >= 0.01:
        for name in others:
            low, high = limits[name]
            value = float(st.session_state[keys[name]])
            nudged = round(min(high, max(low, value - drift)), 2)
            if nudged != value:
                st.session_state[keys[name]] = nudged
                drift = round(drift - (value - nudged), 2)
            if abs(drift) < 0.01:
                break
    st.session_state["_split_frac_last"] = {
        name: round(float(st.session_state[keys[name]]), 2) for name in keys
    }


def _score_set_controls(
    container,
    title: str,
    key_prefix: str,
    default_attribute: str,
    default_other: str,
    default_rule: str,
    rating: list[str],
) -> None:
    """One compact line: the column, the other column, and the rule, with the sentence stated."""
    attribute_col, other_col, rule_col = container.columns([1, 1, 1.6])
    attribute = attribute_col.selectbox(
        f"{title} attribute",
        rating,
        index=_choice_index(rating, default_attribute),
        key=f"{key_prefix}_attr",
        label_visibility="collapsed",
        help=f"Annotation column. Default `{default_attribute}`.",
    )
    other = other_col.selectbox(
        f"{title} other",
        rating,
        index=_choice_index(rating, default_other),
        key=f"{key_prefix}_other",
        label_visibility="collapsed",
        help="The other rating in the rule.",
    )
    rule = rule_col.selectbox(
        f"{title} rule",
        list(SCORE_RULES),
        index=_choice_index(list(SCORE_RULES), default_rule),
        format_func=lambda rule_id, attribute=attribute, other=other: score_rule_plain(
            attribute, other, rule_id
        ),
        key=f"{key_prefix}_rule",
        label_visibility="collapsed",
    )
    stated = score_rule_plain(attribute, other, rule)
    container.caption(f"**{title}** · {stated}. Chosen is the higher `{attribute}`.")
    if attribute == other:
        container.caption(f"`{title}` needs two different columns.")


def _hodges_lehmann(values: np.ndarray) -> float:
    ordered = np.sort(np.asarray(values, dtype=float))
    count = ordered.size
    if count == 0:
        return float("nan")
    if count == 1:
        return float(ordered[0])
    left, right = np.triu_indices(count)
    return float(np.median((ordered[left] + ordered[right]) / 2.0))


def _delta_numbers(values: pd.Series) -> dict[str, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if clean.size == 0:
        return {
            "count": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "hodges_lehmann": float("nan"),
            "tied": 0,
        }
    return {
        "count": int(clean.size),
        "mean": float(clean.mean()),
        "median": float(np.median(clean)),
        "hodges_lehmann": _hodges_lehmann(clean),
        "tied": int(np.count_nonzero(clean == 0)),
    }


def _fmt_delta(value: float) -> str:
    if value != value:
        return "—"
    return f"{value:.2f}"


def _cached_folder_deltas(
    dataset: Path,
    folder: Path,
    names: tuple[str, ...],
    specs: dict | None,
) -> dict[str, pd.DataFrame]:
    spec_token = json.dumps(specs, sort_keys=True) if specs else ""
    stamp = []
    for name in names:
        path = folder / f"{name}.jsonl"
        stat = path.stat()
        stamp.append((name, stat.st_mtime_ns, stat.st_size))
    token = (
        str(dataset),
        dataset.stat().st_mtime_ns,
        str(folder),
        tuple(stamp),
        spec_token,
    )
    cache = st.session_state.setdefault("_simple_pair_delta_cache", {})
    if token not in cache:
        cache[token] = explain_saved_pair_folder(
            dataset, folder, names, score_specs=specs
        )
        while len(cache) > 4:
            cache.pop(next(iter(cache)))
    return cache[token]


def _render_rule_deltas(frame: pd.DataFrame, view: dict[str, str]) -> None:
    """Scrollable chosen−rejected deltas for one saved preference file."""
    attribute = view.get("attribute") or ""
    other = view.get("other") or ""
    st.caption(view.get("plain") or "")
    if frame is None or frame.empty or not attribute:
        st.caption("No pairs in this file.")
        return
    drive_col = f"{attribute}_delta"
    other_col = f"{other}_delta"
    if drive_col not in frame.columns or other_col not in frame.columns:
        st.caption("No rating delta for this file.")
        return
    known = frame[drive_col].notna()
    stats = _delta_numbers(frame.loc[known, drive_col])
    other_stats = _delta_numbers(frame.loc[known, other_col])
    n_articles = int(frame.loc[known, "item_id"].nunique()) if known.any() else 0
    metrics = st.columns(5)
    metrics[0].metric("Pairs", int(known.sum()))
    metrics[1].metric("Articles", n_articles)
    metrics[2].metric(f"{attribute} mean", _fmt_delta(stats["mean"]))
    metrics[3].metric(f"{attribute} median", _fmt_delta(stats["median"]))
    metrics[4].metric(f"{attribute} Hodges–Lehmann", _fmt_delta(stats["hodges_lehmann"]))
    st.caption(
        f"`{other}` delta (chosen − rejected): mean {_fmt_delta(other_stats['mean'])}, "
        f"median {_fmt_delta(other_stats['median'])}, "
        f"tied {int(other_stats['tied'])}/{int(other_stats['count'])}."
    )
    missing = int((~known).sum())
    if missing:
        st.caption(f"{missing} pairs had no matching annotation rating.")
    ambiguous = 0
    if "n_ratings" in frame.columns:
        ambiguous = int((frame.loc[known, "n_ratings"] > 1).sum())
    if ambiguous:
        st.caption(
            f"{ambiguous} pairs share summary text with more than one rating. "
            "The pair file does not store the annotator, so the delta is one of those ratings."
        )
    show = frame.loc[known, ["item_id", drive_col, other_col]].copy()
    show["_order"] = show["item_id"].map(
        lambda value: (int(value) if str(value).isdigit() else 10**12, str(value))
    )
    show = show.sort_values("_order").drop(columns="_order")
    st.dataframe(show, width="stretch", height=340)


def _train_pair_folders(sources: list[dict], *, full_label: str = HELD_OUT_FULL) -> list[dict]:
    """held_out/full (+ size_matched) folders that have pair counts — for §2 train picker."""
    out: list[dict] = []
    held = next((s for s in sources if s.get("label") == full_label), None)
    if held and held.get("counts"):
        out.append(held)
    out.extend(
        s
        for s in sources
        if str(s.get("regime") or "").startswith("held_out_size_matched") and s.get("counts")
    )
    return out


class PrefSumSimplePage(BaseModel):
    """Linear PrefSum: ArticleSplit → PreferencePairs → train → eval."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    contracts: PrefSumContracts
    held_out_label: str = HELD_OUT_FULL

    def render(self) -> None:
        st.title("PrefSum (simple)")
        st.markdown(
            """
**Pipeline** (two domain objects, then train/eval)

1. **`ArticleSplit`** → `dpo_splits/` = train/val/test **ids**  
2. **`PreferencePairs`** → `dpo_pairs/held_out/` = **DPO preference pairs** (train only)  
3. **Train** (`PrefSumTrainingContract` only) — one LoRA per dim under one checkpoint  
4. **Eval** — score on ArticleSplit val/test ids  

`held_out` ≈ train preference pairs (not the split).
            """.strip()
        )
        news: Path = self.contracts.root
        data = self.contracts.data
        training = self.contracts.training
        runs = data.list_checkpoint_runs(news)
        sources = data.list_pair_sources(news)
        frozen = data.article_split_info(news)

        self._render_split(news, data, frozen)
        self._render_preference_pairs(news, data, frozen, sources)
        # Train uses pair folders from §1 catalog — not the data contract.
        self._render_train(news, training, sources, runs)
        self._render_jobs(news)
        self._render_eval(news, data, runs, frozen)

    # ------------------------------------------------------------------ §0
    def _render_split(
        self, news: Path, data: PrefSumDataContract, frozen: ArticleSplit
    ) -> None:
        fc = frozen.counts or {}
        summary = (
            f"seed={frozen.seed} · {fc.get('train')}/{fc.get('val')}/{fc.get('test')}"
            if frozen.exists
            else "not frozen yet"
        )
        section(
            "0 · ArticleSplit (train / val / test ids)",
            f"Freeze id lists only — does **not** write `held_out/` · {summary}",
        )

        # Raw annotation jsonls live under {news}/data/
        datasets = data.list_annotation_datasets(news)
        if not datasets:
            st.error(
                f"No annotation jsonl under `{news / 'data'}`. "
                "Drop a Konvens-style file there (e.g. `annotations_clean.jsonl`)."
            )
            return

        frozen_ds = Path(str(frozen.dataset or "data/annotations_clean.jsonl")).name
        dataset = next((d for d in datasets if d["label"] == frozen_ds), datasets[0])
        columns = _jsonl_columns(news / str(dataset["relpath"]))
        article_column = st.selectbox(
            "Article column",
            columns,
            index=columns.index(DEFAULT_ARTICLE_COLUMN)
            if DEFAULT_ARTICLE_COLUMN in columns
            else 0,
            key="simple_article_column",
            help="One unique value of this column is one article. Default attribute is item_id.",
        )
        st.caption(
            f"Source `{dataset['relpath']}` · {dataset.get('n_articles')} unique "
            f"`{DEFAULT_ARTICLE_COLUMN}` · {dataset.get('n_rows')} rows. "
            "Apply writes id lists only."
        )

        frac = frozen.fractions or {}
        _init_split_fractions(frac)
        left, right = st.columns(2)
        with left:
            st.markdown(f"**Parameters** — unique `{article_column}`")
            seed = int(
                st.number_input(
                    "Seed", min_value=0, value=int(frozen.seed or 42), step=1, key="simple_seed"
                )
            )
            train_f = float(
                st.number_input(
                    "Train",
                    min_value=0.10,
                    max_value=0.90,
                    step=0.10,
                    key="simple_train_f",
                    on_change=_rebalance_split,
                    args=("train",),
                )
            )
            val_f = float(
                st.number_input(
                    "Val",
                    min_value=0.0,
                    max_value=0.90,
                    step=0.10,
                    key="simple_val_f",
                    on_change=_rebalance_split,
                    args=("val",),
                )
            )
            test_f = float(
                st.number_input(
                    "Test",
                    min_value=0.10,
                    max_value=0.90,
                    step=0.10,
                    key="simple_test_f",
                    on_change=_rebalance_split,
                    args=("test",),
                )
            )
            st.caption("One step is 0.10. Half of that step goes to each of the other two.")
            backend = st.radio(
                "Split backend",
                ("numpy", "sklearn"),
                index=0,
                horizontal=True,
                key="simple_split_backend",
                help=(
                    "numpy (default): seed 42 → 295/42/85 on column item_id. "
                    "sklearn uses two train_test_split calls and different ids."
                ),
            )
            if article_column != DEFAULT_ARTICLE_COLUMN:
                st.warning(
                    f"Preview and freeze use column `{DEFAULT_ARTICLE_COLUMN}`. "
                    f"`{article_column}` is not the article id the pairs are keyed by."
                )

        preview = None
        if abs(train_f + val_f + test_f - 1.0) > 1e-6:
            st.error(f"Fractions must sum to 1 (now {train_f + val_f + test_f:.3f}).")
        else:
            try:
                preview = data.preview_article_split(
                    news,
                    dataset_relpath=str(dataset["relpath"]),
                    seed=seed,
                    train=train_f,
                    val=val_f,
                    test=test_f,
                    backend=backend,
                )
            except Exception as exc:
                st.error(str(exc))

        preview_counts = (preview or {}).get("counts") or {}
        with right:
            st.markdown(
                f"**Split** — unique `{DEFAULT_ARTICLE_COLUMN}` lists "
                f"(`split_item_ids`, backend `{backend}`)"
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "split": "train",
                            "preview": preview_counts.get("train"),
                            "frozen": fc.get("train") if frozen.exists else None,
                            "used for": "preference sets to the right",
                        },
                        {
                            "split": "val",
                            "preview": preview_counts.get("val"),
                            "frozen": fc.get("val") if frozen.exists else None,
                            "used for": "§3 scoring",
                        },
                        {
                            "split": "test",
                            "preview": preview_counts.get("test"),
                            "frozen": fc.get("test") if frozen.exists else None,
                            "used for": "§3 scoring, never in pairs",
                        },
                    ]
                ).set_index("split"),
                width="stretch",
            )
            if frozen.exists:
                st.caption(
                    f"Frozen `{frozen.path.name}` · `{frozen.dataset}` · "
                    f"column `{DEFAULT_ARTICLE_COLUMN}` · seed={frozen.seed}"
                )
            else:
                st.caption("Nothing frozen yet — preview only until Apply.")

        train_n = preview_counts.get("train")
        if frozen.exists and train_n is None:
            train_n = fc.get("train")
        handoff, arrow, sets_col = st.columns([1.6, 0.28, 3.4])
        handoff.metric(f"train · `{DEFAULT_ARTICLE_COLUMN}`", train_n if train_n is not None else "—")
        handoff.caption("First split row. These ids are the only ones written into pair files.")
        arrow.markdown("## →")
        chosen_sets = sets_col.multiselect(
            "Preference sets from train",
            list(PREFERENCE_DIMS),
            default=list(PREFERENCE_DIMS),
            key="simple_pair_sets",
            help=(
                "Same train item_ids. Joint, overall, and tradeoff keep their rules. "
                "Faithfulness and coverage use the attribute and rule below."
            ),
        )
        if chosen_sets:
            sets_col.caption(
                "→ " + ", ".join(f"`{name}`" for name in chosen_sets)
                + ". Same train list. Faithfulness and coverage use the columns below."
            )
        else:
            sets_col.caption("Tick at least one set. Nothing is written from train until you do.")

        rating = rating_column_names(columns) or ["d6", "d7"]
        score_half, rule_half = st.columns(2)
        with score_half:
            _render_score_violins(news, str(dataset["relpath"]), frozen)
        with rule_half:
            faith_col, cov_col = st.columns(2)
            _score_set_controls(
                faith_col, "faithfulness", "simple_faith", "d7", "d6", "higher_other_tied", rating
            )
            _score_set_controls(
                cov_col, "coverage", "simple_cov", "d6", "d7", "higher_other_tied", rating
            )

        if st.button(
            "Apply & freeze ArticleSplit (ids only)",
            type="primary",
            key="simple_freeze",
            disabled=preview is None or article_column != DEFAULT_ARTICLE_COLUMN,
            help="Writes article_split.json from column item_id. Does not write held_out/.",
        ):
            try:
                result = data.apply_article_split(
                    news,
                    dataset_relpath=str(dataset["relpath"]),
                    seed=seed,
                    train=train_f,
                    val=val_f,
                    test=test_f,
                    rebuild_pairs=False,
                    size_match_seeds=[],
                    backend=backend,
                )
                st.success(
                    f"Froze `{result.get('split_path')}` · "
                    f"{result['counts']['train']}/{result['counts']['val']}/{result['counts']['test']} "
                    f"unique `{DEFAULT_ARTICLE_COLUMN}` · next: build the sets above"
                )
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    # ---------------------------------------------------------- §1 PreferencePairs
    def _render_preference_pairs(
        self,
        news: Path,
        data: PrefSumDataContract,
        frozen: ArticleSplit,
        sources: list[dict],
    ) -> None:
        section(
            "1 · Preference pairs",
            "Train ids only → `held_out/`.",
        )
        if not frozen.exists:
            st.warning("Freeze an ArticleSplit in §0 first.")
            return

        dims = list(st.session_state.get("simple_pair_sets") or PREFERENCE_DIMS)
        matched = [name for name in dims if name in MATCHED_DIMS]
        n_train = (frozen.counts or {}).get("train", len(frozen.train))
        n_articles = len(frozen.train) + len(frozen.val) + len(frozen.test)
        train_ids = set(frozen.train)
        specs = _score_specs_from_state()
        spec_problems = [
            f"`{name}` uses `{spec['attribute']}` for both columns"
            for name, spec in specs.items()
            if spec["attribute"] == spec["other"]
        ]

        saved = _saved_pair_folders(news)
        id_sets = {name: _folder_article_ids(folder) for name, folder in saved}

        def _short(name: str) -> str:
            return name.removeprefix("seed_")

        stat_rows = []
        for name, folder in saved:
            ids = id_sets[name]
            pairs = 0
            for path in folder.glob("*.jsonl"):
                pairs += sum(1 for line in path.open(encoding="utf-8") if line.strip())
            stat_rows.append(
                {
                    "seed": _short(name),
                    "articles": len(ids),
                    "in train": len(ids & train_ids),
                    "pairs": pairs,
                }
            )

        bar = st.columns([0.7, 0.7, 1.3, 1.1, 1.3])
        bar[0].metric("Articles", n_articles)
        bar[1].metric("Train", n_train)
        seed_raw = bar[2].text_input(
            "Size-match seeds",
            value="0,1,2",
            key="simple_size_seeds",
            label_visibility="collapsed",
            placeholder="seeds 0,1,2",
        )
        size_seeds: list[int] = []
        seed_error = False
        if seed_raw.strip():
            try:
                size_seeds = [int(part.strip()) for part in seed_raw.split(",") if part.strip()]
            except ValueError:
                seed_error = True
                bar[2].caption("Integers, e.g. 0,1,2")
        saved_seed_names = {name for name, _ in saved}
        missing = [f"seed_{seed}" for seed in size_seeds if f"seed_{seed}" not in saved_seed_names]
        for label in missing:
            stat_rows.append({"seed": _short(label), "articles": None, "in train": None, "pairs": None})
        can_build = bool(dims) and not spec_problems and not seed_error
        if spec_problems:
            st.error(" ".join(spec_problems))
        if bar[3].button("Build full", type="primary", key="simple_build_full", disabled=not can_build):
            try:
                result = data.build_train_preference_pairs(
                    news,
                    set_names=dims,
                    write_all_data=False,
                    write_full=True,
                    size_match_seeds=[],
                    score_specs=specs,
                )
                n = result.get("n_pairs") or {}
                st.success(", ".join(f"{k}={v}" for k, v in n.items()))
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        if bar[4].button(
            "Build full + size-match",
            key="simple_build_both",
            disabled=not can_build or not size_seeds or len(matched) < 2,
        ):
            try:
                result = data.build_train_preference_pairs(
                    news,
                    set_names=dims,
                    write_all_data=False,
                    write_full=True,
                    size_match_seeds=size_seeds,
                    score_specs=specs,
                )
                st.success(", ".join(result.get("pairs") or []))
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

        full_col, member_col = st.columns([1, 1.7])
        held = next((s for s in sources if s.get("label") == self.held_out_label), None)
        full_path = Path(held["path"]) if held and held.get("path") else None
        if full_path is None:
            full_path = next((path for name, path in saved if name == "full"), None)
        with full_col:
            full_frame = _folder_dim_frame(full_path)
            if full_frame is not None:
                st.dataframe(full_frame, width="stretch", height=280)
            else:
                st.caption("Full set not built.")

        seed_groups: list[dict] = []
        for name, ids in id_sets.items():
            if not name.startswith("seed_"):
                continue
            label = _short(name)
            for group in seed_groups:
                if group["ids"] == ids:
                    group["seeds"].append(label)
                    break
            else:
                seed_groups.append({"seeds": [label], "ids": set(ids)})

        with member_col:
            bits = []
            for group in seed_groups:
                seeds = ", ".join(group["seeds"])
                inside = len(group["ids"] & train_ids)
                outside = len(group["ids"] - train_ids)
                extra = f", {outside} outside this train list" if outside else ""
                bits.append(f"**{seeds}** · {inside} of {n_train}{extra}")
            if bits:
                st.caption(" · ".join(bits))
            if seed_groups:
                degraded_ids = _folder_article_ids(
                    news / "outputs" / "dpo_pairs" / "held_out" / "degraded"
                )
                rows = []
                ordered = sorted(
                    train_ids, key=lambda item: (int(item) if item.isdigit() else 10**12, item)
                )
                for item in ordered:
                    row = {"item_id": item}
                    for group in seed_groups:
                        row[", ".join(group["seeds"])] = "yes" if item in group["ids"] else ""
                    if degraded_ids:
                        row["degraded"] = "yes" if item in degraded_ids else ""
                    rows.append(row)
                st.dataframe(pd.DataFrame(rows).set_index("item_id"), width="stretch", height=280)
            elif stat_rows:
                st.dataframe(pd.DataFrame(stat_rows).set_index("seed"), width="stretch", height=280)

        fill = degraded_fill_status(news)
        flow = st.columns([1, 1, 1, 1.4])
        flow[0].metric("Full", fill["train"])
        flow[1].metric("Size-match", fill["size_matched"])
        flow[2].metric("Left out", fill["missing"])
        if flow[3].button("Fill by degrading", key="simple_fill_degraded", disabled=fill["missing"] == 0):
            try:
                result = write_degraded_fill(news)
                st.success(
                    f"Filled {result['filled']} of {result['missing']}. "
                    f"Skipped low ratings {result['skipped_low']}, "
                    f"one-sentence summaries {result['skipped_one_sentence']}."
                )
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        st.caption(
            "Full train → size-match seeds 0, 1, 2. "
            "Fill writes `held_out/degraded/` for the left-out articles whose chosen summary is at least 4 on both d6 and d7."
        )

        if not saved:
            return
        folder_labels = [_short(name) for name, _ in saved]
        picked_label = st.selectbox("Deltas", folder_labels, key="simple_delta_folder")
        folder = dict((_short(name), path) for name, path in saved)[picked_label]
        names = _pair_jsonl_names(folder)
        if not names:
            st.caption("No pair jsonl in that folder.")
            return
        on_disk = _folder_score_specs(folder)
        try:
            disk_specs = normalize_score_specs(on_disk)
            live_specs = normalize_score_specs(specs)
        except ValueError:
            disk_specs = None
            live_specs = None
        if disk_specs is not None and live_specs is not None and disk_specs != live_specs:
            st.caption(
                "§0 faithfulness/coverage controls differ from this folder. "
                "Build writes the §0 rule. The table is the file on disk."
            )
        dataset_path = news / str(frozen.dataset or "data/annotations_clean.jsonl")
        if not dataset_path.is_file():
            st.caption(f"Annotation file not found: `{dataset_path}`.")
            return
        try:
            with st.spinner("Reading pair deltas…"):
                tables = _cached_folder_deltas(dataset_path, folder, tuple(names), on_disk)
        except Exception as exc:
            st.error(str(exc))
            return
        tabs = st.tabs(names)
        for tab, name in zip(tabs, names):
            with tab:
                _render_rule_deltas(
                    tables.get(name, pd.DataFrame()),
                    delta_view_for_set(name, on_disk),
                )

    # --------------------------------------------------------------- §2 train
    def _render_train(
        self,
        news: Path,
        training: PrefSumTrainingContract,
        sources: list[dict],
        runs: list[dict],
    ) -> None:
        """Training only — PrefSumTrainingContract + pair folders handed in from §1."""
        section(
            "2 · Train — one LoRA per dimension",
            "Uses **PrefSumTrainingContract** only. Pair folders come from §1 "
            "(no data-port calls here).",
        )
        dims = list(PREFERENCE_DIMS)
        matched = list(MATCHED_DIMS)
        train_candidates = _train_pair_folders(sources, full_label=self.held_out_label)
        if not train_candidates:
            st.caption("Train disabled until §1 Build creates at least one held_out folder.")
            return

        st.markdown("**Train on** (pick one train-preference-pair folder)")
        choice_rows = [
            {
                "folder": src["label"],
                "regime": src.get("regime"),
                "dims": len(src.get("counts") or {}),
                "total pairs": sum(int(v) for v in (src.get("counts") or {}).values()),
            }
            for src in train_candidates
        ]
        st.dataframe(pd.DataFrame(choice_rows).set_index("folder"), width="stretch")
        folder_labels = [r["folder"] for r in choice_rows]
        chosen_label = st.radio(
            "Folder for this run",
            folder_labels,
            index=0,
            horizontal=True,
            key="simple_train_folder",
            label_visibility="collapsed",
        )
        source = next(s for s in train_candidates if s["label"] == chosen_label)
        pairs_dir = Path(source["path"])
        want = matched if "size_matched" in chosen_label else dims
        present = [d for d in want if (pairs_dir / f"{d}.jsonl").is_file()]
        if not present:
            st.caption("No jsonl in that folder.")
            return

        step_col, rate_col = st.columns(2)
        steps = int(
            step_col.number_input("Steps", min_value=1, value=200, step=10, key="simple_steps")
        )
        learning_rate = float(
            rate_col.number_input(
                "Learning rate",
                min_value=1e-6,
                value=5e-5,
                format="%.6f",
                key="simple_lr",
            )
        )
        cached = training.list_cached_base_models(news) or [training.DEFAULT_BASE_MODEL]
        default_ix = (
            cached.index(training.DEFAULT_BASE_MODEL)
            if training.DEFAULT_BASE_MODEL in cached
            else 0
        )
        model_col, dl_col = st.columns([4, 1])
        base_model = model_col.selectbox(
            "Base model", cached, index=default_ix, key="simple_base_model"
        )
        if dl_col.button("Download…", key="simple_dl"):
            st.session_state["prefsum_model_download_open"] = True
        if st.session_state.get("prefsum_model_download_open"):
            base_model_download_dialog(self.contracts)

        try:
            label = training.checkpoint_run_label(
                news, pairs_dir, steps, learning_rate, base_model=base_model
            )
            st.caption(f"Checkpoint folder: `{label}` · adapters: {', '.join(present)}")
        except ValueError as exc:
            st.error(str(exc))
            label = None

        if st.button("Start training", type="primary", key="simple_train", disabled=not label):
            try:
                st.success(
                    training.start_training(
                        news, pairs_dir, steps, learning_rate, base_model=base_model
                    )
                )
            except Exception as exc:
                st.error(str(exc))

        if runs:
            st.caption(f"{len(runs)} checkpoint(s) on disk.")

    # --------------------------------------------------------------- jobs
    def _render_jobs(self, news: Path) -> None:
        jobs = current_jobs(news)
        if not jobs:
            return
        section("Jobs", "Active train / eval processes.")
        for job in jobs:
            frac, text = job_progress(job)
            st.progress(min(max(frac, 0.0), 1.0), text=f"{job.get('kind')}: {text}")
            if job.get("log"):
                with st.expander(f"Log · {job.get('label')}"):
                    st.code(log_tail(Path(job["log"])), language="text")

    # --------------------------------------------------------------- §3 eval
    def _render_eval(
        self,
        news: Path,
        data: PrefSumDataContract,
        runs: list[dict],
        frozen: ArticleSplit,
    ) -> None:
        counts = frozen.counts or {}
        section(
            "3 · Eval on ArticleSplit val / test ids",
            f"Fair scoring uses ids from §0 · val={counts.get('val', '—')} · "
            f"test={counts.get('test', '—')} (never mixed into held_out pairs).",
        )
        if not runs:
            st.info("Train a checkpoint first.")
            return
        if not frozen.exists:
            st.warning("Need a frozen ArticleSplit for leakage-aware eval.")
            return

        labels = [r["label"] for r in runs]
        # Initial index only. A checkpoint the user already picked stays put.
        if st.session_state.get("simple_eval_ckpt") not in labels:
            st.session_state["simple_eval_ckpt"] = labels[
                default_eval_checkpoint_index(news, labels)
            ]
        chosen = st.selectbox("Checkpoint", labels, key="simple_eval_ckpt")
        run = next(r for r in runs if r["label"] == chosen)
        level, status_line = short_checkpoint_status(run, frozen)
        if level == "error":
            st.error(status_line)
        elif level == "warning":
            st.warning(status_line)
        else:
            st.success(status_line)

        adapters = list(run.get("sets") or [])
        st.caption(
            f"Adapters in cluster: {', '.join(adapters) or '—'} · "
            f"base `{run.get('base_model') or '?'}`"
        )
        fair_ok = bool(frozen.exists) and run.get("held_out_eval_ok") is not False

        split = st.radio("Split", ("val", "test"), horizontal=True, key="simple_eval_split")
        b1, b2, b3 = st.columns(3)
        if b1.button(
            f"BERTScore · {split}", key="simple_bert", type="primary", disabled=not fair_ok
        ):
            try:
                st.success(
                    start_checkpoint_evaluation(news, chosen, metric="bert", split=split)
                )
            except Exception as exc:
                st.error(str(exc))
        if b2.button(f"LLM · {split}", key="simple_llm", disabled=not fair_ok):
            try:
                st.success(
                    start_checkpoint_evaluation(news, chosen, metric="llm", split=split)
                )
            except Exception as exc:
                st.error(str(exc))
        if b3.button(f"Lexical · {split}", key="simple_lex", disabled=not fair_ok):
            try:
                st.success(
                    start_checkpoint_evaluation(
                        news, chosen, metric="lexical", split=split
                    )
                )
            except Exception as exc:
                st.error(str(exc))

        score_labels = score_labels_for_checkpoint(news, chosen)
        if score_labels:
            view = st.selectbox(
                "Show means from score jsonl", score_labels, key="simple_means_label"
            )
            means = means_for_score_label(news, view)
            frame = means_frame(means) if means else None
            if frame is not None:
                st.dataframe(frame, width="stretch")
            else:
                st.caption("No means in that score file yet.")
        else:
            st.caption("No score jsonl for this checkpoint yet.")
        render_article_explorer(news, run, frozen)
