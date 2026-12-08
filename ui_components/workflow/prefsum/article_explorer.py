"""Article lanes for one checkpoint adapter: train, val, and test.

Val and test points are the gap versus the base summary of the same article.
When both splits have an LLM grade, they sit side by side and train stays
outside that view. Train points have no generated summary.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from uqlab.summarization.annotated_news_eval import (
    article_by_id,
    dpo_scores_root,
    pair_by_item_id,
)
from uqlab.summarization.metrics import repair_display_text
from uqlab.summarization.annotated_pair_data import ArticleSplit, resolve_pairs_path
from uqlab.ui_components.workflow.prefsum.helpers import section

_LANES = ("train", "val", "test")
_LLM_SCALE = "LLM coverage grade"
_COLORS = {
    "worse than base": "#c23b22",
    "same as base": "#6b7280",
    "better than base": "#1f8a4c",
    "not scored": "#d1d5db",
    "train pairs only": "#3b6ea5",
}
_EPS = 0.005


def default_eval_checkpoint_index(news: Path, labels: list[str]) -> int:
    """Newest-first index for the §3 checkpoint box.

    Prefer a label whose val ``{label}_llm.jsonl`` and test
    ``{label}_test_llm.jsonl`` both grade an adapter against base, so the map
    can open on those two lanes. A file that only stores base does not count.
    If none have both grades, use the first label that still has both files,
    then the first that has either file.
    Callers apply this only when the session has no choice yet.
    """
    root = dpo_scores_root(news)
    both_files: int | None = None
    either: int | None = None
    for index, label in enumerate(labels):
        val_path = root / f"{label}_llm.jsonl"
        test_path = root / f"{label}_test_llm.jsonl"
        has_val = val_path.is_file()
        has_test = test_path.is_file()
        if has_val and has_test and _llm_file_has_move(val_path) and _llm_file_has_move(test_path):
            return index
        if both_files is None and has_val and has_test:
            both_files = index
        if either is None and (has_val or has_test):
            either = index
    if both_files is not None:
        return both_files
    return 0 if either is None else either


def _llm_file_has_move(path: Path) -> bool:
    """True when the jsonl has ``llm_coverage`` for base and for another model."""
    if not path.is_file():
        return False
    saw_base = False
    saw_adapter = False
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                number = row.get("llm_coverage")
                if number is None or number != number:
                    continue
                model = str(row.get("model") or "")
                if model == "base":
                    saw_base = True
                elif model:
                    saw_adapter = True
                if saw_base and saw_adapter:
                    return True
    except (OSError, json.JSONDecodeError):
        return False
    return False


def render_article_explorer(
    news: Path, run: dict[str, Any], frozen: ArticleSplit
) -> None:
    """Adapter lines for the checkpoint already chosen in §3."""
    section(
        "Article map",
        "Each line is one article. The left dot is the base score, the right dot is this adapter. "
        "The line is where that article moved. Val and test sit side by side when both have an LLM grade.",
    )
    if not frozen.exists:
        st.caption("Need a frozen split.")
        return
    checkpoint = str(run["label"])
    adapters = list(run.get("sets") or [])
    if not adapters:
        st.caption("This checkpoint has no adapter folders.")
        return
    adapter = st.selectbox(
        "Adapter", adapters, key=f"explorer_adapter_{checkpoint}"
    )
    with st.spinner("Loading articles…"):
        rows = _article_rows(news, frozen, run, adapter)
    focus = _focus_lanes(rows)
    figure = _lane_figure(rows, focus)
    selection = st.plotly_chart(
        figure,
        width="stretch",
        on_select="rerun",
        selection_mode="points",
        key=f"explorer_chart_{checkpoint}_{adapter}",
    )
    _legend_counts([row for row in rows if row["split"] in focus])
    scales = {
        row["scale"]
        for row in rows
        if row["split"] in focus and row["scale"] not in ("", "pairs")
    }
    if len(scales) > 1:
        st.caption(
            "Val and test use different units on this checkpoint: "
            + " and ".join(sorted(scales))
            + ". Compare points inside one lane."
        )
    picked = _selected_point(selection)
    if picked is None:
        st.caption("Click a point to open that article.")
        return
    match = next(
        (
            row
            for row in rows
            if row["item_id"] == picked[0] and row["split"] == picked[1]
        ),
        None,
    )
    if match is not None:
        _detail(news, run, adapter, match)


def _article_rows(
    news: Path, frozen: ArticleSplit, run: dict[str, Any], adapter: str
) -> list[dict[str, Any]]:
    """One row per split id, with the gap versus base when a score exists."""
    checkpoint = str(run["label"])
    pair_counts = _pair_counts(news, run, adapter)
    rows: list[dict[str, Any]] = []
    for split in _LANES:
        ids = list(getattr(frozen, split) or [])
        scored = _split_scores(news, checkpoint, split) if split != "train" else {}
        scale = _scale_name(scored)
        for item_id in ids:
            pair_n = pair_counts.get(item_id, 0)
            if split == "train":
                rows.append(
                    _row(
                        item_id,
                        split,
                        "train pairs only",
                        0.0,
                        None,
                        None,
                        pair_n,
                        "pairs",
                    )
                )
                continue
            adapter_value = _model_value(scored, item_id, adapter)
            base_value = _model_value(scored, item_id, "base")
            if adapter_value is None or base_value is None:
                rows.append(
                    _row(item_id, split, "not scored", 0.0, adapter_value, base_value, pair_n, scale)
                )
                continue
            gap = adapter_value - base_value
            if gap < -_EPS:
                relation = "worse than base"
            elif gap > _EPS:
                relation = "better than base"
            else:
                relation = "same as base"
            rows.append(
                _row(item_id, split, relation, gap, adapter_value, base_value, pair_n, scale)
            )
    return rows


def _row(
    item_id: str,
    split: str,
    relation: str,
    gap: float,
    adapter_value: float | None,
    base_value: float | None,
    pair_n: int,
    scale: str,
) -> dict[str, Any]:
    return {
        "item_id": str(item_id),
        "split": split,
        "relation": relation,
        "gap": gap,
        "adapter_value": adapter_value,
        "base_value": base_value,
        "pair_n": pair_n,
        "scale": scale,
    }


def _focus_lanes(rows: list[dict[str, Any]]) -> tuple[str, ...]:
    """Val beside test when both have LLM rows. Otherwise train plus the one split."""
    val_llm = _split_has_llm_rows(rows, "val")
    test_llm = _split_has_llm_rows(rows, "test")
    if val_llm and test_llm:
        return ("val", "test")
    val_data = val_llm or _split_has_pair_scores(rows, "val")
    test_data = test_llm or _split_has_pair_scores(rows, "test")
    if val_data and test_data:
        return ("val", "test")
    if val_data:
        return ("train", "val")
    if test_data:
        return ("train", "test")
    return ("train", "val", "test")


def _split_has_llm_rows(rows: list[dict[str, Any]], split: str) -> bool:
    """This adapter has an LLM grade against base on the split."""
    return any(
        row["split"] == split
        and row["scale"] == _LLM_SCALE
        and row["base_value"] is not None
        and row["adapter_value"] is not None
        for row in rows
    )


def _split_has_pair_scores(rows: list[dict[str, Any]], split: str) -> bool:
    return any(
        row["split"] == split
        and row["base_value"] is not None
        and row["adapter_value"] is not None
        for row in rows
    )


def _drawn_splits(focus: tuple[str, ...]) -> tuple[str, ...]:
    """Train stays in the figure when val and test are the view, outside that range."""
    if focus == ("val", "test"):
        return ("train", "val", "test")
    return focus


def _lane_centers(focus: tuple[str, ...]) -> dict[str, float]:
    centers = {split: float(index) for index, split in enumerate(focus)}
    parked = [split for split in _drawn_splits(focus) if split not in centers]
    for offset, split in enumerate(parked, start=1):
        centers[split] = -1.6 * offset
    return centers


def _lane_figure(rows: list[dict[str, Any]], focus: tuple[str, ...]) -> go.Figure:
    """Short slope per article: base score on the left, adapter score on the right."""
    figure = go.Figure()
    drawn = _drawn_splits(focus)
    centers = _lane_centers(focus)
    plotted = [row for row in rows if row["split"] in drawn]
    focus_rows = [row for row in rows if row["split"] in focus]
    floor = _score_floor(focus_rows)
    scored = [
        row
        for row in plotted
        if row["base_value"] is not None and row["adapter_value"] is not None
    ]
    if scored:
        figure.add_trace(
            go.Scatter(
                x=[_end_x(row, "base", centers) for row in scored],
                y=[row["base_value"] for row in scored],
                mode="markers",
                name="base",
                marker={
                    "color": "#d1d5db",
                    "size": 7,
                    "symbol": "circle",
                    "line": {"width": 1, "color": "#9ca3af"},
                },
                customdata=[_custom(row) for row in scored],
                hovertemplate="article %{customdata[0]} · %{customdata[1]}<br>%{customdata[2]}<extra>base</extra>",
            )
        )
    for relation, color in _COLORS.items():
        group = [row for row in plotted if row["relation"] == relation]
        if not group:
            continue
        linked = [
            row
            for row in group
            if row["base_value"] is not None and row["adapter_value"] is not None
        ]
        if linked:
            xs: list[float | None] = []
            ys: list[float | None] = []
            for row in linked:
                xs += [_end_x(row, "base", centers), _end_x(row, "adapter", centers), None]
                ys += [row["base_value"], row["adapter_value"], None]
            figure.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name=relation,
                    showlegend=False,
                    line={"color": color, "width": 1.5},
                    hoverinfo="skip",
                )
            )
        in_focus = any(row["split"] in focus for row in group)
        figure.add_trace(
            go.Scatter(
                x=[_marker_x(row, centers) for row in group],
                y=[_marker_y(row, floor) for row in group],
                mode="markers",
                name=relation,
                showlegend=in_focus,
                marker={"color": color, "size": 8, "line": {"width": 0}},
                customdata=[_custom(row) for row in group],
                hovertemplate=(
                    "article %{customdata[0]} · %{customdata[1]}<br>"
                    "%{customdata[2]}<extra>" + relation + "</extra>"
                ),
            )
        )
    tickvals, ticktext = _focus_ticks(centers, focus)
    figure.update_layout(
        height=520,
        xaxis={
            "tickmode": "array",
            "tickvals": tickvals,
            "ticktext": ticktext,
            "range": _focus_x_range(centers, focus),
            "title": "From base to this adapter",
        },
        yaxis=_y_axis(focus_rows, floor),
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "title": {"text": "Move"},
        },
        margin={"l": 48, "r": 16, "t": 72, "b": 48},
    )
    return figure


def _focus_ticks(
    centers: dict[str, float], focus: tuple[str, ...]
) -> tuple[list[float], list[str]]:
    tickvals: list[float] = []
    ticktext: list[str] = []
    for split in focus:
        center = centers[split]
        if split == "train":
            tickvals.append(center)
            ticktext.append("Train")
            continue
        name = "Val" if split == "val" else "Test"
        tickvals.extend((center - 0.22, center + 0.22))
        ticktext.extend((f"{name} base", f"{name} adapter"))
    return tickvals, ticktext


def _focus_x_range(centers: dict[str, float], focus: tuple[str, ...]) -> list[float]:
    lefts: list[float] = []
    rights: list[float] = []
    for split in focus:
        center = centers[split]
        pad = 0.42 if split == "train" else 0.5
        lefts.append(center - pad)
        rights.append(center + pad)
    return [min(lefts), max(rights)]


def _y_axis(rows: list[dict[str, Any]], floor: float) -> dict[str, Any]:
    scales = sorted({row["scale"] for row in rows if row["scale"] not in ("", "pairs")})
    title = "LLM coverage grade" if scales == [_LLM_SCALE] else (" · ".join(scales) or "Score")
    axis: dict[str, Any] = {"title": title, "zeroline": False}
    if title == "LLM coverage grade":
        axis["dtick"] = 1
    values = [
        float(value)
        for row in rows
        for value in (row["base_value"], row["adapter_value"])
        if value is not None
    ]
    if not values:
        return axis
    high = max(values)
    pad = max((high - floor) * 0.08, 0.25)
    axis["range"] = [floor - 0.2, high + pad]
    return axis


def _custom(row: dict[str, Any]) -> list[str]:
    return [row["item_id"], row["split"], _hover_line(row)]


def _hover_line(row: dict[str, Any]) -> str:
    if row["split"] == "train":
        return f"{row['pair_n']} training pair(s) · no generated score"
    if row["adapter_value"] is None or row["base_value"] is None:
        return "not scored"
    return (
        f"{row['scale']}: base {row['base_value']:.3f} → {row['adapter_value']:.3f}"
    )


def _jitter(row: dict[str, Any]) -> float:
    digest = hashlib.md5(row["item_id"].encode()).hexdigest()
    return (int(digest[:6], 16) / 0xFFFFFF) * 0.16 - 0.08


def _end_x(row: dict[str, Any], end: str, centers: dict[str, float]) -> float:
    center = centers[row["split"]]
    side = -0.22 if end == "base" else 0.22
    return center + side + _jitter(row)


def _marker_x(row: dict[str, Any], centers: dict[str, float]) -> float:
    if row["base_value"] is not None and row["adapter_value"] is not None:
        return _end_x(row, "adapter", centers)
    if row["base_value"] is not None:
        return _end_x(row, "base", centers)
    if row["adapter_value"] is not None:
        return _end_x(row, "adapter", centers)
    return centers[row["split"]] + _jitter(row)


def _marker_y(row: dict[str, Any], floor: float) -> float:
    if row["relation"] == "train pairs only":
        return floor
    if row["adapter_value"] is not None:
        return float(row["adapter_value"])
    if row["base_value"] is not None:
        return float(row["base_value"])
    return floor


def _score_floor(rows: list[dict[str, Any]]) -> float:
    values = [
        float(value)
        for row in rows
        for value in (row["base_value"], row["adapter_value"])
        if value is not None
    ]
    if not values:
        return 0.0
    low = min(values)
    high = max(values)
    return low - max((high - low) * 0.12, 0.05)


def _legend_counts(rows: list[dict[str, Any]]) -> None:
    counts = {name: sum(row["relation"] == name for row in rows) for name in _COLORS}
    st.caption(
        " · ".join(f"{name}: {count}" for name, count in counts.items() if count)
    )


def _selected_point(selection: Any) -> tuple[str, str] | None:
    points = getattr(getattr(selection, "selection", None), "points", None)
    if not points and isinstance(selection, dict):
        points = selection.get("selection", {}).get("points")
    if not points:
        return None
    custom = points[0].get("customdata")
    if not custom or len(custom) < 2:
        return None
    return str(custom[0]), str(custom[1])


def _detail(news: Path, run: dict[str, Any], adapter: str, row: dict[str, Any]) -> None:
    item_id = row["item_id"]
    st.subheader(f"{row['split']} · article {item_id}")
    if row["adapter_value"] is not None:
        st.write(
            f"{row['scale']}: adapter {row['adapter_value']:.3f} · "
            f"base {row['base_value']:.3f} · gap {row['gap']:+.3f}"
        )
    title, article = _title_and_article(news, item_id)
    if title:
        st.markdown(f"**{title}**")
    if row["split"] == "train":
        _train_detail(news, run, adapter, item_id, row["pair_n"])
    else:
        label = run["label"] if row["split"] == "val" else f"{run['label']}_test"
        _scored_detail(news, label, adapter, item_id)
    with st.expander("Source article"):
        st.write(article or "No article text for this id.")


def _train_detail(
    news: Path, run: dict[str, Any], adapter: str, item_id: str, pair_n: int
) -> None:
    st.caption(f"{pair_n} training pair(s) for this article in `{adapter}`.")
    path = _adapter_pairs_path(news, run, adapter)
    pair = pair_by_item_id(path, item_id) if path is not None else None
    if pair is None:
        st.info("No chosen/rejected pair for this article in that adapter file.")
        return
    left, right = st.columns(2)
    left.markdown(f"**Chosen** · {pair.get('chosen_model') or ''}")
    left.write(pair.get("chosen") or "")
    right.markdown(f"**Rejected** · {pair.get('rejected_model') or ''}")
    right.write(pair.get("rejected") or "")


def _scored_detail(news: Path, label: str, adapter: str, item_id: str) -> None:
    adapter_text = _saved_summary(news, label, adapter, item_id)
    base_text = _saved_summary(news, label, "base", item_id)
    left, right = st.columns(2)
    left.markdown(f"**{adapter}**")
    left.write(adapter_text or "_(no summary)_")
    right.markdown("**base**")
    right.write(base_text or "_(no summary)_")
    facts = _keyfact_alignment(news, label, adapter, item_id)
    if not facts:
        return
    covered = facts.get("covered") or []
    missing = facts.get("missing") or []
    st.markdown(
        f"Key facts {facts.get('n_covered', len(covered))}/{facts.get('n_key_facts', 0)}"
    )
    if covered:
        st.markdown("Covered: " + "; ".join(str(item) for item in covered))
    if missing:
        st.markdown("Missing: " + "; ".join(str(item) for item in missing))


def _title_and_article(news: Path, item_id: str) -> tuple[str, str]:
    article = article_by_id(news, item_id)
    path = news / "data" / "annotations_clean.jsonl"
    title = ""
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if str(row.get("item_id")) == str(item_id):
                    title = str(row.get("title") or "")
                    break
    return title, article


def _split_scores(news: Path, checkpoint: str, split: str) -> dict[str, Any]:
    """item → model → value, plus which scale those values use."""
    label = checkpoint if split == "val" else f"{checkpoint}_test"
    root = dpo_scores_root(news)
    llm_path = root / f"{label}_llm.jsonl"
    plain_path = root / f"{label}.jsonl"
    values: dict[str, dict[str, float]] = {}
    # The chart grade is llm_coverage whenever the LLM file exists.
    # Key-fact lists stay in the click detail; they do not set the axis.
    if llm_path.is_file():
        _fill_jsonl_metric(llm_path, "llm_coverage", values)
        return {"values": values, "scale": _LLM_SCALE}
    if plain_path.is_file():
        _fill_jsonl_metric(plain_path, "llm_coverage", values)
        if values:
            return {"values": values, "scale": _LLM_SCALE}
        _fill_jsonl_metric(plain_path, "non_h_coverage", values)
        if values:
            return {"values": values, "scale": "BERT coverage"}
    if _any_keyfacts(news, label):
        _fill_keyfacts(news, label, values)
        if values:
            return {"values": values, "scale": "key-fact share"}
    return {"values": values, "scale": ""}


def _scale_name(scored: dict[str, Any]) -> str:
    return str(scored.get("scale") or "")


def _model_value(scored: dict[str, Any], item_id: str, model: str) -> float | None:
    value = (scored.get("values") or {}).get(item_id, {}).get(model)
    if value is None or value != value:
        return None
    return float(value)


def _any_keyfacts(news: Path, run_stem: str) -> bool:
    root = news / "data" / "judge"
    if not root.is_dir():
        return False
    return any((folder / run_stem).is_dir() for folder in root.iterdir() if folder.is_dir())


def _fill_keyfacts(news: Path, run_stem: str, values: dict[str, dict[str, float]]) -> None:
    root = news / "data" / "judge"
    if not root.is_dir():
        return
    for folder in root.iterdir():
        run_dir = folder / run_stem
        if not run_dir.is_dir():
            continue
        for path in run_dir.glob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            ratio = payload.get("coverage_ratio")
            if ratio is None or ratio != ratio:
                continue
            values.setdefault(folder.name, {})[path.stem] = float(ratio)


def _fill_jsonl_metric(path: Path, metric: str, values: dict[str, dict[str, float]]) -> None:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            number = row.get(metric)
            if number is None or number != number:
                continue
            values.setdefault(str(row.get("item_id")), {})[str(row.get("model"))] = float(number)


def _pair_counts(news: Path, run: dict[str, Any], adapter: str) -> dict[str, int]:
    path = _adapter_pairs_path(news, run, adapter)
    counts: dict[str, int] = {}
    if path is None or not path.is_file():
        return counts
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item_id = str(json.loads(line).get("item_id"))
            counts[item_id] = counts.get(item_id, 0) + 1
    return counts


def _adapter_pairs_path(news: Path, run: dict[str, Any], adapter: str) -> Path | None:
    raw = (run.get("pairs_paths") or {}).get(adapter)
    if not raw:
        return None
    resolved = resolve_pairs_path(news, str(raw))
    return Path(resolved) if resolved is not None else None


def _saved_summary(news: Path, label: str, model: str, item_id: str) -> str:
    """Summary text from the score jsonl. The LLM file stores the text too."""
    root = dpo_scores_root(news)
    target = str(item_id)
    for name in (f"{label}_llm.jsonl", f"{label}.jsonl"):
        path = root / name
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if str(row.get("model")) != model or str(row.get("item_id")) != target:
                    continue
                text = repair_display_text(str(row.get("summary") or ""))
                if text:
                    return text
    return ""


def _keyfact_alignment(news: Path, label: str, adapter: str, item_id: str) -> dict[str, Any] | None:
    path = news / "data" / "judge" / str(item_id) / f"{label}_llm" / f"{adapter}.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None

