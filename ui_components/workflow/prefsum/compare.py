"""PrefSum compare panel (section 4 expander)."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import streamlit as st
from pydantic import BaseModel, ConfigDict

from uqlab.summarization.metrics import (
    bert_score_available,
    lexical_breakdown,
    lexical_metric_keys,
    metric_keys,
    metric_labels,
    non_h_bert_scores,
    non_h_breakdown,
    non_h_metric_keys,
)
from uqlab.ui_components.workflow.prefsum.helpers import (
    all_metrics_ab_frame,
    format_metric_value,
    format_word_list,
    overlap_label,
)
from uqlab.ui_components.workflow.prefsum.contracts import PrefSumContracts, PrefSumEvalContract


def _render_saved_metrics_caption(column, metrics: dict | None) -> None:
    """Show every saved metric key (not only the Across-checkpoints selection)."""
    if not metrics:
        column.caption("No saved metrics on this generation.")
        return
    labels = metric_labels()
    bits = []
    for key in metric_keys():
        if key not in metrics:
            continue
        value = metrics[key]
        if value is None or value != value:
            continue
        bits.append(f"{labels.get(key, key)}={format_metric_value(key, value)}")
    # Any extra keys from the score file not in METRICS.
    for key, value in sorted(metrics.items()):
        if key in labels or value is None or value != value:
            continue
        bits.append(f"{key}={value:.3f}" if isinstance(value, float) else f"{key}={value}")
    column.caption(" · ".join(bits) if bits else "No numeric metrics.")


def _render_metric_parts(
    column,
    label: str,
    parts: dict,
    saved: float | None,
    metric_key: str,
) -> None:
    score = parts.get("score")
    column.markdown(f"**{label}**")
    if score == score:
        column.metric(metric_labels().get(metric_key, metric_key), f"{score:.3f}")
    if saved is not None and saved == saved:
        if score == score and abs(score - saved) > 1e-4:
            column.caption(f"Saved: {saved:.3f} (differs — older eval or article clip)")
        else:
            column.caption(f"Saved: {saved:.3f}")
    column.code(parts.get("formula") or "", language="text")
    if parts.get("library") == "bert_score":
        column.caption(
            f"Library ``bert_score`` · model `{parts.get('model') or '—'}` · "
            "P→faithfulness, R→coverage (no token list)."
        )
        cov, faith = parts.get("coverage"), parts.get("faithfulness")
        if cov == cov and faith == faith:
            column.caption(f"R(cov)={cov:.3f} · P(faith)={faith:.3f}")
        return

    column.caption(
        f"counts · shared={parts.get('n_shared', '—')} · "
        f"article={parts.get('n_article', '—')} · "
        f"summary={parts.get('n_summary', '—')} "
        "(tokens ≥4 letters, German stopwords dropped)"
    )
    cov, faith = parts.get("coverage"), parts.get("faithfulness")
    if cov == cov and faith == faith:
        column.caption(f"cov={cov:.3f} · faith={faith:.3f}")
    column.markdown("Shared content words")
    column.write(format_word_list(parts.get("shared") or []))
    if metric_key == "lexical_faithfulness":
        column.markdown("In summary only (not in article)")
        column.write(format_word_list(parts.get("extra") or []))
    else:
        column.markdown("In article, missing from summary")
        column.write(format_word_list(parts.get("missing") or []))
        if metric_key == "lexical_f_score":
            column.markdown("In summary only (not in article)")
            column.write(format_word_list(parts.get("extra") or []))


def _render_preference_pair(
    contracts: PrefSumContracts,
    set_name: str,
    item_id: str,
    pair_path: Path | None,
) -> None:
    """Chosen/rejected for the selected article id, when a preference pair exists."""
    news: Path = contracts.root
    evaluation = contracts.evaluation
    pair, source = evaluation.find_preference_pair(
        news, set_name, item_id, preferred=pair_path
    )
    if pair is None:
        with st.expander(
            f"Preference pair · item `{item_id}` · `{set_name}` — none on file",
            expanded=False,
        ):
            st.markdown(
                "A **preference pair** is two model summaries of the same article, "
                "labeled **chosen** (preferred) vs **rejected** (worse) under the "
                f"`{set_name}` rule. Those pairs are the DPO training signal.\n\n"
                f"Item `{item_id}` has no `{set_name}` pair in the available jsonl files "
                "(common for held-out test articles that were never used to build this set)."
            )
        return

    source_note = ""
    if source is not None:
        try:
            source_note = source.resolve().relative_to(news.resolve()).as_posix()
        except ValueError:
            source_note = str(source)
    same_file = (
        pair_path is not None
        and source is not None
        and pair_path.resolve() == source.resolve()
    )
    winner = pair["chosen_model"]
    loser = pair["rejected_model"]
    title = (
        f"Preference pair · item `{item_id}` · `{set_name}`: "
        f"`{winner}` ≻ `{loser}`"
    )
    with st.expander(title, expanded=False):
        st.markdown(
            f"Under the **`{set_name}`** preference rule, two offline generators "
            f"summarized this article. **`{winner}`** was labeled **chosen** "
            f"(better) and **`{loser}`** **rejected** (worse). DPO trains the LoRA "
            f"adapter to prefer chosen over rejected."
        )
        if same_file:
            st.caption(
                f"This article **was in training** for the current checkpoint’s "
                f"`{set_name}` pairs → `{source_note}`."
            )
        else:
            st.caption(
                f"This article is on the **held-out test** split, so it was **not** "
                f"in this run’s training pairs. The texts below are a **reference** "
                f"pair from `{source_note}` (same `{set_name}` rule, often the "
                f"unsplit / all-data file) — useful to see what “chosen vs rejected” "
                f"looks like, not what this checkpoint trained on."
            )
        chosen, rejected = st.columns(2)
        chosen.markdown(
            f"**Chosen · `{winner}`** · "
            + ("complete" if pair.get("chosen_complete") else "truncated in file")
        )
        chosen.write(pair["chosen"])
        rejected.markdown(
            f"**Rejected · `{loser}`** · "
            + ("complete" if pair.get("rejected_complete") else "truncated in file")
        )
        rejected.write(pair["rejected"])


class CheckpointComparePanel(BaseModel):
    """UI object: two-checkpoint · one-article · all-adapters compare."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    contracts: PrefSumContracts

    def render(
        self,
        active_names: list[str],
        metric_key: str,
        pairs_paths: dict[str, str] | None = None,
    ) -> None:
        """Side-by-side generations for every adapter on two checkpoints.

        Focus preference set is chosen immediately above the pair / key-fact texts it
        controls — not above the all-adapter score table.
        """
        news: Path = self.contracts.root
        data = self.contracts.data
        evaluation: PrefSumEvalContract = self.contracts.evaluation
        pairs_paths = pairs_paths or {}
        probe = next((name for name in active_names if name != "base"), active_names[0])
        st.markdown("**Two checkpoints · one article · all adapters**")
        checkpoints = evaluation.checkpoints_with_metric(news, metric_key)
        if len(checkpoints) < 2:
            st.info("Need scores from at least two checkpoints to compare.")
            return
        # Probe labels only (full set-specific leak table sits under Focus below).
        overlaps = {
            name: evaluation.checkpoint_test_overlap(news, name, probe) for name in checkpoints
        }
        ordered = sorted(
            checkpoints,
            key=lambda name: (
                0 if overlaps[name].get("clean") else 1,
                overlaps[name].get("overlap_pct") or 0.0,
                name,
            ),
        )

        left_col, right_col, article_col = st.columns(3)
        left_labels = {f"{name} · {overlap_label(overlaps[name])}": name for name in ordered}
        left_pick = left_col.selectbox("Checkpoint A", list(left_labels), key="cmp-a")
        left_name = left_labels[left_pick]
        right_ordered = [name for name in ordered if name != left_name] or ordered
        right_labels = {
            f"{name} · {overlap_label(overlaps[name])}": name for name in right_ordered
        }
        right_pick = right_col.selectbox("Checkpoint B", list(right_labels), key="cmp-b")
        right_name = right_labels[right_pick]

        shared_items = evaluation.items_scored_on_checkpoints(news, metric_key, left_name, right_name)
        if not shared_items:
            st.warning("These two checkpoints share no scored test articles for this metric.")
            return
        left_leaked = overlaps[left_name].get("leaked_ids") or set()
        right_leaked = overlaps[right_name].get("leaked_ids") or set()

        def _article_sort_key(item: str) -> tuple:
            leaked_left = item in left_leaked
            leaked_right = item in right_leaked
            return (
                int(leaked_left) + int(leaked_right),
                int(leaked_left),
                int(leaked_right),
                int(item) if item.isdigit() else 10**12,
                item,
            )

        shared_items = sorted(shared_items, key=_article_sort_key)
        article_labels = {}
        for item in shared_items:
            marks = []
            if item in left_leaked:
                marks.append("in A train")
            if item in right_leaked:
                marks.append("in B train")
            suffix = f" · LEAK ({', '.join(marks)})" if marks else " · held-out"
            article_labels[f"{item}{suffix}"] = item
        item_pick = article_col.selectbox("Test article", list(article_labels), key="cmp-item")
        item_id = article_labels[item_pick]

        if item_id in left_leaked or item_id in right_leaked:
            parts = []
            if item_id in left_leaked:
                parts.append(f"`{left_name}`")
            if item_id in right_leaked:
                parts.append(f"`{right_name}`")
            st.error(
                f"Article `{item_id}` was in the training pairs of {' and '.join(parts)}. "
                "This score is not a clean held-out comparison."
            )
        else:
            st.success(
                f"Article `{item_id}` is held-out for both checkpoints "
                f"({overlaps[left_name]['overlap_pct']:.1f}% / "
                f"{overlaps[right_name]['overlap_pct']:.1f}% of the test set overlap their train pairs)."
            )

        left_scores = evaluation.article_adapter_scores(news, left_name, item_id, metric_key)
        right_scores = evaluation.article_adapter_scores(news, right_name, item_id, metric_key)
        adapters = evaluation.adapter_order(set(left_scores) | set(right_scores))
        metric_label = metric_labels().get(metric_key, metric_key)
        score_frame = pd.DataFrame(
            [
                {
                    "adapter": name,
                    left_name: left_scores.get(name, float("nan")),
                    right_name: right_scores.get(name, float("nan")),
                }
                for name in adapters
            ]
        ).set_index("adapter")
        st.markdown(f"**{metric_label} on item `{item_id}` · all adapters**")
        st.caption("Independent of the preference-set choice below.")
        st.dataframe(
            score_frame.style.format("{:.3f}", na_rep="—").background_gradient(
                cmap="RdYlGn", axis=None
            ),
            width="stretch",
        )

        st.markdown("**Generated summaries · every adapter**")
        st.caption("Independent of the preference-set choice below.")
        entries: dict[str, tuple[dict | None, dict | None]] = {}
        for adapter in adapters:
            entries[adapter] = (
                evaluation.scored_summary(news, left_name, adapter, item_id),
                evaluation.scored_summary(news, right_name, adapter, item_id),
            )
            left_entry, right_entry = entries[adapter]
            left_v = left_scores.get(adapter)
            right_v = right_scores.get(adapter)
            left_txt = f"{left_v:.3f}" if left_v is not None and left_v == left_v else "—"
            right_txt = f"{right_v:.3f}" if right_v is not None and right_v == right_v else "—"
            with st.expander(f"`{adapter}` · A={left_txt} / B={right_txt}", expanded=False):
                a_col, b_col = st.columns(2)
                for column, entry, name in (
                    (a_col, left_entry, left_name),
                    (b_col, right_entry, right_name),
                ):
                    if entry is None:
                        column.warning(f"No summary for `{adapter}` in `{name}`")
                        continue
                    status = (
                        "complete generation"
                        if entry.get("complete")
                        else "cuts off (max tokens)"
                    )
                    column.markdown(f"**{name}** · `{adapter}` · {status}")
                    column.write(entry.get("summary") or "_(empty)_")
                    _render_saved_metrics_caption(column, entry.get("metrics"))

        st.divider()
        st.markdown("**Choose preference set → texts below**")
        set_name = st.selectbox(
            "Preference set for the pair + key-fact / metric-detail texts below",
            active_names,
            key="focus-set-eval",
        )
        st.caption(
            f"Only the blocks under this control use `{set_name}`: train/test overlap table, "
            "preference pair (chosen/rejected), and key-fact or lexical breakdown. "
            "The all-adapter score table and generation list above stay as-is."
        )
        pair_path = data.resolve_pairs_path(news, pairs_paths.get(set_name))
        focus = set_name if set_name in (adapters or [set_name]) else (adapters or [set_name])[0]

        def _pairs_folder(info: dict) -> str:
            path = info.get("pairs_path")
            if path is None:
                return "—"
            text = Path(path).resolve().as_posix()
            marker = "/outputs/dpo_pairs/"
            if marker in text:
                return text.split(marker, 1)[1].rsplit("/", 1)[0]
            return Path(path).parent.name

        def _continued_from(label: str) -> str:
            match = re.fullmatch(r"(.+)_plus\d+", label)
            return match.group(1) if match else "—"

        focus_overlaps = {
            name: evaluation.checkpoint_test_overlap(news, name, set_name) for name in ordered
        }

        def _parent_train_overlap(label: str) -> tuple[str, object, object]:
            parent = _continued_from(label)
            if parent == "—":
                return "—", None, None
            child_ids = focus_overlaps[label].get("train_ids") or set()
            parent_info = focus_overlaps.get(parent) or evaluation.checkpoint_test_overlap(
                news, parent, set_name
            )
            parent_ids = parent_info.get("train_ids") or set()
            if not parent_ids and not child_ids:
                return parent, 0, 0.0
            shared = child_ids & parent_ids
            denom = len(parent_ids) or len(child_ids) or 1
            pct = 100.0 * len(shared) / denom
            return parent, len(shared), round(pct, 1)

        st.markdown(f"**Train / test overlap · `{set_name}` pair file**")
        leak_rows = []
        for name in ordered:
            parent, vs_n, vs_pct = _parent_train_overlap(name)
            leak_rows.append(
                {
                    "checkpoint": name,
                    "pairs": _pairs_folder(focus_overlaps[name]),
                    "continued_from": parent,
                    "vs_parent_train_n": vs_n,
                    "vs_parent_train_%": vs_pct,
                    "test_overlap_%": round(focus_overlaps[name]["overlap_pct"], 1),
                    "leaked_test_articles": focus_overlaps[name]["overlap_count"],
                    "test_size": focus_overlaps[name]["test_size"],
                    "train_articles": focus_overlaps[name]["train_size"],
                    "status": "clean" if focus_overlaps[name]["clean"] else "LEAK",
                }
            )
        st.dataframe(pd.DataFrame(leak_rows).set_index("checkpoint"), width="stretch")

        _render_preference_pair(self.contracts, focus, item_id, pair_path)

        article_full = evaluation.article_by_id(news, item_id)
        article = article_full[:1400]
        preview = (article_full or "").replace("\n", " ").strip()
        preview = (preview[:180] + "…") if len(preview) > 180 else preview
        with st.expander(
            f"Original article · item `{item_id}`" + (f" — {preview}" if preview else ""),
            expanded=False,
        ):
            st.write(article_full or "_(article not found in annotations_clean.jsonl)_")
            if article_full and len(article_full) > 1400:
                st.caption("Lexical / LLM scoring uses the first 1400 characters of this article.")

        score_judge_a = evaluation.saved_llm_judge_model(news, left_name)
        score_judge_b = evaluation.saved_llm_judge_model(news, right_name)
        score_judge = score_judge_a or score_judge_b or "qwen3.5:2b"
        ollama_models = evaluation.list_ollama_models()
        judge_choices = list(dict.fromkeys([score_judge, *ollama_models, "qwen3.5:2b"]))
        judge_default = (
            judge_choices.index(score_judge) if score_judge in judge_choices else 0
        )
        judge_model = st.selectbox(
            "LLM judge (Ollama) — for key-fact texts below",
            judge_choices,
            index=judge_default,
            key="cmp-judge-model",
            help="Used for key-fact extraction / alignment. Saved llm_coverage scores keep the judge that wrote *_llm.jsonl.",
        )
        cache_a = evaluation.load_coverage_explain(
            news, left_name, focus, item_id, judge_model=judge_model
        )
        cache_b = evaluation.load_coverage_explain(
            news, right_name, focus, item_id, judge_model=judge_model
        )
        st.caption(
            f"Key-fact cache for `{focus}` + `{judge_model}`: "
            f"A={'hit' if cache_a else 'miss'} · B={'hit' if cache_b else 'miss'}."
        )
        if score_judge_a and score_judge_b and score_judge_a != score_judge_b:
            st.warning(
                f"The two checkpoints were scored with different judges "
                f"(`{score_judge_a}` vs `{score_judge_b}`)."
            )
        elif judge_model != score_judge:
            st.info(
                f"Key-fact explain will use `{judge_model}`, but the table’s llm_coverage "
                f"numbers were judged with `{score_judge}`."
            )

        left = entries.get(focus, (None, None))[0]
        right = entries.get(focus, (None, None))[1]
        if left is None or right is None:
            st.info(f"No paired summaries for preference set `{focus}` on both checkpoints.")
            return

        st.markdown(
            f"**All saved metrics · `{focus}`** "
            "(every key on the score files — not only the Dimension above)"
        )
        all_frame = all_metrics_ab_frame(
            left.get("metrics") or {},
            right.get("metrics") or {},
            left_name,
            right_name,
        )
        if all_frame.empty:
            st.caption("No metrics saved on these generations yet.")
        else:
            score_cols = [left_name, right_name]
            st.dataframe(
                all_frame.drop(columns=["label"], errors="ignore").style.format(
                    "{:.3f}", na_rep="—"
                ).background_gradient(subset=score_cols, cmap="RdYlGn", axis=None),
                width="stretch",
            )
            st.caption(
                "Rows = metric keys (`lexical_*`, `non_h_*`, `llm_*`, length). "
                "LLM cells are 1–5; lexical = word overlap; non_h = BERTScore."
            )

        if article:
            st.markdown(f"**Lexical breakdowns · `{focus}`** (all three overlap metrics)")
            st.caption(
                "Content words = tokens ≥4 letters minus German stopwords. "
                "Coverage = shared/article; faithfulness = shared/summary; "
                "F-score = harmonic mean of those two."
            )
            for lex_key in lexical_metric_keys():
                left_parts = lexical_breakdown(
                    left.get("summary") or "", article, lex_key
                )
                right_parts = lexical_breakdown(
                    right.get("summary") or "", article, lex_key
                )
                left_s = left_parts.get("score")
                right_s = right_parts.get("score")
                left_txt = f"{left_s:.3f}" if left_s == left_s else "—"
                right_txt = f"{right_s:.3f}" if right_s == right_s else "—"
                with st.expander(
                    f"{metric_labels().get(lex_key, lex_key)} · "
                    f"A={left_txt} / B={right_txt}",
                    expanded=(lex_key == "lexical_coverage"),
                ):
                    build_a, build_b = st.columns(2)
                    _render_metric_parts(
                        build_a,
                        left_name,
                        left_parts,
                        (left.get("metrics") or {}).get(lex_key),
                        lex_key,
                    )
                    _render_metric_parts(
                        build_b,
                        right_name,
                        right_parts,
                        (right.get("metrics") or {}).get(lex_key),
                        lex_key,
                    )

            st.markdown(
                f"**Non-heuristic (BERTScore) · `{focus}`** "
                "(P≈faithfulness, R≈coverage)"
            )
            st.caption(
                "Library ``bert-score`` with `bert-base-multilingual-cased`. "
                "Runs on demand (loads a small encoder once)."
            )
            cache_key = f"non_h_bert::{focus}::{item_id}::{left_name}::{right_name}"
            if not bert_score_available():
                st.info(
                    "Install `bert-score` to enable non_h_* metrics "
                    "(`uv add bert-score` in uqlab-streamlit)."
                )
            elif st.button(
                "Compute non_h coverage / faithfulness",
                key=f"btn-non-h-bert-{focus}-{item_id}",
            ):
                with st.spinner("BERTScore…"):
                    try:
                        left_scores = non_h_bert_scores(
                            left.get("summary") or "", article
                        )
                        right_scores = non_h_bert_scores(
                            right.get("summary") or "", article
                        )
                        st.session_state[cache_key] = {
                            "left": left_scores,
                            "right": right_scores,
                        }
                    except Exception as exc:
                        st.error(str(exc))
            cached = st.session_state.get(cache_key)
            if cached:
                for nh_key in non_h_metric_keys():
                    left_parts = non_h_breakdown(
                        left.get("summary") or "",
                        article,
                        nh_key,
                        scores=cached["left"],
                    )
                    right_parts = non_h_breakdown(
                        right.get("summary") or "",
                        article,
                        nh_key,
                        scores=cached["right"],
                    )
                    left_s = left_parts.get("score")
                    right_s = right_parts.get("score")
                    left_txt = f"{left_s:.3f}" if left_s == left_s else "—"
                    right_txt = f"{right_s:.3f}" if right_s == right_s else "—"
                    with st.expander(
                        f"{metric_labels().get(nh_key, nh_key)} · "
                        f"A={left_txt} / B={right_txt}",
                        expanded=(nh_key == "non_h_coverage"),
                    ):
                        build_a, build_b = st.columns(2)
                        _render_metric_parts(
                            build_a,
                            left_name,
                            left_parts,
                            (left.get("metrics") or {}).get(nh_key),
                            nh_key,
                        )
                        _render_metric_parts(
                            build_b,
                            right_name,
                            right_parts,
                            (right.get("metrics") or {}).get(nh_key),
                            nh_key,
                        )

        st.markdown(f"**LLM coverage key facts · `{focus}`**")
        st.caption(
            "Saved `llm_coverage` / `llm_faithfulness` are FeedSum C3 (1–5). "
            "Key facts below are C4 alignment — independent of the Metric dropdown above."
        )
        judge_a, judge_b = st.columns(2)
        for column, entry, name in (
            (judge_a, left, left_name),
            (judge_b, right, right_name),
        ):
            cov = (entry.get("metrics") or {}).get("llm_coverage")
            faith = (entry.get("metrics") or {}).get("llm_faithfulness")
            column.metric(
                f"{name} · llm_coverage",
                f"{cov:.0f} / 5" if cov is not None and cov == cov else "—",
            )
            faith_txt = (
                f"{faith:.0f}/5" if faith is not None and faith == faith else "—"
            )
            column.caption(f"llm_faithfulness: {faith_txt}")
        left_cached = evaluation.load_coverage_explain(
            news, left_name, focus, item_id, judge_model=judge_model
        )
        right_cached = evaluation.load_coverage_explain(
            news, right_name, focus, item_id, judge_model=judge_model
        )
        if left_cached and right_cached:
            st.session_state["coverage_explain"] = {
                "item_id": item_id,
                "left": left_name,
                "right": right_name,
                "set_name": focus,
                "judge": judge_model,
                "a": left_cached,
                "b": right_cached,
            }
        if st.button("Show key facts and rationale", key="explain-llm-coverage"):
            with st.spinner(
                f"Extracting key facts with `{judge_model}` and aligning both summaries…"
            ):
                try:
                    left_explain = evaluation.explain_llm_coverage(
                        news,
                        checkpoint=left_name,
                        model=focus,
                        item_id=item_id,
                        summary=left.get("summary") or "",
                        article=article,
                        judge_model=judge_model,
                    )
                    right_explain = evaluation.explain_llm_coverage(
                        news,
                        checkpoint=right_name,
                        model=focus,
                        item_id=item_id,
                        summary=right.get("summary") or "",
                        article=article,
                        judge_model=judge_model,
                    )
                except Exception as exc:
                    st.error(str(exc))
                else:
                    st.session_state["coverage_explain"] = {
                        "item_id": item_id,
                        "left": left_name,
                        "right": right_name,
                        "set_name": focus,
                        "judge": judge_model,
                        "a": left_explain,
                        "b": right_explain,
                    }
        cached = st.session_state.get("coverage_explain") or {}
        if (
            cached.get("item_id") == item_id
            and cached.get("left") == left_name
            and cached.get("right") == right_name
            and cached.get("set_name") == focus
            and cached.get("judge") == judge_model
        ):
            facts = cached["a"].get("key_facts") or cached["b"].get("key_facts") or []
            st.markdown("**Article key facts**")
            if facts:
                for index, fact in enumerate(facts, start=1):
                    st.write(f"{index}. {fact}")
            else:
                st.write("_(none)_")
            exp_a, exp_b = st.columns(2)
            for column, name, payload in (
                (exp_a, left_name, cached["a"]),
                (exp_b, right_name, cached["b"]),
            ):
                column.markdown(f"**{name} · `{focus}`**")
                column.write(payload.get("rationale") or "")
                ratio = payload.get("coverage_ratio")
                if ratio == ratio:
                    column.caption(f"Key-fact coverage: {ratio:.0%}")
                column.markdown("Covered")
                covered = payload.get("covered") or []
                column.write("\n".join(f"• {fact}" for fact in covered) if covered else "—")
                column.markdown("Missing")
                missing = payload.get("missing") or []
                column.write("\n".join(f"• {fact}" for fact in missing) if missing else "—")

