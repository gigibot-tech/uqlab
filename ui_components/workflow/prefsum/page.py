"""PrefSum page — UI only. Domain logic enters via ``self.contracts``.

Read path (do not start at the bottom of this file):

  streamlit_app_prefsum.py
    └─ build_contracts()  → PrefSumContracts(root, data, training, evaluation)
    └─ PrefSumPage(contracts).render()   ← jump here (end of file)
          ├─ §0 DataPreprocessingSection → contracts.data.article_split_info /
          │     preview_article_split / apply_article_split
          │     artifact: ``{root}/outputs/dpo_splits/article_split.json``
          ├─ §1 TrainingSection          → contracts.training + contracts.data
          ├─ §2 ContinueSection
          ├─ §3 CurrentRunsSection
          └─ §4 EvaluationSection        → contracts.evaluation

Ports are modules: ``annotated_pair_data`` / ``annotated_news_training`` /
``annotated_news_eval``. Typed split object: ``ArticleSplit``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pydantic import BaseModel, ConfigDict, Field

from uqlab.summarization.metrics import METRICS, metric_keys, metric_labels
from uqlab.summarization.annotated_news import (
    eval_log_status,
    eval_progress_from_log,
    list_eval_inventory,
    means_for_checkpoint,
    means_for_score_label,
    pair_file_item_ids,
    score_labels_for_checkpoint,
    start_checkpoint_evaluation,
)
from uqlab.summarization.annotated_pair_data import ArticleSplit
from uqlab.ui_components.workflow.prefsum.compare import CheckpointComparePanel
from uqlab.ui_components.workflow.prefsum.contracts import (
    PrefSumContracts,
    PrefSumDataContract,
    PrefSumEvalContract,
    PrefSumTrainingContract,
)
from uqlab.ui_components.workflow.prefsum.helpers import (
    align_name_sets_ui,
    base_model_download_dialog,
    current_jobs,
    job_progress,
    log_tail,
    means_frame,
    paint_places,
    pid_alive,
    place_frame,
    preference_folder_gate,
    render_eval_inventory_table,
    render_split_leak_banner,
    section,
    sets_across_checkpoints_all_metrics_frame,
    sets_across_checkpoints_frame,
    short_checkpoint_status,
)


class DataPreprocessingSection(BaseModel):
    """0 · pick annotation jsonl + seed + fractions; freeze ArticleSplit; rebuild pairs."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    contracts: PrefSumContracts

    def render(self, sources: list[dict], runs: list[dict]) -> None:
        news: Path = self.contracts.root
        data: PrefSumDataContract = self.contracts.data
        frozen = data.article_split_info(news)
        fc = frozen.counts or {}
        summary = (
            f"frozen seed={frozen.seed} · "
            f"{fc.get('train')}/{fc.get('val')}/{fc.get('test')}"
            if frozen.exists
            else "no frozen split yet"
        )
        st.divider()
        with st.expander(f"0 · Data preprocessing · {summary}", expanded=False):
            data_dir = news / "data"
            st.markdown(
                f"""
**Pipeline** (button **Apply & freeze split** below):

`{data_dir.name}/{{annotation}}.jsonl`
→ `outputs/dpo_splits/article_split.json` = **article ids** only
  (`train` ∪ `val` ∪ `test`, pairwise disjoint)
→ if **Rebuild** checked → `outputs/dpo_pairs/` **pair jsonls**:
  - `held_out/full/` = pairs with `item_id ∈ train` only ← §1 default
  - `held_out/size_matched/seed_k/` = optional ⊂ of those train pairs
  - top-level `{set}.jsonl` = **all_data** = train∪val∪test (LEAK if used as held-out)
→ §1 picks a folder; fair bake-off trains on **train pairs only**

There are **no** `val/` or `test/` pair folders. Val/test ids stay in
`article_split.json` and are used at **§4 scoring**, not as DPO jsonls.

**Drop-in folder:** `{data_dir}` — only **Konvens-style annotation** jsonl is listed.
Each line needs `item_id` plus at least one of `article` / `preferred` / `d6` / `d7`.
Default: `annotations_clean.jsonl`. Other `*.jsonl` there are ignored unless they match.
                """.strip()
            )
            self._render_body(news, data, sources, runs, frozen)

    def _render_body(
        self,
        news: Path,
        data: PrefSumDataContract,
        sources: list[dict],
        runs: list[dict],
        frozen: ArticleSplit,
    ) -> None:
        datasets = data.list_annotation_datasets(news)
        data_dir = news / "data"
        if not datasets:
            st.error(
                f"No annotation jsonl under `{data_dir}`. "
                "Drop a Konvens-style file (`item_id` + `article`/`preferred`/`d6`/`d7`), "
                "e.g. `annotations_clean.jsonl`."
            )
            return

        st.caption(
            f"Listed from `{data_dir}` "
            f"({len(datasets)} file{'s' if len(datasets) != 1 else ''}): "
            + ", ".join(
                f"`{d['label']}` ({d.get('n_articles', '?')} articles / "
                f"{d.get('n_rows', '?')} rows)"
                for d in datasets
            )
        )
        labels = [d["label"] for d in datasets]
        frozen_ds = Path(str(frozen.dataset or "data/annotations_clean.jsonl")).name
        default_ds = labels.index(frozen_ds) if frozen_ds in labels else 0
        dataset_label = st.selectbox(
            "Annotation dataset (source for Apply & freeze)",
            labels,
            index=default_ds,
            key="prep_dataset",
            help=(
                f"Must live under {data_dir}. Changing this and applying rewrites "
                "article_split.json and (if checked) preference pair folders."
            ),
        )
        dataset = next(d for d in datasets if d["label"] == dataset_label)

        frac_frozen = frozen.fractions or {}
        seed_default = int(frozen.seed or 42)
        train_default = float(frac_frozen.get("train") or 0.70)
        val_default = float(frac_frozen.get("val") or 0.10)
        test_default = float(frac_frozen.get("test") or 0.20)

        seed = int(
            st.number_input("Split seed", min_value=0, value=seed_default, step=1, key="prep_seed")
        )
        f1, f2, f3 = st.columns(3)
        train_f = float(
            f1.number_input(
                "Train fraction",
                min_value=0.05,
                max_value=0.95,
                value=train_default,
                step=0.05,
                format="%.2f",
                key="prep_train_f",
            )
        )
        val_f = float(
            f2.number_input(
                "Val fraction",
                min_value=0.0,
                max_value=0.90,
                value=val_default,
                step=0.05,
                format="%.2f",
                key="prep_val_f",
            )
        )
        test_f = float(
            f3.number_input(
                "Test / eval fraction",
                min_value=0.05,
                max_value=0.90,
                value=test_default,
                step=0.05,
                format="%.2f",
                key="prep_test_f",
            )
        )
        frac_sum = train_f + val_f + test_f
        if abs(frac_sum - 1.0) > 1e-6:
            st.error(f"Fractions must sum to 1.0 (now {frac_sum:.3f}).")
            preview = None
        else:
            try:
                preview = data.preview_article_split(
                    news,
                    dataset_relpath=str(dataset["relpath"]),
                    seed=seed,
                    train=train_f,
                    val=val_f,
                    test=test_f,
                )
            except Exception as exc:
                st.error(str(exc))
                preview = None

        counts = (preview or {}).get("counts") or frozen.counts or {}
        n_train = counts.get("train", "—")
        n_val = counts.get("val", "—")
        n_test = counts.get("test", "—")
        n_articles = dataset.get("n_articles", "—")
        st.markdown(
            f"<div style='font-size:0.85rem;line-height:1.4;margin:0.25rem 0 0.5rem'>"
            f"<b>{n_articles}</b> articles"
            f"&nbsp;&nbsp;→&nbsp;&nbsp;train <b>{n_train}</b>"
            f"&nbsp;·&nbsp;val <b>{n_val}</b>"
            f"&nbsp;·&nbsp;test/eval <b>{n_test}</b>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if preview:
            st.caption(
                f"Preview `{dataset['relpath']}` · seed={seed} · "
                f"{train_f:g}/{val_f:g}/{test_f:g} · {preview.get('n_rows', '?')} rows · "
                "not frozen until Apply."
            )
        if frozen.exists:
            fc = frozen.counts or {}
            st.caption(
                f"Frozen artifact: `{frozen.path}` · `{frozen.dataset}` · "
                f"seed={frozen.seed} · "
                f"{fc.get('train')}/{fc.get('val')}/{fc.get('test')}"
            )

        st.caption(
            "Apply & freeze → `contracts.data.apply_article_split` → "
            "`annotated_pair_data._article_split` (writes under the news project root)."
        )
        st.markdown(
            f"""
| Split | Count | Preference jsonl? | Used for |
|---|---:|---|---|
| **train** | {n_train} | yes → `held_out/full` (+ optional size_matched) | §1 DPO / LoRA |
| **val** | {n_val} | **no** (ids in `article_split.json` only) | §4 val scoring |
| **test** | {n_test} | **no** (ids in `article_split.json` only) | §4 held-out eval |
| **all_data** | all | yes → top-level `dpo_pairs/{{set}}.jsonl` | LEAK regime |
            """.strip()
        )

        rebuild = st.checkbox(
            "Also rewrite DPO pair jsonls under outputs/dpo_pairs/",
            value=True,
            key="prep_rebuild_pairs",
            help=(
                "Off = only freeze article_split.json (train/val/test ids). "
                "On = also rebuild chosen/rejected pair files for training: "
                "held_out/full = train articles only; top-level all_data = every article. "
                "No separate val/ or test/ pair folders."
            ),
        )
        size_seeds_raw = st.text_input(
            "Also write size_matched seeds (comma-separated; empty = skip)",
            value="0,1,2",
            key="prep_size_seeds",
            help="Optional equal-n train cuts. Seeds only pick which pair per article.",
        )
        size_seeds: list[int] = []
        if size_seeds_raw.strip():
            try:
                size_seeds = [int(x.strip()) for x in size_seeds_raw.split(",") if x.strip()]
            except ValueError:
                st.error("Size-matched seeds must be integers, e.g. 0,1,2")

        if st.button(
            "Apply & freeze split",
            type="primary",
            key="prep_apply",
            disabled=preview is None or abs(frac_sum - 1.0) > 1e-6,
            help=(
                f"Load `{dataset['relpath']}` → write article_split.json "
                "→ optionally rebuild outputs/dpo_pairs/"
            ),
        ):
            try:
                result = data.apply_article_split(
                    news,
                    dataset_relpath=str(dataset["relpath"]),
                    seed=seed,
                    train=train_f,
                    val=val_f,
                    test=test_f,
                    rebuild_pairs=rebuild,
                    size_match_seeds=size_seeds if rebuild else [],
                )
                pair_names = ", ".join(result.get("pairs") or {}) or "split only (no pair rebuild)"
                st.success(
                    f"`{dataset['relpath']}` → `{result.get('split_path')}` "
                    f"(seed={result.get('seed')}, "
                    f"{result['counts']['train']}/{result['counts']['val']}/{result['counts']['test']}) "
                    f"→ pairs: {pair_names}."
                )
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

        size_matched = [
            s for s in sources if (s.get("regime") or "") == "held_out_size_matched"
        ]
        if size_matched:
            st.caption(
                "Size-matched on disk: "
                + ", ".join(s["label"] for s in size_matched)
                + " — optional in §1."
            )

        lineage = data.checkpoint_lineage(news, runs=runs, pairs_dir=None)
        with st.expander("Pipeline graph (mermaid)", expanded=False):
            st.caption(
                "Orange = §0 (dataset → split → train/val/test) · "
                "pair folders · checkpoints from §1."
            )
            TrainingSection._show_mermaid(lineage.get("mermaid") or "", height=420)


class TrainingSection(BaseModel):
    """1 · preference folder + ### Start training click."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    contracts: PrefSumContracts

    def render(self, sources: list[dict], runs: list[dict]) -> dict | None:
        news: Path = self.contracts.root
        training: PrefSumTrainingContract = self.contracts.training
        data: PrefSumDataContract = self.contracts.data
        section(
            "1 · Training",
            "Each preference / regime folder is judged against the §0 val/test split. "
            "Default **held_out/full**. Size-matched is optional.",
        )
        if not sources:
            st.warning("No preference-set folders under outputs/dpo_pairs.")
            return None

        split_info = data.article_split_info(news)
        gates = {item["label"]: preference_folder_gate(item, split_info) for item in sources}
        # Prefer clean held_out/full when split exists; else first source.
        preferred = "held_out/full"
        if preferred in gates and gates[preferred].get("status") == "clean":
            default_ix = [item["label"] for item in sources].index(preferred)
        elif preferred in gates:
            default_ix = [item["label"] for item in sources].index(preferred)
        else:
            default_ix = 0

        select_labels = [gates[item["label"]]["select_label"] for item in sources]
        chosen_display = st.selectbox(
            "Preference files (regime vs §0 val/test)",
            select_labels,
            index=default_ix,
            key="train_pairs_folder",
            help=(
                "clean = train-only vs frozen split · LEAK = pairs may include val/test · "
                "NO SPLIT = freeze §0 first or leakage cannot be checked."
            ),
        )
        source = next(
            item
            for item in sources
            if gates[item["label"]]["select_label"] == chosen_display
        )
        gate = gates[source["label"]]
        render_split_leak_banner(gate=gate, split_info=split_info, where="training")
        if source.get("blurb"):
            st.caption(source["blurb"])
        if gate.get("status") == "clean" and "size_matched" in str(source.get("regime")):
            st.info(
                "Size-controlled cut of **train** only. §0 seed/fractions stay as frozen; "
                "this folder’s seed only picks which pair to keep per article."
            )
        self._pair_folder_stats(news, source, runs)
        step_col, rate_col = st.columns(2)
        steps = step_col.number_input("Steps", min_value=1, value=200, step=10)
        learning_rate = rate_col.number_input(
            "Learning rate", min_value=1e-6, value=5e-5, format="%.6f"
        )
        cached_models = training.list_cached_base_models(news) or [training.DEFAULT_BASE_MODEL]
        default_ix = (
            cached_models.index(training.DEFAULT_BASE_MODEL)
            if training.DEFAULT_BASE_MODEL in cached_models
            else 0
        )
        model_col, dl_col = st.columns([4, 1])
        base_model = model_col.selectbox(
            "Base model (Transformers)",
            cached_models,
            index=default_ix,
            key="train_base_model",
            help="Bake-off defaults: Granite 3.3 2B, SmolLM3-3B, Qwen3-1.7B, Ministral 3 3B BF16. "
            "Download first if not cached. Training runs offline (HF_HUB_OFFLINE=1). "
            "Eval uses the frozen val split from §0.",
        )
        if dl_col.button("Download…", key="btn-open-model-download", help="Fetch Transformers weights"):
            st.session_state["prefsum_model_download_open"] = True
        if st.session_state.get("prefsum_model_download_open"):
            base_model_download_dialog(self.contracts)
        hub_rows = training.list_hub_cache_base_status()
        trainable_n = sum(1 for row in hub_rows if row["trainable"])
        skipped_n = len(hub_rows) - trainable_n
        st.caption(
            f"{trainable_n} trainable in cache · {skipped_n} skipped (GGUF/MLX/incomplete). "
            f"Default: `{training.DEFAULT_BASE_MODEL}`."
        )
        skipped = [row for row in hub_rows if not row["trainable"]]
        if skipped:
            with st.expander(f"Skipped cache repos ({len(skipped)}) — not usable for DPO"):
                st.dataframe(
                    pd.DataFrame(
                        [{"repo": row["repo_id"], "why": row["reason"]} for row in skipped]
                    ),
                    width="stretch",
                    hide_index=True,
                )
        try:
            preview_label = training.checkpoint_run_label(
                news,
                Path(source["path"]),
                int(steps),
                float(learning_rate),
                base_model=base_model,
            )
        except ValueError as exc:
            preview_label = None
            st.error(str(exc))
        if preview_label:
            st.caption(
                f"New checkpoint folder: `{preview_label}` "
                "(includes path pieces like `seed_2` and the base-model slug)."
            )

        # =====================================================================
        # ### ### Start training click
        # ``btn-start-training`` → training.start_training (annotated_news_training)
        # → features.DpoTrainerRunner.train_all
        # =====================================================================
        if st.button("Start training", key="btn-start-training"):
            try:
                st.success(
                    training.start_training(
                        news,
                        Path(source["path"]),
                        int(steps),
                        float(learning_rate),
                        base_model=base_model,
                    )
                )
            except Exception as exc:
                st.error(str(exc))
        return source

    def _pair_folder_stats(self, news: Path, folder: dict, runs: list[dict]) -> None:
        data: PrefSumDataContract = self.contracts.data
        counts = folder.get("counts") or {}
        if not counts:
            st.info("No preference jsonl files in this folder.")
            return
        st.markdown(
            "**Training rows in this folder** — "
            "**`total pairs`** = chosen/rejected lines in the jsonl (what DPO steps over); "
            "**`distinct articles`** = unique `item_id`s among those pairs "
            "(often **much smaller** than pairs, and smaller than §0 train size)."
        )
        rows = []
        for name, n_pairs in counts.items():
            path = Path(folder["path"]) / f"{name}.jsonl"
            n_articles = len(pair_file_item_ids(path if path.is_file() else None))
            try:
                rel = path.resolve().relative_to(news.resolve()).as_posix()
            except ValueError:
                rel = str(path)
            rows.append(
                {
                    "preference set": name,
                    "total pairs": n_pairs,
                    "distinct articles": n_articles,
                    "file": rel,
                }
            )
        st.dataframe(pd.DataFrame(rows).set_index("preference set"), width="stretch")
        st.caption(
            f"Regime `{folder.get('regime')}` · one LoRA adapter per set "
            f"({', '.join(counts)}). "
            "Next expander = leak check on **articles** vs §0 train/val/test "
            "(not another pairs table)."
        )
        self._render_pair_overlap(news, folder, data)
        self._render_checkpoint_lineage(news, folder, runs, data)
        with st.expander("Register these pair files as MLflow datasets"):
            if not runs:
                st.info("Train a checkpoint first. Registration attaches each jsonl to a checkpoint run.")
                return
            register_label = st.selectbox(
                "Checkpoint to attach them to",
                [item["label"] for item in runs],
                key=f"register-ckpt-{folder['label']}",
            )
            register_run = next(item for item in runs if item["label"] == register_label)
            register_names = align_name_sets_ui(
                list(register_run.get("sets") or []),
                list(counts),
                key=f"reg-{folder['label']}",
                adapters_label="checkpoint adapters",
                sets_label="pair-folder preference sets",
            )
            for name in register_names:
                if name not in counts:
                    st.caption(f"`{name}` has no jsonl in this folder — skip register.")
                    continue
                pair_file = Path(folder["path"]) / f"{name}.jsonl"
                if st.button(
                    f"Register {name}.jsonl ({counts[name]} pairs)",
                    key=f"reg-{folder['label']}-{name}",
                ):
                    try:
                        st.success(
                            data.register_preference_pairs(
                                news,
                                checkpoint=register_run["label"],
                                set_name=name,
                                pairs_path=pair_file,
                            )
                        )
                    except Exception as exc:
                        st.error(str(exc))

    def _render_pair_overlap(
        self, news: Path, folder: dict, data: PrefSumDataContract
    ) -> None:
        """Leak check: this folder's pair articles ∩ §0 train/val/test (not pair-vs-pair)."""
        analysis = data.pair_folder_metadata_overlap(
            news,
            Path(folder["path"]),
            set_names=list((folder.get("counts") or {}).keys()),
        )
        sizes = analysis.get("split_sizes") or {}
        folder_label = folder.get("label") or "selected"
        with st.expander(
            f"Leak check · `{folder_label}` · only ∩ val / ∩ test matter",
            expanded=True,
        ):
            if not analysis.get("has_split"):
                st.error(
                    "No `article_split.json` from §0 — cannot check ∩ val / ∩ test. "
                    "Freeze a split first."
                )
            else:
                st.caption(
                    f"§0 pool: train {sizes.get('train', 0)} · "
                    f"val {sizes.get('val', 0)} · test {sizes.get('test', 0)} articles. "
                    "Held-out folders are **built from train only**, so "
                    "`distinct articles == ∩ train` is expected — not a second fact. "
                    "The leak signal is whether **∩ val** or **∩ test** is &gt; 0."
                )
                by_set = analysis.get("by_set") or []
                if by_set:
                    raw = pd.DataFrame(by_set)
                    # Slim view: drop redundant ∩ train / % columns for clean held_out.
                    if analysis.get("clean"):
                        st.success(
                            "No train articles from this folder appear in §0 val or test "
                            "(held-out ok). Different row sizes = different preference "
                            "rules covering different subsets of the **same** train pool."
                        )
                        slim = raw.rename(
                            columns={"articles": "distinct articles (⊂ train)"}
                        )[
                            [
                                "preference set",
                                "distinct articles (⊂ train)",
                                "∩ val",
                                "∩ test",
                                "status",
                            ]
                        ].set_index("preference set")
                        st.dataframe(slim, width="stretch")
                    else:
                        st.warning(
                            "LEAK: some pair articles sit in §0 val/test "
                            "(typical for `all_data`). Full breakdown:"
                        )
                        frame = raw.rename(
                            columns={"articles": "distinct articles"}
                        ).set_index("preference set")
                        st.dataframe(frame, width="stretch")

            peers = analysis.get("vs_catalog") or []
            with st.expander(
                "Optional · Jaccard vs other preference folders (not val/test)",
                expanded=False,
            ):
                st.caption(
                    "Separate from the leak check. Compares article ids in this folder "
                    "to another train folder (e.g. `held_out/full` vs `size_matched/seed_11`). "
                    "Useful before Continue — low Jaccard = different train articles."
                )
                if peers:
                    st.dataframe(
                        pd.DataFrame(peers).set_index(["preference set", "vs catalog"]),
                        width="stretch",
                    )
                else:
                    st.caption("No other pair folders to compare.")

    def _render_checkpoint_lineage(
        self,
        news: Path,
        folder: dict,
        runs: list[dict],
        data: PrefSumDataContract,
    ) -> None:
        """Continue-chain + pair-folder graph below the overlap tables."""
        lineage = data.checkpoint_lineage(
            news, runs=runs, pairs_dir=Path(folder["path"])
        )
        nodes = lineage.get("nodes") or []
        with st.expander("Lineage · checkpoints × pair folders", expanded=True):
            if not nodes:
                st.info("No checkpoints yet — Start training to begin a lineage.")
                return
            st.caption(
                "Includes §0 preprocessing (orange). Solid **plus** = `_plusN` continue. "
                "Pair-folder → checkpoint = train data. "
                "**Blue** = uses folder selected above; **green** = that pair folder."
            )
            mermaid = lineage.get("mermaid") or ""
            # Fixed viewport; diagram scrolls inside (Streamlit iframe otherwise clips).
            self._show_mermaid(mermaid, height=520)
            rows = []
            for node in nodes:
                rows.append(
                    {
                        "checkpoint": node["label"],
                        "continued_from": node.get("parent") or "—",
                        "pairs": node.get("pairs_label") or "—",
                        "steps": node.get("max_steps"),
                        "lr": node.get("learning_rate"),
                        "uses_selected": "yes" if node.get("uses_selected") else "",
                    }
                )
            st.dataframe(pd.DataFrame(rows).set_index("checkpoint"), width="stretch")
            with st.expander("Mermaid source"):
                st.code(mermaid, language="mermaid")

    @staticmethod
    def _show_mermaid(source: str, *, height: int = 420) -> None:
        """Render Mermaid in a scrollable iframe viewport (fits width, scrolls overflow)."""
        safe = source.replace("</", "<\\/")
        components.html(
            f"""<!DOCTYPE html>
<html><head>
<meta charset="utf-8"/>
<script type="module">
  import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
  mermaid.initialize({{
    startOnLoad: true,
    theme: "neutral",
    securityLevel: "loose",
    flowchart: {{ useMaxWidth: true, htmlLabels: true, nodeSpacing: 24, rankSpacing: 36 }},
  }});
</script>
<style>
  html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: transparent;
  }}
  .scroll {{
    box-sizing: border-box;
    width: 100%;
    height: 100%;
    overflow: auto;
    padding: 8px 4px 12px;
    -webkit-overflow-scrolling: touch;
  }}
  .mermaid {{
    font-size: 12px;
    display: block;
    width: max-content;
    min-width: 100%;
  }}
  .mermaid svg {{
    max-width: none !important;
    height: auto !important;
  }}
</style>
</head>
<body>
<div class="scroll">
<pre class="mermaid">{safe}</pre>
</div>
</body></html>""",
            height=height,
            scrolling=True,
        )


class ContinueSection(BaseModel):
    """2 · continue adapters + delete checkpoints."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    contracts: PrefSumContracts

    def render(
        self, runs: list[dict], pairs_source: dict | None
    ) -> tuple[dict, list[str]] | None:
        news: Path = self.contracts.root
        training: PrefSumTrainingContract = self.contracts.training
        data: PrefSumDataContract = self.contracts.data
        section(
            "2 · Continue a checkpoint",
            "Continues the selected checkpoint’s adapters using the preference folder "
            "chosen in section 1 (pair counts are shown there — not repeated here).",
        )
        if not runs:
            st.warning("No checkpoints yet. Start a training run in section 1.")
            return None
        if pairs_source is None:
            st.warning("Pick preference files in section 1 — Continue uses that folder as data.")
            return None

        self._score_board(news, runs)
        labels = []
        for item in runs:
            leak = "" if item.get("held_out_eval_ok", True) else "LEAK · "
            regime = item.get("regime") or "?"
            labels.append(
                f"{leak}{item['label']} — {item.get('max_steps') or '?'} steps · "
                f"{regime} · {len(item.get('sets') or [])} adapters "
                f"({', '.join(item.get('sets') or [])})"
            )
        run = runs[labels.index(st.selectbox("Checkpoint", labels, key="main-checkpoint"))]
        if run.get("held_out_eval_ok") is False:
            st.error(
                f"**LEAK:** `{run['label']}` trained on `{run.get('regime')}` "
                "(pairs include val/test articles). PrefSum will not run held-out eval. "
                "Fair bake-off: retrain on preference folder `held_out/full`, then score val."
            )
        adapters_here = list(run.get("sets") or [])
        pair_sets_here = list((pairs_source.get("counts") or {}).keys())
        active_names = align_name_sets_ui(
            adapters_here,
            pair_sets_here,
            key=f"continue-{run['label']}",
            adapters_label="checkpoint adapters",
            sets_label=f"section 1 preference sets ({pairs_source.get('label')})",
        )
        folder_sets = set(pair_sets_here)
        active_names = [name for name in active_names if name in folder_sets]

        pairs_dir = Path(pairs_source["path"])
        try:
            pairs_rel = pairs_dir.resolve().relative_to(news.resolve()).as_posix()
        except ValueError:
            pairs_rel = str(pairs_dir)
        st.caption(f"Continue data (from section 1): `{pairs_rel}`")
        self._render_continue_pair_shift(news, run, pairs_dir, active_names, data)

        current_steps = int(run.get("max_steps") or 0)
        suggested = training.suggested_extra_steps(current_steps)
        rate = float(run.get("learning_rate") or 5e-5)
        extra = st.number_input(
            "Additional steps",
            min_value=1,
            value=suggested,
            step=10,
            key=f"extra-{run['label']}",
        )
        new_label = f"{run['label']}_plus{int(extra)}"
        st.caption(
            f"Will continue `{', '.join(active_names) or 'none'}` for {int(extra)} steps at "
            f"lr {rate:g} → `{new_label}`, then evaluate."
        )
        if "_plus" in run["label"]:
            continue_col, tip_col = st.columns([12, 1])
            with tip_col:
                with st.popover("(i)", help="Stacked continuation tip"):
                    st.markdown(
                        f"`{run['label']}` is already a continuation. Another continue creates "
                        f"`{new_label}` (stacked `_plus`). Pick the original base checkpoint if "
                        "you meant a single +200 from the first 200-step run."
                    )
        else:
            continue_col = st.container()
        with continue_col:
            do_continue = st.button(
                "Continue active adapters, then evaluate",
                key="btn-continue-eval",
                help="Starts more training + eval only. Does not delete checkpoints.",
            )
        if do_continue:
            if not active_names:
                st.error("No active adapter names — choose union/intersection or fix the mismatch.")
            else:
                # ### Continue + evaluate click
                try:
                    st.success(
                        training.continue_and_evaluate(
                            news,
                            run["label"],
                            int(extra),
                            rate,
                            set_names=active_names,
                            pairs_dir=pairs_dir,
                        )
                    )
                except Exception as exc:
                    st.error(str(exc))

        removed = training.cleanup_failed_continuations(news)
        if removed:
            st.warning("Removed unfinished continuations: " + ", ".join(removed))
            st.rerun()

        st.divider()
        st.markdown("**Delete checkpoints**")
        st.caption(
            "Separate from Continue above. Tick confirm, then click the matching **Delete** "
            "button — Continue never deletes."
        )
        previous = re.fullmatch(r"(.+)_plus\d+", run["label"])
        if previous and (news / "outputs" / "dpo_checkpoints" / previous.group(1)).is_dir():
            earlier = previous.group(1)
            st.caption(f"This run continued from `{earlier}` (still on disk).")
            if st.checkbox(
                f"I confirm delete of earlier checkpoint `{earlier}`",
                key=f"confirm-prev-{run['label']}",
            ):
                if st.button(
                    f"Delete {earlier}", key=f"delete-prev-{run['label']}", type="secondary"
                ):
                    training.delete_checkpoint(news, earlier)
                    st.rerun()
        if run["label"] != "all_data_20step":
            if st.checkbox(
                f"I confirm delete of this checkpoint `{run['label']}`",
                key=f"confirm-this-{run['label']}",
            ):
                if st.button(
                    f"Delete {run['label']}",
                    key=f"delete-this-{run['label']}",
                    type="secondary",
                ):
                    training.delete_checkpoint(news, run["label"])
                    st.rerun()

        if not active_names:
            st.warning("No active preference-set / adapter names after alignment.")
            return None
        return run, active_names

    def _render_continue_pair_shift(
        self,
        news: Path,
        run: dict,
        pairs_dir: Path,
        active_names: list[str],
        data: PrefSumDataContract,
    ) -> None:
        """Warn when section-1 folder is not the checkpoint’s original pair set."""
        if not active_names:
            return
        parent_paths = [
            data.resolve_pairs_path(news, (run.get("pairs_paths") or {}).get(name))
            for name in active_names
        ]
        parent_dirs = {p.parent.resolve() for p in parent_paths if p is not None}
        if len(parent_dirs) != 1:
            return
        parent_dir = next(iter(parent_dirs))
        if parent_dir == pairs_dir.resolve():
            return
        rows = data.pair_dirs_article_overlap(pairs_dir, parent_dir, active_names)
        if not rows:
            return
        try:
            parent_rel = parent_dir.relative_to(news.resolve()).as_posix()
        except ValueError:
            parent_rel = str(parent_dir)
        min_j = min(float(row["jaccard_%"]) for row in rows)
        st.warning(
            f"Section 1 pairs differ from this checkpoint’s original folder "
            f"(`{parent_rel}`). Lowest Jaccard across active sets: **{min_j:.0f}%**. "
            "Continuing will fine-tune on a different article set (same failure mode as "
            "stacking `_plus` onto a size-matched seed)."
        )
        with st.expander("Jaccard · §1 pairs vs checkpoint train"):
            st.caption(
                "Per preference set: article overlap between the §1-selected pairs "
                "and this checkpoint’s original train pairs "
                "(Jaccard % = shared ÷ union)."
            )
            st.dataframe(
                pd.DataFrame(rows).set_index("preference set"),
                width="stretch",
            )

    def _score_board(self, news: Path, runs: list[dict]) -> None:
        evaluation: PrefSumEvalContract = self.contracts.evaluation
        map_rows = []
        for item in runs:
            all_scores = means_for_checkpoint(news, item["label"])
            adapters = evaluation.adapter_order(
                list(all_scores) or list(item.get("sets") or [])
            )
            for adapter in adapters:
                model_scores = all_scores.get(adapter) or {}
                row = {
                    "checkpoint": item["label"],
                    "adapter": adapter,
                    "steps": item.get("max_steps"),
                    "pairs": (item.get("pair_counts") or {}).get(adapter),
                }
                for name in metric_keys():
                    row[name] = model_scores.get(name)
                map_rows.append(row)
        mapped_frame = pd.DataFrame(map_rows).set_index(["checkpoint", "adapter"])
        metric_cols = [
            metric_labels()[name] for name in metric_keys() if name in mapped_frame.columns
        ]
        mapped_frame = mapped_frame.rename(columns=metric_labels())
        with st.expander("Saved means so far (one row per adapter)", expanded=False):
            st.caption("Higher is greener. Empty cells = not scored yet.")
            st.dataframe(
                mapped_frame.style.format(
                    "{:.3f}", na_rep="—", subset=metric_cols
                ).background_gradient(subset=metric_cols, cmap="RdYlGn"),
                width="stretch",
            )


class CurrentRunsSection(BaseModel):
    """3 · live job progress."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    contracts: PrefSumContracts

    def render(self) -> None:
        news: Path = self.contracts.root
        section(
            "3 · Current runs",
            "Live log and progress for the training or evaluation job started above. "
            "Use Refresh after starting a run.",
        )
        if st.columns([4, 1])[1].button("Refresh", key="btn-refresh-jobs"):
            st.rerun()
        jobs = current_jobs(news)
        if not jobs:
            st.caption("No training or evaluation running.")
            return
        for job in jobs:
            alive = pid_alive(int(job.get("pid") or 0))
            fraction, text = job_progress(job)
            tail = log_tail(job.get("log") or "", 8)
            failed = (not alive) and (
                "Traceback" in tail or "No space left" in tail or "Error" in tail
            )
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


class EvaluationSection(BaseModel):
    """4 · scores + checkpoint compare panel."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    contracts: PrefSumContracts
    compare: CheckpointComparePanel = Field(default=None)  # type: ignore[assignment]

    def model_post_init(self, __context) -> None:
        if self.compare is None:
            object.__setattr__(
                self, "compare", CheckpointComparePanel(contracts=self.contracts)
            )

    def _paint_means(self, table: dict[str, dict[str, float]]) -> None:
        painted = means_frame(table)
        if painted is None:
            return
        metric_cols = [
            metric_labels()[name]
            for name in metric_keys()
            if metric_labels()[name] in painted.columns
        ]
        st.dataframe(
            painted.style.format("{:.3f}", na_rep="—").background_gradient(
                subset=metric_cols, cmap="RdYlGn"
            ),
            width="stretch",
        )

    def _render_current_evaluations(
        self,
        news: Path,
        *,
        checkpoint: str,
        viewing: str | None,
        show_log: bool = False,
    ) -> None:
        st.markdown("##### Current evaluations")
        inventory = list_eval_inventory(news)
        related_labels = {
            str(item.get("label") or "")
            for item in inventory
            if (
                (checkpoint and str(item.get("label") or "").startswith(checkpoint))
                or item.get("running")
            )
        }
        # Always show broader inventory; put related/running first when empty for this ckpt.
        ordered = sorted(
            inventory,
            key=lambda item: (
                0 if str(item.get("label") or "") in related_labels else 1,
                0 if item.get("running") else 1,
                -float(item.get("mtime") or 0),
            ),
        )
        render_eval_inventory_table(ordered or inventory, highlight=viewing)
        # Progress log lives under Means (once); only dump here if caller asks.
        if show_log:
            running = next((item for item in inventory if item.get("running")), None)
            if running and running.get("log_tail"):
                st.caption(f"In progress · `{running['label']}`")
                st.code(running["log_tail"], language="text")

    def render(
        self,
        runs: list[dict],
        *,
        hint_run: dict | None = None,
    ) -> None:
        news: Path = self.contracts.root
        data: PrefSumDataContract = self.contracts.data
        evaluation: PrefSumEvalContract = self.contracts.evaluation
        section(
            "4 · Evaluation & compare",
            "Score adapters on §0 val/test. Fair path needs a clean held_out checkpoint; "
            "LEAK runs can still run in-sample curiosity scoring.",
        )
        if not runs:
            st.warning("No checkpoints yet — train in §1 first.")
            self._render_current_evaluations(news, checkpoint="", viewing=None)
            return

        def _eval_option(item: dict) -> str:
            leak = "" if item.get("held_out_eval_ok", True) else "LEAK · "
            regime = item.get("regime") or "?"
            scored = []
            if item.get("has_lexical_scores"):
                scored.append("lexical")
            if item.get("has_llm_scores"):
                scored.append("llm")
            scored_txt = f" · {', '.join(scored)}" if scored else ""
            return f"{leak}{item['label']} · {regime}{scored_txt}"

        options = [_eval_option(item) for item in runs]
        hint_label = hint_run["label"] if hint_run else None
        default_ix = 0
        if hint_label:
            for index, item in enumerate(runs):
                if item["label"] == hint_label:
                    default_ix = index
                    break
        chosen_display = st.selectbox(
            "Checkpoint to score",
            options,
            index=default_ix,
            key="eval_checkpoint",
            help="Independent of §2 Continue. LEAK / saved scores labeled here.",
        )
        run = runs[options.index(chosen_display)]
        active_names = list(run.get("sets") or [])
        if not active_names:
            st.warning("This checkpoint has no adapters on disk.")
            self._render_current_evaluations(
                news, checkpoint=run["label"], viewing=None
            )
            return

        split_info = data.article_split_info(news)
        counts = split_info.counts or {}
        level, status_line = short_checkpoint_status(run, split_info)
        if level == "error":
            st.error(status_line)
        elif level == "warning":
            st.warning(status_line)
        else:
            st.success(status_line)
        st.caption(
            f"{len(active_names)} adapters · base `{run.get('base_model') or '?'}` · "
            f"{run.get('max_steps') or '?'} steps · lr {run.get('learning_rate') or '?'}"
        )

        is_leak = run.get("held_out_eval_ok") is False
        split_ok = bool(split_info.exists)
        fair_ok = split_ok and not is_leak

        checkpoint = run["label"]

        st.markdown("##### Run scoring")
        st.caption(
            "Primary metrics: **BERTScore** (`non_h_*`) or **LLM** (1–5). "
            "Word-overlap lexical is heuristic-only / secondary."
        )
        bert_col, judge_col, lex_col = st.columns(3)
        if bert_col.button(
            "BERTScore on val",
            key="btn-eval-bert",
            disabled=not fair_ok,
            type="primary",
            help=(
                f"Fair held-out BERTScore coverage/faithfulness on §0 val "
                f"({counts.get('val')} articles). Rescores saved summaries when present."
                if fair_ok
                else (
                    "Disabled — LEAK checkpoint (use optional expander below)."
                    if is_leak
                    else "Disabled — freeze a §0 split first."
                )
            ),
        ):
            try:
                st.success(
                    start_checkpoint_evaluation(
                        news, checkpoint, metric="bert", split="val"
                    )
                )
            except Exception as exc:
                st.error(str(exc))
        if judge_col.button(
            "LLM judge on val",
            key="btn-eval-llm",
            disabled=not fair_ok,
            help=(
                "Fair held-out LLM coverage/faithfulness (1–5)."
                if fair_ok
                else (
                    "Disabled — LEAK checkpoint (use optional expander below)."
                    if is_leak
                    else "Disabled — freeze a §0 split first."
                )
            ),
        ):
            try:
                st.success(
                    start_checkpoint_evaluation(
                        news, checkpoint, metric="llm", split="val"
                    )
                )
            except Exception as exc:
                st.error(str(exc))
        if lex_col.button(
            "Lexical only",
            key="btn-eval-lexical",
            disabled=not fair_ok,
            help="Heuristic word-overlap only (not the bake-off default).",
        ):
            try:
                st.success(
                    start_checkpoint_evaluation(
                        news, checkpoint, metric="lexical", split="val"
                    )
                )
            except Exception as exc:
                st.error(str(exc))
        if fair_ok:
            st.caption(
                f"Fair path · val={counts.get('val')} · scores under this checkpoint label."
            )
        elif is_leak:
            st.caption("Fair buttons off for LEAK — optional in-sample / upload below.")
        else:
            st.caption("Fair buttons off until §0 has a frozen split.")

        # One-line status if a LEAK eval is already running (details under Means).
        for _split in ("val", "test"):
            _tag = f"{run['label']}_insample_LEAK_{_split}"
            _state = eval_log_status(news, _tag, kind="lexical")
            if _state.get("running"):
                st.caption(
                    f"LEAK lexical in progress · {_state.get('progress') or '…'}"
                )
                break

        upload_means: dict[str, dict[str, float]] | None = None
        with st.expander(
            "Optional · in-sample LEAK scoring / upload jsonl",
            expanded=False,
        ):
            if is_leak and split_ok:
                st.caption(
                    "Curiosity only — writes `*_insample_LEAK_*` (not a bake-off)."
                )
                leak_split = st.radio(
                    "In-sample split",
                    ("val", "test"),
                    horizontal=True,
                    key="eval-leak-split",
                    help="Same §0 ids, but this checkpoint trained on them.",
                )
                leak_bert, leak_judge, leak_word = st.columns(3)
                if leak_bert.button(
                    f"LEAK BERTScore · {leak_split}",
                    key="btn-eval-leak-bert",
                    help="scripts/eval_heldout.py --allow-leak (BERTScore default)",
                ):
                    try:
                        st.success(
                            start_checkpoint_evaluation(
                                news,
                                checkpoint,
                                metric="bert",
                                allow_leak=True,
                                split=leak_split,
                            )
                        )
                    except Exception as exc:
                        st.error(str(exc))
                if leak_judge.button(
                    f"LEAK LLM · {leak_split}",
                    key="btn-eval-leak-llm-primary",
                    help="scripts/eval_heldout.py --allow-leak --llm",
                ):
                    try:
                        st.success(
                            start_checkpoint_evaluation(
                                news,
                                checkpoint,
                                metric="llm",
                                allow_leak=True,
                                split=leak_split,
                            )
                        )
                    except Exception as exc:
                        st.error(str(exc))
                if leak_word.button(
                    f"LEAK lexical · {leak_split}",
                    key="btn-eval-leak-lexical",
                    help="scripts/eval_heldout.py --allow-leak --lexical-only",
                ):
                    try:
                        st.success(
                            start_checkpoint_evaluation(
                                news,
                                checkpoint,
                                metric="lexical",
                                allow_leak=True,
                                split=leak_split,
                            )
                        )
                    except Exception as exc:
                        st.error(str(exc))
                st.divider()
            elif is_leak and not split_ok:
                st.caption("In-sample LEAK needs a frozen §0 split first.")
                st.divider()

            uploaded = st.file_uploader(
                "Or upload a scores / summaries jsonl",
                type=["jsonl"],
                key="eval-upload-jsonl",
                help="Optional — inspect means from an external artifact.",
            )
            if uploaded is not None:
                try:
                    import json as _json

                    rows = []
                    for line in uploaded.getvalue().decode("utf-8").splitlines():
                        if not line.strip():
                            continue
                        row = _json.loads(line)
                        metrics = {
                            k: float(v)
                            for k, v in row.items()
                            if k not in {"model", "item_id", "summary"}
                            and isinstance(v, (int, float))
                            and v == v
                        }
                        if "model" in row and metrics:
                            rows.append({"model": str(row["model"]), "metrics": metrics})
                    grouped: dict[str, dict[str, list[float]]] = {}
                    for row in rows:
                        bucket = grouped.setdefault(row["model"], {})
                        for name, value in row["metrics"].items():
                            bucket.setdefault(name, []).append(value)
                    upload_means = {
                        model: {
                            name: sum(vals) / len(vals) for name, vals in metrics.items()
                        }
                        for model, metrics in grouped.items()
                    }
                    st.caption(f"Using upload · `{uploaded.name}`")
                except Exception as exc:
                    st.error(f"Could not parse upload: {exc}")

        st.markdown("##### Means table")
        related_labels = [
            name
            for name in score_labels_for_checkpoint(news, run["label"])
            if means_for_score_label(news, name)
            or any(
                item.get("label") == name
                for item in list_eval_inventory(news)
                if item.get("has_log") or item.get("has_jsonl")
            )
        ]
        inventory = list_eval_inventory(news)
        inventory_labels = [
            item["label"]
            for item in inventory
            if item.get("has_means")
            or item.get("has_llm_means")
            or item.get("has_jsonl")
        ]
        # Other held_out checkpoints' saved scores for cross-compare without re-picking train ckpt.
        held_out_labels = [
            item["label"]
            for item in runs
            if item.get("held_out_eval_ok") and item["label"] != run["label"]
        ]
        pick_options = list(
            dict.fromkeys(
                [
                    *related_labels,
                    *[
                        f"{item['label']}_insample_LEAK_val"
                        for item in runs
                        if item.get("held_out_eval_ok") is False
                    ],
                    *inventory_labels,
                    *[
                        name
                        for name in held_out_labels
                        if means_for_score_label(news, name)
                    ],
                    run["label"],
                ]
            )
        )
        viewing = pick_options[0] if pick_options else run["label"]
        if pick_options:
            default_ix = 0
            for index, name in enumerate(pick_options):
                if name == run["label"] and means_for_score_label(news, name):
                    default_ix = index
                    break
                if "insample_LEAK" in name and name.startswith(run["label"]):
                    default_ix = index
                    break
            viewing = st.selectbox(
                "Score artifact",
                pick_options,
                index=min(default_ix, len(pick_options) - 1),
                key="eval-score-artifact",
                help="Fair scores, *_insample_LEAK_*, or another saved run.",
            )

        # Prefer the in-flight LEAK label when that eval is running.
        leak_view = f"{run['label']}_insample_LEAK_val"
        for kind in ("lexical", "llm"):
            if is_leak and eval_log_status(news, leak_view, kind=kind).get("running"):
                viewing = leak_view
                break

        all_adapters = upload_means or means_for_score_label(news, viewing)
        view_log = eval_log_status(news, viewing, kind="lexical")
        if not view_log.get("running"):
            view_log = eval_log_status(news, viewing, kind="llm")
        in_flight = bool(view_log.get("running"))
        progress = view_log.get("progress") or eval_progress_from_log(
            view_log.get("tail") or ""
        )

        if in_flight:
            bits = [f"Interim · {progress}" if progress else "Interim · scoring…"]
            if "insample_LEAK" in viewing:
                bits.append("LEAK")
            st.caption(" · ".join(bits))
            if view_log.get("tail"):
                st.code(view_log["tail"], language="text")
            if all_adapters:
                self._paint_means(all_adapters)
            else:
                st.info("Waiting for first article — refresh to see interim means.")
        elif all_adapters:
            leak_mark = " · LEAK" if "insample_LEAK" in viewing else ""
            st.caption(f"`{viewing}`{leak_mark}")
            self._paint_means(all_adapters)
        else:
            st.caption(
                "No means yet — use fair buttons above, or open "
                "**Optional · in-sample LEAK / upload**."
            )

        self._render_current_evaluations(
            news, checkpoint=run["label"], viewing=viewing, show_log=False
        )

        with st.expander("Leak check · held_out peer / train pairs vs §0", expanded=False):
            peers = [item for item in runs if item.get("held_out_eval_ok")]
            peer_labels = [item["label"] for item in peers] or [run["label"]]
            peer_ix = 0
            for index, item in enumerate(peers):
                if item["label"] == run["label"]:
                    peer_ix = index
                    break
            peer_col, split_col = st.columns([2, 1])
            peer_label = peer_col.selectbox(
                "Checkpoint for leak check",
                peer_labels,
                index=min(peer_ix, len(peer_labels) - 1),
                key="eval-leak-peer",
                help="Usually a clean held_out run; overlap vs §0 val/test.",
            )
            which = split_col.radio(
                "Focus",
                ("val", "test"),
                horizontal=True,
                key="eval-leak-focus",
            )
            peer = next((item for item in runs if item["label"] == peer_label), run)
            pairs_dir = None
            for name in peer.get("sets") or []:
                resolved = data.resolve_pairs_path(
                    news, (peer.get("pairs_paths") or {}).get(name)
                )
                if resolved is not None:
                    pairs_dir = resolved.parent
                    break
            if not split_ok:
                st.error("No §0 split — cannot check leakage.")
            elif pairs_dir is None:
                st.warning("No pair files found for that checkpoint.")
            else:
                analysis = data.pair_folder_metadata_overlap(
                    news,
                    pairs_dir,
                    set_names=list(peer.get("sets") or []),
                )
                sizes = analysis.get("split_sizes") or {}
                st.caption(
                    f"§0 · train={sizes.get('train')} · val={sizes.get('val')} · "
                    f"test={sizes.get('test')}. Leak signal = ∩ {which} > 0."
                )
                by_set = analysis.get("by_set") or []
                if by_set:
                    frame = pd.DataFrame(by_set)
                    cols = [
                        "preference set",
                        "articles",
                        "∩ val",
                        "∩ test",
                        "status",
                    ]
                    slim = frame[[c for c in cols if c in frame.columns]].set_index(
                        "preference set"
                    )
                    st.dataframe(slim, width="stretch")
                    focus_key = "∩ val" if which == "val" else "∩ test"
                    leaked = int(frame[focus_key].sum()) if focus_key in frame else 0
                    if leaked:
                        st.warning(
                            f"LEAK vs §0 {which}: {leaked} pair-article hits "
                            f"(regime `{peer.get('regime')}`)."
                        )
                    else:
                        st.success(
                            f"Clean vs §0 {which} for `{peer_label}` "
                            f"(regime `{peer.get('regime')}`)."
                        )
                probe = (peer.get("sets") or ["coverage"])[0]
                overlap = evaluation.checkpoint_test_overlap(news, peer_label, probe)
                st.caption(
                    f"Test overlap helper · {overlap.get('overlap_pct', 0):.1f}% "
                    f"({overlap.get('overlap_count', 0)}/{overlap.get('test_size', 0)}) · "
                    f"{'clean' if overlap.get('clean') else 'LEAK'}"
                )

        st.markdown("##### Metric deep dive")
        st.caption(
            "Heatmap rows = `checkpoint · dimension` · columns = adapters. "
            "Default: all metrics. Pair compare picks one dimension below."
        )
        all_col, per_col = st.columns([2, 1])
        all_metrics = all_col.toggle(
            "All metrics",
            value=True,
            key="eval-metric-all",
            help="On (default): stack every metric with the dimension appended to the checkpoint name.",
        )
        per_article = per_col.toggle(
            "Per article", value=False, key="eval-metric-per-article"
        )
        metric = METRICS[2]  # lexical F-score fallback for pair / per-article
        if not all_metrics:
            metric = st.selectbox(
                "Dimension",
                METRICS,
                index=2,
                format_func=lambda item: item.label,
                key="eval-metric-deep-dive",
                help="Single-metric heatmap + pair compare.",
            )

        dive_title = (
            "Across artifacts · all metrics"
            if all_metrics
            else f"Across artifacts · {metric.label}"
        )
        with st.expander(dive_title, expanded=True):
            st.caption(
                "Rows = `checkpoint · dimension` · columns = adapters · status / test overlap."
            )
            if per_article:
                if all_metrics:
                    metric = st.selectbox(
                        "Dimension (per article)",
                        METRICS,
                        index=2,
                        format_func=lambda item: item.label,
                        key="eval-metric-per-article-dim",
                    )
                article_set = st.selectbox(
                    "Adapter",
                    active_names,
                    key="per-article-adapter",
                )
                places = evaluation.article_places(news, metric.key, article_set)
                if not places:
                    st.info(f"No per-article scores for `{article_set}` yet.")
                else:
                    frame = place_frame(places)
                    st.dataframe(paint_places(frame), width="stretch")
            else:
                frame = (
                    sets_across_checkpoints_all_metrics_frame(news)
                    if all_metrics
                    else sets_across_checkpoints_frame(news, metric.key)
                )
                if frame is None:
                    st.info("No saved scores yet.")
                else:
                    meta_cols = {"test_overlap_%", "status"}
                    adapter_cols = [
                        name for name in frame.columns if name not in meta_cols
                    ]
                    display = frame.rename(
                        columns={name: f"{name} · adapter" for name in adapter_cols}
                    )
                    score_cols = [f"{name} · adapter" for name in adapter_cols]
                    st.dataframe(
                        display.style.format(
                            {
                                **{name: "{:.3f}" for name in score_cols},
                                "test_overlap_%": "{:.1f}",
                            },
                            na_rep="—",
                        ).background_gradient(subset=score_cols, cmap="RdYlGn"),
                        width="stretch",
                    )
        with st.expander("Pair & two-checkpoint compare", expanded=True):
            if all_metrics:
                metric = st.selectbox(
                    "Dimension for pair compare",
                    METRICS,
                    index=2,
                    format_func=lambda item: item.label,
                    key="eval-metric-pair-dim",
                    help="Article-level compare still needs one metric.",
                )
            st.caption(
                f"Compare on **{metric.label}**. Checkpoints / article below."
            )
            self.compare.render(
                active_names,
                metric.key,
                pairs_paths=run.get("pairs_paths") or {},
            )


class PrefSumPage(BaseModel):
    """UI root. Built by ``streamlit_app_prefsum.main`` with injected contracts.

    First domain call in §0: ``contracts.data.article_split_info(root)`` →
    ``{root}/outputs/dpo_splits/article_split.json``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    contracts: PrefSumContracts
    preprocessing: DataPreprocessingSection | None = None
    training: TrainingSection | None = None
    continue_: ContinueSection | None = None
    current_runs: CurrentRunsSection | None = None
    evaluation: EvaluationSection | None = None

    def model_post_init(self, __context) -> None:
        object.__setattr__(
            self, "preprocessing", DataPreprocessingSection(contracts=self.contracts)
        )
        object.__setattr__(self, "training", TrainingSection(contracts=self.contracts))
        object.__setattr__(self, "continue_", ContinueSection(contracts=self.contracts))
        object.__setattr__(self, "current_runs", CurrentRunsSection(contracts=self.contracts))
        object.__setattr__(self, "evaluation", EvaluationSection(contracts=self.contracts))

    def render(self) -> None:
        st.title("PrefSum")
        st.caption(
            "§0 data split → §1 train → §2 continue → §3 runs → §4 evaluate & compare."
        )
        news: Path = self.contracts.root
        # Catalogs from injected data port only.
        runs = self.contracts.data.list_checkpoint_runs(news)
        sources = self.contracts.data.list_pair_sources(news)
        assert (
            self.preprocessing
            and self.training
            and self.continue_
            and self.current_runs
            and self.evaluation
        )
        self.preprocessing.render(sources, runs)
        pairs_source = self.training.render(sources, runs)
        continued = self.continue_.render(runs, pairs_source)
        self.current_runs.render()
        hint = continued[0] if continued is not None else None
        self.evaluation.render(runs, hint_run=hint)
