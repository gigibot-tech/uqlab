"""PrefSum data-port catalog: checkpoints, pair folders, lineage, §1–§2 helpers.

Imported by ``annotated_pair_data`` (same ``PrefSumContracts.data`` surface).
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from uqlab.summarization.preference_tracking import PreferenceRunTracker

from uqlab.data.text_registry import PREFERENCE_SET_NAMES
from uqlab.summarization.annotated_news_paths import (
    CHECKPOINT_SET_NAMES,
    dpo_checkpoints_root,
    dpo_pairs_root,
    find_pair_file,
    _overlap_pct,
    _read_json,
    count_jsonl_rows,
)
from uqlab.summarization._annotated_pair_data import (
    PreferencePairFile,
    article_split_info,
    load_article_split,
    pair_file_item_ids,
    resolve_pairs_path,
)

def _data_regime_from_pairs_path(pairs_path: str, *, label: str = "") -> str:
    """Mirror annotated-news ``data_regime`` for PrefSum leak badges."""
    path = (pairs_path or "").replace("\\", "/")
    if "/held_out/size_matched/" in path:
        rest = path.split("/held_out/size_matched/", 1)[1]
        return "held_out_size_matched/" + rest.split("/", 1)[0]
    if "/held_out/full/" in path:
        return "held_out_full"
    if "/held_out/" in path:
        return "held_out_other"
    if path.strip():
        return "all_data"
    if label.startswith("all_data"):
        return "all_data"
    return "unknown"


def _checkpoint_entry(news_root: Path, path: Path, label: str) -> dict[str, Any] | None:
    from uqlab.summarization.annotated_news_eval import (
        _has_means_for_checkpoint,
        score_labels_for_checkpoint,
    )

    sets = sorted(
        child.name
        for child in path.iterdir()
        if child.is_dir() and (child / "adapter").is_dir()
    )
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
    sample_pairs = next(iter(pairs_paths.values()), "") if pairs_paths else ""
    regime = _data_regime_from_pairs_path(str(sample_pairs), label=label)
    held_out_ok = regime.startswith("held_out")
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
        "regime": regime,
        "held_out_eval_ok": held_out_ok,
        "has_lexical_scores": _has_means_for_checkpoint(news_root, label, llm=False),
        "has_llm_scores": _has_means_for_checkpoint(news_root, label, llm=True),
        "insample_score_labels": [
            name
            for name in score_labels_for_checkpoint(news_root, label)
            if name != label
        ],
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


def _read_split_provenance(directory: Path) -> dict[str, Any]:
    path = Path(directory) / "SPLIT_PROVENANCE.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _pair_source_entry(
    *,
    label: str,
    path: Path,
    regime: str,
    counts: dict[str, int],
    current_split_seed: Any,
    train_ids: set[str],
    pair_seed: str | None = None,
) -> dict[str, Any]:
    """One §1 preference folder, with whether it matches the frozen §0 split seed."""
    prov = _read_split_provenance(path)
    built_seed = prov.get("split_seed")
    # Legacy folders (no stamp): infer STALE if any pair article is outside current train.
    sample_ids = set()
    for name in ("coverage", "faithfulness", "overall", "joint"):
        sample = path / f"{name}.jsonl"
        if sample.is_file():
            sample_ids = pair_file_item_ids(sample)
            break
    matches_current_train = (not sample_ids) or sample_ids <= train_ids
    if built_seed is None:
        stale = bool(train_ids) and not matches_current_train and regime.startswith(
            "held_out"
        )
        built_seed_txt = "unknown (pre-stamp / likely old split)"
    else:
        stale = (
            current_split_seed is not None and built_seed != current_split_seed
        )
        built_seed_txt = str(built_seed)

    current_txt = str(current_split_seed) if current_split_seed is not None else "?"
    if regime == "all_data":
        blurb = (
            "LEAK. Every judgment including val/test articles. "
            "Not for held-out comparison."
        )
    elif regime == "held_out_full":
        blurb = (
            f"All **train** pairs for article_split seed that built this folder "
            f"(**{built_seed_txt}**). Current §0 seed={current_txt}. "
            "No pair-folder seed — only the frozen split."
        )
    else:
        blurb = (
            f"Size-matched **{pair_seed}** on top of held_out/full. "
            f"Built under article_split seed **{built_seed_txt}**; "
            f"current §0 seed={current_txt}. "
            f"{pair_seed} only picks which pair per article."
        )
    if stale:
        blurb = (
            f"STALE vs §0 seed={current_txt}. " + blurb
            + " Re-Apply §0 with rebuild + matching size_matched seeds."
        )

    return {
        "label": label,
        "path": path,
        "regime": regime,
        "counts": counts,
        "mtime": path.stat().st_mtime,
        "split_seed": built_seed if built_seed is not None else current_split_seed,
        "built_split_seed": built_seed,
        "current_split_seed": current_split_seed,
        "stale_vs_split": stale,
        "pair_seed": pair_seed,
        "blurb": blurb,
    }


def list_pair_sources(news_root: Path) -> list[dict[str, Any]]:
    """Catalog preference-pair folders under ``outputs/dpo_pairs``.

    Order is pedagogical (not mtime): fair train-only first, optional size-match,
    then contaminated all_data last.
    """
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

    split = article_split_info(news_root)
    current_split_seed = split.seed
    train_ids = set(split.train)

    held = root / "held_out"
    full = held / "full"
    if full.is_dir() and any(_counts(full).values()):
        found.append(
            _pair_source_entry(
                label="held_out/full",
                path=full,
                regime="held_out_full",
                counts={k: v for k, v in _counts(full).items() if v},
                current_split_seed=current_split_seed,
                train_ids=train_ids,
            )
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
                _pair_source_entry(
                    label=f"held_out/size_matched/{seed_dir.name}",
                    path=seed_dir,
                    regime="held_out_size_matched",
                    counts=counts,
                    current_split_seed=current_split_seed,
                    train_ids=train_ids,
                    pair_seed=seed_dir.name,
                )
            )

    # all-data files directly under dpo_pairs/
    top_counts = _counts(root)
    if any(top_counts.values()):
        found.append(
            _pair_source_entry(
                label="all_data",
                path=root,
                regime="all_data",
                counts={k: v for k, v in top_counts.items() if v},
                current_split_seed=current_split_seed,
                train_ids=train_ids,
            )
        )

    return found


def continued_from_label(label: str) -> str | None:
    """Parent checkpoint name if ``label`` is a ``_plusN`` continuation."""
    match = re.fullmatch(r"(.+)_plus\d+", label)
    return match.group(1) if match else None


def _mermaid_id(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", text)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"n_{cleaned}"
    return cleaned


def _run_pairs_folder_label(news_root: Path, run: dict[str, Any]) -> str | None:
    """Short catalog path for the pairs this checkpoint trained on (from run_meta)."""
    for raw in (run.get("pairs_paths") or {}).values():
        path = resolve_pairs_path(news_root, raw)
        if path is None:
            continue
        folder = path.parent
        try:
            rel = folder.resolve().relative_to(news_root.resolve()).as_posix()
        except ValueError:
            rel = str(folder)
        marker = "outputs/dpo_pairs/"
        if marker in rel:
            return rel.split(marker, 1)[1] or "all_data"
        if rel.endswith("dpo_pairs") or rel.endswith("dpo_pairs/"):
            return "all_data"
        return rel
    return None


def _run_pairs_dir(news_root: Path, run: dict[str, Any]) -> Path | None:
    for raw in (run.get("pairs_paths") or {}).values():
        path = resolve_pairs_path(news_root, raw)
        if path is not None:
            return path.parent.resolve()
    return None


def checkpoint_lineage(
    news_root: Path,
    *,
    runs: list[dict[str, Any]] | None = None,
    pairs_dir: Path | None = None,
) -> dict[str, Any]:
    """Continue-chain lineage for PrefSum checkpoints (+ optional selected-pairs highlight).

    Edges follow ``_plusN`` naming. Each node carries the pairs-folder label from
    ``run_meta`` so a switch (full → size_matched) shows as a dashed pairs edge.
    """
    catalog = list(runs) if runs is not None else list_checkpoint_runs(news_root)
    by_label = {run["label"]: run for run in catalog}
    selected = Path(pairs_dir).resolve() if pairs_dir is not None else None

    nodes: list[dict[str, Any]] = []
    continue_edges: list[dict[str, str]] = []
    pairs_edges: list[dict[str, str]] = []
    pair_nodes: dict[str, str] = {}  # label → mermaid id

    for run in catalog:
        label = run["label"]
        pairs_label = _run_pairs_folder_label(news_root, run)
        pairs_path = _run_pairs_dir(news_root, run)
        uses_selected = bool(
            selected is not None and pairs_path is not None and pairs_path == selected
        )
        nodes.append(
            {
                "label": label,
                "parent": continued_from_label(label),
                "pairs_label": pairs_label,
                "uses_selected": uses_selected,
                "max_steps": run.get("max_steps"),
                "learning_rate": run.get("learning_rate"),
            }
        )
        parent = continued_from_label(label)
        if parent is not None:
            continue_edges.append({"from": parent, "to": label})
        if pairs_label:
            if pairs_label not in pair_nodes:
                pair_nodes[pairs_label] = _mermaid_id(f"pairs_{pairs_label}")
            pairs_edges.append(
                {"from": pairs_label, "to": label, "selected": uses_selected}
            )

    # Include parents that only exist as name prefixes (deleted / not listed).
    known = {node["label"] for node in nodes}
    for edge in continue_edges:
        if edge["from"] not in known:
            nodes.append(
                {
                    "label": edge["from"],
                    "parent": continued_from_label(edge["from"]),
                    "pairs_label": None,
                    "uses_selected": False,
                    "max_steps": None,
                    "learning_rate": None,
                    "missing": True,
                }
            )
            known.add(edge["from"])

    split_info = article_split_info(news_root)
    seed = split_info.seed
    counts = split_info.counts or {}
    fractions = split_info.fractions or {}
    dataset = split_info.dataset or "dataset"
    n_train = counts.get("train", "?")
    n_val = counts.get("val", "?")
    n_test = counts.get("test", "?")
    seed_txt = seed if seed is not None else "?"
    frac_txt = (
        f"{fractions.get('train', '?')}/{fractions.get('val', '?')}/{fractions.get('test', '?')}"
    )
    dataset_short = str(dataset).replace("data/", "").replace('"', "'")

    # Always register catalog pair folders so §0 preprocessing stays visible.
    for source in list_pair_sources(news_root):
        label = str(source.get("label") or "")
        if label and label not in pair_nodes:
            pair_nodes[label] = _mermaid_id(f"pairs_{label}")

    lines = [
        # Top→bottom fits Streamlit width; iframe scrolls when the graph is tall/wide.
        "flowchart TB",
        "  classDef selected fill:#dbeafe,stroke:#2563eb,color:#0f172a",
        "  classDef missing fill:#f8fafc,stroke:#94a3b8,stroke-dasharray: 4 3,color:#64748b",
        "  classDef pairs fill:#f1f5f9,stroke:#64748b,color:#0f172a",
        "  classDef pairsSel fill:#dcfce7,stroke:#16a34a,color:#14532d",
        "  classDef prep fill:#fff7ed,stroke:#ea580c,color:#9a3412",
        "  classDef split fill:#fef3c7,stroke:#d97706,color:#92400e",
        "  subgraph preprocessing[0 · Data preprocessing]",
        f'    orig["Dataset<br/>{dataset_short}"]:::prep',
        f'    splitNode["article_split.json<br/>seed={seed_txt} · {frac_txt}"]:::split',
        f'    trainNode["train · {n_train} articles"]:::split',
        f'    valNode["val · {n_val} articles<br/>score later"]:::split',
        f'    testNode["test · {n_test} articles<br/>score later"]:::split',
        "    orig --> splitNode",
        "    splitNode --> trainNode",
        "    splitNode --> valNode",
        "    splitNode --> testNode",
        "  end",
    ]
    if pair_nodes:
        lines.append("  subgraph pair_folders[Pair folders · select in §1]")
        for pairs_label, mid in sorted(pair_nodes.items(), key=lambda item: item[0]):
            if pairs_label == "held_out/full":
                safe = f"held_out/full · §0 split seed={seed_txt}"
            else:
                safe = pairs_label.replace('"', "'")
            is_sel = any(
                e["from"] == pairs_label and e.get("selected") for e in pairs_edges
            )
            cls = "pairsSel" if is_sel else "pairs"
            lines.append(f'    {mid}["{safe}"]:::{cls}')
        lines.append("  end")
        # Wire folders back to the frozen split / original judgments.
        if "held_out/full" in pair_nodes:
            lines.append(
                f"  trainNode -->|all train pairs| {pair_nodes['held_out/full']}"
            )
        for label, mid in pair_nodes.items():
            if label.startswith("held_out/size_matched/"):
                parent = pair_nodes.get("held_out/full")
                pair_seed = label.rsplit("/", 1)[-1]
                if parent:
                    lines.append(
                        f"  {parent} -.->|{pair_seed} on same train| {mid}"
                    )
                else:
                    lines.append(f"  trainNode -.-> {mid}")
            elif label == "all_data":
                lines.append(f"  orig -->|LEAK includes val/test| {mid}")

    for node in nodes:
        mid = _mermaid_id(node["label"])
        steps = node.get("max_steps")
        lr = node.get("learning_rate")
        bits = [node["label"]]
        if steps is not None:
            bits.append(f"{steps} steps")
        if lr is not None:
            bits.append(f"lr {lr:g}" if isinstance(lr, float) else f"lr {lr}")
        display = "<br/>".join(bits).replace('"', "'")
        cls = "missing" if node.get("missing") else ("selected" if node["uses_selected"] else "")
        suffix = f":::{cls}" if cls else ""
        lines.append(f'  {mid}["{display}"]{suffix}')

    for edge in continue_edges:
        # Only draw if both ends appear as nodes (parent may be synthetic).
        lines.append(
            f"  {_mermaid_id(edge['from'])} -->|plus| {_mermaid_id(edge['to'])}"
        )
    for edge in pairs_edges:
        style = " -.-> " if not edge.get("selected") else " --> "
        lines.append(
            f"  {pair_nodes[edge['from']]}{style}{_mermaid_id(edge['to'])}"
        )

    selected_label: str | None = None
    if selected is not None:
        try:
            selected_label = selected.relative_to(news_root.resolve()).as_posix()
        except ValueError:
            selected_label = str(selected)

    return {
        "nodes": nodes,
        "continue_edges": continue_edges,
        "pairs_edges": pairs_edges,
        "mermaid": "\n".join(lines),
        "selected_pairs": selected_label,
    }


def register_preference_pairs(
    news_root: Path,
    *,
    checkpoint: str,
    set_name: str,
    pairs_path: Path,
    tracker: PreferenceRunTracker | None = None,
) -> str:
    """register : (CheckpointLabel × PreferencePairFile) → run id / status.

    Backend: ``preference_tracking.PreferenceRunTracker`` (Strategy).
    Default ``AnnotatedNewsMlflowTracker``; pass ``tracker=`` or call
    ``set_preference_run_tracker(...)`` to extend / swap.
    """
    from uqlab.summarization.preference_tracking import (
        DEFAULT_PREFERENCE_TRACKER,
        PreferenceRunTracker,
    )

    active: PreferenceRunTracker = tracker or DEFAULT_PREFERENCE_TRACKER
    pair = PreferencePairFile(set_name=set_name, path=Path(pairs_path))
    return active.register_preference_pairs(
        news_root,
        checkpoint=checkpoint,
        set_name=pair.set_name,
        pairs_path=pair.path,
    )


def preference_sets_with_pair_files(
    news_root: Path,
    run: dict[str, Any],
) -> list[str]:
    """Preference-set names that still resolve to a pair jsonl for this checkpoint."""
    found: list[str] = []
    for name in run.get("sets") or []:
        path = resolve_pairs_path(news_root, (run.get("pairs_paths") or {}).get(name))
        if path is not None and path.is_file():
            found.append(name)
    return found


def continue_pair_sources(
    news_root: Path,
    run: dict[str, Any],
    set_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Which pair jsonl each adapter will keep using on continue (from run_meta)."""
    names = list(set_names) if set_names is not None else list(run.get("sets") or [])
    rows: list[dict[str, Any]] = []
    for name in names:
        raw = (run.get("pairs_paths") or {}).get(name)
        path = resolve_pairs_path(news_root, raw)
        if path is not None and path.is_file():
            try:
                rel = path.resolve().relative_to(news_root.resolve()).as_posix()
            except ValueError:
                rel = str(path)
            rows.append(
                {
                    "adapter": name,
                    "pairs": count_jsonl_rows(path),
                    "file": rel,
                }
            )
        else:
            rows.append(
                {
                    "adapter": name,
                    "pairs": None,
                    "file": raw or "(missing run_meta pairs_path)",
                }
            )
    return rows


def pair_folder_metadata_overlap(
    news_root: Path,
    pairs_dir: Path,
    *,
    set_names: list[str] | None = None,
    peer_sources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Overlap of a selected preference folder vs split metadata + other pair catalogs.

    Used when the Training-section dataset changes: each preference-set jsonl is
    compared to ``article_split.json`` (train / val / test) and, optionally, to
    every other ``list_pair_sources`` folder (shared article ids).
    """
    split = load_article_split(news_root)
    train = split.get("train") or set()
    val = split.get("val") or set()
    test = split.get("test") or set()
    pairs_dir = Path(pairs_dir)
    names = list(set_names) if set_names is not None else [
        name
        for name in CHECKPOINT_SET_NAMES
        if (pairs_dir / f"{name}.jsonl").is_file()
    ]
    peers = peer_sources if peer_sources is not None else list_pair_sources(news_root)

    try:
        selected_label = pairs_dir.resolve().relative_to(news_root.resolve()).as_posix()
    except ValueError:
        selected_label = str(pairs_dir)

    by_set: list[dict[str, Any]] = []
    for name in names:
        path = pairs_dir / f"{name}.jsonl"
        ids = pair_file_item_ids(path if path.is_file() else None)
        n_test = len(ids & test)
        by_set.append(
            {
                "preference set": name,
                "articles": len(ids),
                "∩ train": len(ids & train),
                "∩ val": len(ids & val),
                "∩ test": n_test,
                "train_%": round(_overlap_pct(len(ids & train), len(ids)), 1),
                "test_%_of_split": round(_overlap_pct(n_test, len(test)), 1),
                "status": "clean" if n_test == 0 else "LEAK",
            }
        )

    peer_rows: list[dict[str, Any]] = []
    selected_resolved = pairs_dir.resolve()
    for peer in peers:
        peer_path = Path(peer["path"]).resolve()
        if peer_path == selected_resolved:
            continue
        shared_names = sorted(
            set(names) & set((peer.get("counts") or {}).keys())
        )
        if not shared_names:
            continue
        for name in shared_names:
            left = pair_file_item_ids(pairs_dir / f"{name}.jsonl")
            right = pair_file_item_ids(peer_path / f"{name}.jsonl")
            if not left and not right:
                continue
            shared = left & right
            union = left | right
            peer_rows.append(
                {
                    "preference set": name,
                    "vs catalog": peer.get("label") or str(peer_path),
                    "selected": len(left),
                    "peer": len(right),
                    "shared": len(shared),
                    "jaccard_%": round(_overlap_pct(len(shared), len(union)), 1),
                    "selected_only": len(left - right),
                    "peer_only": len(right - left),
                }
            )

    any_leak = any(row["status"] == "LEAK" for row in by_set)
    return {
        "selected_label": selected_label,
        "selected_path": pairs_dir,
        "split_sizes": {
            "train": len(train),
            "val": len(val),
            "test": len(test),
        },
        "by_set": by_set,
        "vs_catalog": peer_rows,
        "clean": not any_leak and bool(by_set),
        "has_split": bool(train or val or test),
    }


def pair_dirs_article_overlap(
    left_dir: Path,
    right_dir: Path,
    set_names: list[str],
) -> list[dict[str, Any]]:
    """Per-set article-id overlap between two preference folders (e.g. Continue vs parent)."""
    rows: list[dict[str, Any]] = []
    left_dir = Path(left_dir)
    right_dir = Path(right_dir)
    for name in set_names:
        left = pair_file_item_ids(left_dir / f"{name}.jsonl")
        right = pair_file_item_ids(right_dir / f"{name}.jsonl")
        if not left and not right:
            continue
        shared = left & right
        union = left | right
        rows.append(
            {
                "preference set": name,
                "selected": len(left),
                "reference": len(right),
                "shared": len(shared),
                "jaccard_%": round(_overlap_pct(len(shared), len(union)), 1),
                "selected_only": len(left - right),
                "reference_only": len(right - left),
            }
        )
    return rows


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
