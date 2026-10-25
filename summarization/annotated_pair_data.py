"""PrefSum data port: §0 ArticleSplit + preference-pair path helpers.

Injected as ``PrefSumContracts.data`` (also re-exports ``annotated_pair_catalog``).

Layout:
  ``_ArticleSplit`` / ``_article_split`` — §0 mother (freeze split + rebuild pairs)
  ``ArticleSplit`` — frozen disk attrs (extends mother)
  ``PreferencePairFile`` + path helpers — shared with catalog / eval
  catalog (§1–§2, page bootstrap) lives in ``annotated_pair_catalog``
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ftfy
import numpy as np
import pandas as pd

from uqlab.summarization.annotated_news_paths import (
    list_facets,  # PrefSumDataContract surface (re-exported attribute)
)

# SetName ∈ {coverage, faithfulness, overall, joint, …}  (CHECKPOINT_SET_NAMES)
# ItemId  := str
# Split   := {train, val, test}


class _ArticleSplit:
    """§0 mother: annotation jsonl → article_split.json → optional DPO pair jsonls."""

    DEFAULT_TRAIN_FRACTION = 0.70
    DEFAULT_VAL_FRACTION = 0.10
    DEFAULT_TEST_FRACTION = 0.20
    MAX_ARTICLE_CHARS = 1400
    SET_NAMES = ("faithfulness", "coverage", "joint", "overall", "tradeoff")
    HUMAN_CHOICE_SETS = ("overall", "tradeoff")
    MATCHED_SETS = ("faithfulness", "coverage", "joint", "overall")
    _DIMS = tuple(f"d{i}" for i in range(1, 9))


    def list_annotation_datasets(self, root: Path) -> list[dict[str, Any]]:
        """Konvens-style ``data/*.jsonl`` for the §0 picker."""
        data_dir = Path(root) / "data"
        if not data_dir.is_dir():
            return []
        found: list[dict[str, Any]] = []
        for path in sorted(data_dir.glob("*.jsonl")):
            try:
                with path.open(encoding="utf-8") as handle:
                    first = next((line for line in handle if line.strip()), "")
                if not first:
                    continue
                row = json.loads(first)
            except (OSError, json.JSONDecodeError):
                continue
            if "item_id" not in row:
                continue
            if not any(key in row for key in ("article", "preferred", "d6", "d7")):
                continue
            ids: set[str] = set()
            n_rows = 0
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    n_rows += 1
                    ids.add(str(json.loads(line).get("item_id")))
            found.append(
                {
                    "label": path.name,
                    "relpath": path.relative_to(root).as_posix(),
                    "path": path,
                    "n_rows": n_rows,
                    "n_articles": len(ids),
                }
            )
        return found


    def split_item_ids(self, 
        item_ids: list[str] | pd.Series,
        seed: int = 42,
        train: float = DEFAULT_TRAIN_FRACTION,
        val: float = DEFAULT_VAL_FRACTION,
        test: float = DEFAULT_TEST_FRACTION,
    ) -> dict[str, Any]:
        """Shuffle article ids once → train / val / test lists."""
        if abs(train + val + test - 1.0) > 1e-9:
            raise ValueError("train + val + test must sum to 1")
        article_ids = sorted(
            {str(item_id) for item_id in item_ids},
            key=lambda item_id: (int(item_id), item_id),
        )
        n = len(article_ids)
        n_train = int(round(n * train))
        n_val = int(round(n * val))
        if n_train + n_val >= n:
            n_val = max(0, n - n_train - 1)
        n_test = n - n_train - n_val
        order = [
            article_ids[i] for i in np.random.default_rng(seed).permutation(n)
        ]
        return {
            "train": order[:n_train],
            "val": order[n_train : n_train + n_val],
            "test": order[n_train + n_val :],
            "seed": seed,
            "fractions": {"train": train, "val": val, "test": test},
            "counts": {"train": n_train, "val": n_val, "test": n_test},
        }


    def preview_article_split(self, 
        root: Path,
        *,
        dataset_relpath: str,
        seed: int,
        train: float = DEFAULT_TRAIN_FRACTION,
        val: float = DEFAULT_VAL_FRACTION,
        test: float = DEFAULT_TEST_FRACTION,
    ) -> dict[str, Any]:
        """Counts only — does not write disk."""
        table = self._load_annotation_table(self._resolve_dataset(root, dataset_relpath))
        ids = table["item_id"].astype(str).unique().tolist()
        split = self.split_item_ids(ids, seed=int(seed), train=train, val=val, test=test)
        return {
            "dataset": dataset_relpath,
            "seed": split["seed"],
            "fractions": split["fractions"],
            "counts": split["counts"],
            "n_articles": len(ids),
            "n_rows": len(table),
        }


    def apply_article_split(self, 
        root: Path,
        *,
        dataset_relpath: str,
        seed: int,
        train: float = DEFAULT_TRAIN_FRACTION,
        val: float = DEFAULT_VAL_FRACTION,
        test: float = DEFAULT_TEST_FRACTION,
        rebuild_pairs: bool = True,
        size_match_seeds: list[int] | tuple[int, ...] | None = (0, 1, 2),
    ) -> dict[str, Any]:
        """Freeze article ids; optionally rewrite DPO pair folders."""
        root = Path(root)
        table = self._load_annotation_table(self._resolve_dataset(root, dataset_relpath))
        split = self.split_item_ids(
            table["item_id"].astype(str).unique().tolist(),
            seed=int(seed),
            train=train,
            val=val,
            test=test,
        )
        split["dataset"] = dataset_relpath

        split_path = root / "outputs" / "dpo_splits" / "article_split.json"
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(
            json.dumps(split, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        result: dict[str, Any] = {
            "split_path": str(split_path),
            "dataset": dataset_relpath,
            "seed": split["seed"],
            "fractions": split["fractions"],
            "counts": split["counts"],
            "pairs": {},
        }
        if not rebuild_pairs:
            return result

        # One row per annotator A/B comparison (two summaries of one article).
        comparisons = self._comparisons_from_annotations(table)
        # Which split produced this pair folder (for STALE checks in PrefSum §1).
        split_stamp = {
            "dataset": dataset_relpath,
            "split_seed": split["seed"],
            "fractions": split["fractions"],
            "counts": split["counts"],
        }
        pairs_root = root / "outputs" / "dpo_pairs"

        # set_name → chosen/rejected rows (every article = LEAK if trained as held-out).
        pairs_all = self._pairs_by_set(comparisons, self.SET_NAMES)
        result["pairs"]["all_data"] = self._write_pairs_dir(
            pairs_root, pairs_all, {**split_stamp, "regime": "all_data"}
        )

        train_ids = {str(i) for i in split["train"]}
        pairs_train = self._pairs_by_set(
            comparisons.loc[comparisons["item_id"].astype(str).isin(train_ids)],
            self.SET_NAMES,
        )
        result["pairs"]["held_out/full"] = self._write_pairs_dir(
            pairs_root / "held_out" / "full",
            pairs_train,
            {**split_stamp, "regime": "held_out_full"},
        )

        for match_seed in list(size_match_seeds or []):
            matched = self._one_pair_per_article(
                {name: pairs_train[name] for name in self.MATCHED_SETS if name in pairs_train},
                seed=int(match_seed),
            )
            key = f"held_out/size_matched/seed_{match_seed}"
            result["pairs"][key] = self._write_pairs_dir(
                pairs_root / "held_out" / "size_matched" / f"seed_{match_seed}",
                matched,
                {
                    **split_stamp,
                    "regime": "held_out_size_matched",
                    "pair_seed": int(match_seed),
                },
            )
        return result


    def _write_pairs_dir(self, 
        directory: Path,
        pairs_by_set: dict[str, pd.DataFrame],
        split_stamp: dict[str, Any],
    ) -> dict[str, int]:
        """Write ``{set}.jsonl`` + ``SPLIT_PROVENANCE.json``; return |rows| per set."""
        directory.mkdir(parents=True, exist_ok=True)
        counts: dict[str, int] = {}
        for name, pairs in pairs_by_set.items():
            with (directory / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
                for row in pairs.to_dict(orient="records"):
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[name] = len(pairs)
        (directory / "SPLIT_PROVENANCE.json").write_text(
            json.dumps(split_stamp, indent=2) + "\n", encoding="utf-8"
        )
        return counts


    def _resolve_dataset(self, root: Path, dataset_relpath: str) -> Path:
        path = Path(dataset_relpath.strip())
        if not path.is_absolute():
            path = Path(root) / path
        path = path.resolve()
        try:
            path.relative_to(Path(root).resolve())
        except ValueError as exc:
            raise ValueError(f"Dataset must live under project root: {path}") from exc
        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return path


    def _load_annotation_table(self, path: Path) -> pd.DataFrame:
        """Raw Konvens jsonl → typed columns + ftfy on text fields."""
        frame = pd.read_json(path, lines=True)
        frame["item_id"] = frame["item_id"].astype(str)
        if "row_idx" in frame.columns:
            frame["row_idx"] = frame["row_idx"].astype(int)
        for dim in self._DIMS:
            if dim in frame.columns:
                frame[dim] = pd.to_numeric(frame[dim], errors="raise").astype(int)
        if "preferred" in frame.columns:
            frame["preferred"] = frame["preferred"].astype(int)
        for column in ("article", "summary", "title"):
            if column in frame.columns:
                frame[column] = frame[column].map(
                    lambda value: ftfy.fix_text(value) if isinstance(value, str) else value
                )
        return frame


    def _rule_from_deltas(self, d6_delta: int, d7_delta: int) -> str:
        """Which preference set a comparison belongs to (from coverage/faithfulness scores)."""
        if d6_delta == 0 and d7_delta == 0:
            return "tie"
        if d7_delta != 0 and d6_delta == 0:
            return "faithfulness"
        if d6_delta != 0 and d7_delta == 0:
            return "coverage"
        if (d6_delta > 0) == (d7_delta > 0):
            return "joint"
        return "tradeoff"


    def _score_says_left_wins(self, rule: str, d6_delta: int, d7_delta: int) -> bool | None:
        if rule == "faithfulness":
            return d7_delta > 0
        if rule == "coverage":
            return d6_delta > 0
        if rule == "joint":
            return d7_delta > 0
        return None


    def _comparisons_from_annotations(self, annotations: pd.DataFrame) -> pd.DataFrame:
        """Annotation rows → one comparison per (article pair, annotator).

        Each comparison: two summaries of the same article; annotator preferred one.
        """
        rows: list[dict[str, Any]] = []
        for (_, _), group in annotations.groupby(["row_idx", "annotator"], sort=False):
            group = group.sort_values("annotation_id")
            if len(group) != 2 or int(group["preferred"].sum()) != 1:
                continue
            left, right = group.iloc[0], group.iloc[1]
            d6 = int(left["d6"]) - int(right["d6"])
            d7 = int(left["d7"]) - int(right["d7"])
            rule = self._rule_from_deltas(d6, d7)
            rows.append(
                {
                    "item_id": str(left["item_id"]),
                    "label": rule,
                    "d6_delta": d6,
                    "d7_delta": d7,
                    "left_wins": self._score_says_left_wins(rule, d6, d7),
                    "pref_left": int(left["preferred"]) == 1,
                    "article": str(left["article"])[:self.MAX_ARTICLE_CHARS],
                    "summary_left": str(left["summary"]),
                    "summary_right": str(right["summary"]),
                    "model_left": left["model"],
                    "model_right": right["model"],
                }
            )
        return pd.DataFrame(rows)


    def _to_chosen_rejected(self, frame: pd.DataFrame, left_wins: pd.Series) -> pd.DataFrame:
        """Comparison rows → DPO rows (chosen / rejected summary)."""
        out = []
        for record, wins in zip(frame.itertuples(index=False), left_wins.to_numpy()):
            if wins:
                chosen, rejected = record.summary_left, record.summary_right
                chosen_model, rejected_model = record.model_left, record.model_right
            else:
                chosen, rejected = record.summary_right, record.summary_left
                chosen_model, rejected_model = record.model_right, record.model_left
            out.append(
                {
                    "item_id": record.item_id,
                    "optimizer": "dpo",
                    "article": record.article,
                    "chosen": chosen,
                    "rejected": rejected,
                    "chosen_model": chosen_model,
                    "rejected_model": rejected_model,
                }
            )
        return pd.DataFrame(out)


    def _pairs_by_set(self, 
        comparisons: pd.DataFrame,
        set_names: tuple[str, ...] | list[str] = SET_NAMES,
    ) -> dict[str, pd.DataFrame]:
        """For each preference dimension → DPO chosen/rejected rows.

        ``overall`` keeps every comparison; other names keep ``label == name``.
        """
        pairs: dict[str, pd.DataFrame] = {}
        for name in set_names:
            frame = (
                comparisons
                if name == "overall"
                else comparisons[comparisons["label"] == name]
            )
            wins = (
                frame["pref_left"]
                if name in self.HUMAN_CHOICE_SETS
                else frame["left_wins"].astype(bool)
            )
            pairs[name] = self._to_chosen_rejected(frame, wins)
        return pairs



    def _one_pair_per_article(self, 
        pairs_by_set: dict[str, pd.DataFrame],
        *,
        seed: int,
        set_names: tuple[str, ...] = MATCHED_SETS,
    ) -> dict[str, pd.DataFrame]:
        """Size-match: same articles in every set, one pair each (seed picks which)."""
        names = tuple(name for name in set_names if name in pairs_by_set)
        if not names:
            raise ValueError("No pair frames to size-match")
        shared: set[str] | None = None
        for name in names:
            these = set(pairs_by_set[name]["item_id"].astype(str))
            shared = these if shared is None else shared & these
        if not shared:
            raise ValueError("No article has a pair in every set")
        shared_ids = sorted(shared, key=lambda item_id: (int(item_id), item_id))
        capped: dict[str, pd.DataFrame] = {}
        for set_index, name in enumerate(names):
            pairs = pairs_by_set[name].copy()
            pairs["item_id"] = pairs["item_id"].astype(str)
            by_article = {
                item_id: group for item_id, group in pairs.groupby("item_id", sort=False)
            }
            rng = np.random.default_rng((seed, set_index))
            kept = [
                by_article[item_id].iloc[int(rng.integers(0, len(by_article[item_id])))]
                for item_id in shared_ids
            ]
            capped[name] = pd.DataFrame(kept).reset_index(drop=True)
        return capped


_article_split = _ArticleSplit()


@dataclass(frozen=True)
class ArticleSplit(_ArticleSplit):
    """Frozen ArticleSplit attrs on disk (extends §0 mother for ops).

    path      : Path                 # outputs/dpo_splits/article_split.json
    exists    : Bool
    dataset   : RelPath | ⊥
    seed      : ℕ | ⊥
    fractions : Split → [0,1]
    counts    : Split → ℕ
    train,val,test : Seq(ItemId)
    """

    path: Path
    exists: bool
    dataset: str | None = None
    seed: int | None = None
    fractions: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(
        default_factory=lambda: {"train": 0, "val": 0, "test": 0}
    )
    train: tuple[str, ...] = ()
    val: tuple[str, ...] = ()
    test: tuple[str, ...] = ()

    @classmethod
    def from_root(cls, news_root: Path) -> ArticleSplit:
        """disk(article_split.json) → ArticleSplit (empty if missing)."""
        path = Path(news_root) / "outputs" / "dpo_splits" / "article_split.json"
        if not path.is_file():
            return cls(path=path, exists=False)
        raw = json.loads(path.read_text(encoding="utf-8"))
        train = tuple(str(item) for item in (raw.get("train") or []))
        val = tuple(str(item) for item in (raw.get("val") or []))
        test = tuple(str(item) for item in (raw.get("test") or []))
        counts = raw.get("counts") or {
            "train": len(train),
            "val": len(val),
            "test": len(test),
        }
        return cls(
            path=path,
            exists=True,
            dataset=raw.get("dataset") or "data/annotations_clean.jsonl",
            seed=raw.get("seed"),
            fractions=dict(raw.get("fractions") or {}),
            counts=dict(counts),
            train=train,
            val=val,
            test=test,
        )

    def id_sets(self) -> dict[str, set[str]]:
        """ArticleSplit → { s ∈ Split ↦ set(s) }."""
        return {
            "train": set(self.train),
            "val": set(self.val),
            "test": set(self.test),
        }

    def partition_counts(self) -> dict[str, int] | None:
        """|·| summary (+ size-matched ⊂ train). ⊥ if ¬exists."""
        if not self.exists:
            return None
        train = set(self.train)
        val = set(self.val)
        test = set(self.test)
        shared: set[str] = set()
        size_file = (
            self.path.parent.parent
            / "dpo_pairs"
            / "held_out"
            / "size_matched"
            / "seed_0"
            / "coverage.jsonl"
        )
        if size_file.is_file():
            with size_file.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        shared.add(str(json.loads(line)["item_id"]))
        shared &= train
        other = train - shared
        return {
            "size_match": len(shared),
            "other_train": len(other),
            "validation": len(val),
            "test": len(test),
            "test_and_size_match": len(test & shared),
            "test_and_other_train": len(test & other),
        }


@dataclass(frozen=True)
class PreferencePairFile:
    """PreferencePairFile : SetName → jsonl of DPO rows."""

    set_name: str
    path: Path
    pairs: int | None = None


# --- §0 public API (UI: info → datasets → preview → apply) -----------------


def article_split_info(news_root: Path) -> ArticleSplit:
    """disk(article_split.json) → ArticleSplit."""
    return ArticleSplit.from_root(news_root)


def load_article_split(news_root: Path) -> dict[str, set[str]]:
    """ArticleSplit → { s ∈ Split ↦ set(s) }."""
    return article_split_info(news_root).id_sets()


def article_partition(news_root: Path) -> dict[str, int] | None:
    """|·| summary of ArticleSplit (+ size-matched ⊂ train)."""
    return article_split_info(news_root).partition_counts()


def list_annotation_datasets(news_root: Path) -> list[dict[str, Any]]:
    """Annotation ``data/*.jsonl`` that look like Konvens (for the §0 picker)."""
    rows = _article_split.list_annotation_datasets(news_root)
    return [
        {k: (str(v) if k == "path" else v) for k, v in row.items()}
        for row in rows
    ]


def preview_article_split(
    news_root: Path,
    *,
    dataset_relpath: str,
    seed: int,
    train: float,
    val: float,
    test: float,
) -> dict[str, Any]:
    """Same split math as apply, counts only — does not write disk."""
    return _article_split.preview_article_split(
        news_root,
        dataset_relpath=dataset_relpath,
        seed=int(seed),
        train=float(train),
        val=float(val),
        test=float(test),
    )


def apply_article_split(
    news_root: Path,
    *,
    dataset_relpath: str,
    seed: int,
    train: float,
    val: float,
    test: float,
    rebuild_pairs: bool = True,
    size_match_seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Write ``article_split.json``; optionally rewrite DPO pair jsonls."""
    seeds = list(size_match_seeds) if size_match_seeds is not None else [0, 1, 2]
    return _article_split.apply_article_split(
        news_root,
        dataset_relpath=dataset_relpath,
        seed=int(seed),
        train=float(train),
        val=float(val),
        test=float(test),
        rebuild_pairs=bool(rebuild_pairs),
        size_match_seeds=seeds,
    )


# --- path helpers (shared with catalog / eval) -----------------------------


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


def pair_file_item_ids(path: Path | None) -> set[str]:
    """Article ids that appear as preference pairs in one jsonl."""
    ids: set[str] = set()
    if path is None or not path.is_file():
        return ids
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                ids.add(str(json.loads(line).get("item_id")))
    return ids


# --- catalog / §1–§2 (other file; same PrefSumContracts.data surface) ------

from uqlab.summarization.annotated_pair_catalog import (  # noqa: E402, F401
    checkpoint_lineage,
    continue_pair_sources,
    continued_from_label,
    copy_preference_pairs,
    list_checkpoint_runs,
    list_pair_sources,
    pair_dirs_article_overlap,
    pair_folder_metadata_overlap,
    preference_sets_with_pair_files,
    register_preference_pairs,
)
