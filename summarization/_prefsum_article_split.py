"""Article-level train/validation/test split for PrefSum."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ftfy
import numpy as np
import pandas as pd

_DIMS = tuple(f"d{i}" for i in range(1, 9))

# Score rules already implemented in features/preferences.py.
# higher_other_tied — faithfulness / coverage: the other rating stays tied.
# higher_other_tied_or_lower — faithfulness_or_cost / coverage_or_cost:
# the other rating is tied or lower, never higher.
SCORE_RULE_HIGHER_OTHER_TIED = "higher_other_tied"
SCORE_RULE_HIGHER_OTHER_TIED_OR_LOWER = "higher_other_tied_or_lower"
SCORE_RULES = (
    SCORE_RULE_HIGHER_OTHER_TIED,
    SCORE_RULE_HIGHER_OTHER_TIED_OR_LOWER,
)
# Defaults reproduce PreferenceLabeler: faithfulness reads d7, coverage reads d6.
_DEFAULT_SCORE_SPECS = {
    "faithfulness": {
        "attribute": "d7",
        "other": "d6",
        "rule": SCORE_RULE_HIGHER_OTHER_TIED,
    },
    "coverage": {
        "attribute": "d6",
        "other": "d7",
        "rule": SCORE_RULE_HIGHER_OTHER_TIED,
    },
}
# Fixed views for the cost files the research pipeline already writes.
_COST_SET_SPECS = {
    "faithfulness_or_cost": {
        "attribute": "d7",
        "other": "d6",
        "rule": SCORE_RULE_HIGHER_OTHER_TIED_OR_LOWER,
    },
    "coverage_or_cost": {
        "attribute": "d6",
        "other": "d7",
        "rule": SCORE_RULE_HIGHER_OTHER_TIED_OR_LOWER,
    },
}


def rating_column_names(keys: list[str] | tuple[str, ...]) -> list[str]:
    """Rating columns that actually exist on an annotation row, d1…d8 first."""
    present = [column for column in _DIMS if column in keys]
    extra = [
        key
        for key in keys
        if key not in present and key.startswith("d") and key[1:].isdigit()
    ]
    return present + extra


def default_score_specs() -> dict[str, dict[str, str]]:
    """Faithfulness = higher d7, d6 tied. Coverage = higher d6, d7 tied."""
    return {name: dict(spec) for name, spec in _DEFAULT_SCORE_SPECS.items()}


def normalize_score_specs(
    specs: dict[str, dict[str, str]] | None,
) -> dict[str, dict[str, str]]:
    """Fill missing faithfulness/coverage specs with the current rules."""
    base = default_score_specs()
    if not specs:
        return base
    normalized: dict[str, dict[str, str]] = {}
    for name, default in base.items():
        raw = specs.get(name) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"{name} score spec must be a mapping")
        spec = {
            "attribute": str(raw.get("attribute") or default["attribute"]),
            "other": str(raw.get("other") or default["other"]),
            "rule": str(raw.get("rule") or default["rule"]),
        }
        if spec["rule"] not in SCORE_RULES:
            known = ", ".join(SCORE_RULES)
            raise ValueError(f"Unknown {name} rule {spec['rule']!r}. Known: {known}")
        if spec["attribute"] == spec["other"]:
            raise ValueError(
                f"{name}: attribute and other attribute are both `{spec['attribute']}`"
            )
        normalized[name] = spec
    return normalized


def score_rule_plain(attribute: str, other: str, rule: str) -> str:
    """Plain language for an existing score rule. Chosen = higher on ``attribute``."""
    if rule == SCORE_RULE_HIGHER_OTHER_TIED:
        return f"higher on {attribute}, {other} tied"
    if rule == SCORE_RULE_HIGHER_OTHER_TIED_OR_LOWER:
        return f"higher on {attribute}, {other} tied or lower"
    raise ValueError(f"Unknown score rule: {rule}")


def delta_columns(specs: dict[str, dict[str, str]]) -> tuple[str, ...]:
    """d6 and d7 always, plus any column a faithfulness/coverage spec names."""
    columns = ["d6", "d7"]
    for spec in specs.values():
        for key in ("attribute", "other"):
            column = spec[key]
            if column not in columns:
                columns.append(column)
    return tuple(columns)


def delta_view_for_set(
    set_name: str,
    score_specs: dict[str, dict[str, str]] | None = None,
) -> dict[str, str]:
    """Which annotation columns a saved set's chosen/rejected delta uses.

    Joint, overall, and tradeoff stay on d6/d7. Faithfulness and coverage
    follow ``score_specs`` (defaults: d7/d6 and d6/d7, other rating tied).
    """
    specs = normalize_score_specs(score_specs)
    if set_name in specs:
        spec = specs[set_name]
        plain = score_rule_plain(spec["attribute"], spec["other"], spec["rule"])
        return {**spec, "plain": f"{plain}. Chosen is the higher {spec['attribute']}."}
    if set_name in _COST_SET_SPECS:
        spec = _COST_SET_SPECS[set_name]
        plain = score_rule_plain(spec["attribute"], spec["other"], spec["rule"])
        return {**spec, "plain": f"{plain}. Chosen is the higher {spec['attribute']}."}
    if set_name == "joint":
        return {
            "attribute": "d7",
            "other": "d6",
            "rule": "joint",
            "plain": "d6 and d7 move together. Chosen is the higher d7.",
        }
    if set_name == "tradeoff":
        return {
            "attribute": "d6",
            "other": "d7",
            "rule": "human",
            "plain": (
                "d6 and d7 move in opposite directions. "
                "Chosen is the annotator's preferred summary."
            ),
        }
    if set_name == "overall":
        return {
            "attribute": "d6",
            "other": "d7",
            "rule": "human",
            "plain": (
                "Every comparison. Chosen is the annotator's preferred summary. "
                "Deltas are chosen − rejected on d6 and d7."
            ),
        }
    return {
        "attribute": "",
        "other": "",
        "rule": "",
        "plain": f"No preference rule for `{set_name}`.",
    }


def _resolve_dataset(root: Path, dataset_relpath: str) -> Path:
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


def _load_annotation_table(
    path: Path,
    *,
    repair_columns: tuple[str, ...] = ("article", "summary", "title"),
) -> pd.DataFrame:
    """Raw Konvens jsonl → typed columns + ftfy on text fields."""
    frame = pd.read_json(path, lines=True)
    frame["item_id"] = frame["item_id"].astype(str)
    if "row_idx" in frame.columns:
        frame["row_idx"] = frame["row_idx"].astype(int)
    for dim in _DIMS:
        if dim in frame.columns:
            frame[dim] = pd.to_numeric(frame[dim], errors="raise").astype(int)
    if "preferred" in frame.columns:
        frame["preferred"] = frame["preferred"].astype(int)
    for column in repair_columns:
        if column in frame.columns:
            frame[column] = frame[column].map(
                lambda value: ftfy.fix_text(value) if isinstance(value, str) else value
            )
    return frame

SET_NAMES = ("faithfulness", "coverage", "joint", "overall", "tradeoff")
HUMAN_CHOICE_SETS = ("overall", "tradeoff")
MATCHED_SETS = ("faithfulness", "coverage", "joint", "overall")


class _ArticleSplit:
    """ONLY the id partition: data/*.jsonl → dpo_splits/article_split.json.

    Does **not** write DPO preference pairs. That is ``_PreferencePairs``.
    """

    DEFAULT_TRAIN_FRACTION = 0.70
    DEFAULT_VAL_FRACTION = 0.10
    DEFAULT_TEST_FRACTION = 0.20

    def list_annotation_datasets(self, root: Path) -> list[dict[str, Any]]:
        """List raw Konvens annotation files under ``{root}/data/*.jsonl``."""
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

    def split_item_ids(
        self,
        item_ids: list[str] | pd.Series,
        seed: int = 42,
        train: float = DEFAULT_TRAIN_FRACTION,
        val: float = DEFAULT_VAL_FRACTION,
        test: float = DEFAULT_TEST_FRACTION,
        *,
        backend: str = "numpy",
    ) -> dict[str, Any]:
        """Unique article ids → train / val / test lists (no disk write)."""
        if abs(train + val + test - 1.0) > 1e-9:
            raise ValueError("train + val + test must sum to 1")
        if backend not in {"numpy", "sklearn"}:
            raise ValueError(f"backend must be 'numpy' or 'sklearn', got {backend!r}")
        article_ids = sorted(
            {str(item_id) for item_id in item_ids},
            key=lambda item_id: (int(item_id), item_id),
        )
        if backend == "sklearn":
            return self._split_item_ids_sklearn(
                article_ids, seed=seed, train=train, val=val, test=test
            )
        return self._split_item_ids_numpy(
            article_ids, seed=seed, train=train, val=val, test=test
        )

    def _split_item_ids_numpy(
        self,
        article_ids: list[str],
        *,
        seed: int,
        train: float,
        val: float,
        test: float,
    ) -> dict[str, Any]:
        """Bake-off default: permute once, slice by rounded counts (seed 42 → 295/42/85)."""
        n = len(article_ids)
        n_train = int(round(n * train))
        n_val = int(round(n * val))
        if n_train + n_val >= n:
            n_val = max(0, n - n_train - 1)
        n_test = n - n_train - n_val
        order = [article_ids[i] for i in np.random.default_rng(seed).permutation(n)]
        return {
            "train": order[:n_train],
            "val": order[n_train : n_train + n_val],
            "test": order[n_train + n_val :],
            "seed": seed,
            "fractions": {"train": train, "val": val, "test": test},
            "counts": {"train": n_train, "val": n_val, "test": n_test},
            "backend": "numpy",
        }

    def _split_item_ids_sklearn(
        self,
        article_ids: list[str],
        *,
        seed: int,
        train: float,
        val: float,
        test: float,
    ) -> dict[str, Any]:
        """Two ``train_test_split`` calls (clearer; different ids than numpy at same seed)."""
        from sklearn.model_selection import train_test_split

        if len(article_ids) < 3:
            raise ValueError("Need at least 3 articles for train/val/test")
        train_val, test_ids = train_test_split(
            article_ids, test_size=test, random_state=int(seed), shuffle=True
        )
        remain = train + val
        if remain <= 0:
            raise ValueError("train + val must be > 0")
        train_ids, val_ids = train_test_split(
            train_val,
            test_size=val / remain,
            random_state=int(seed),
            shuffle=True,
        )
        train_ids, val_ids, test_ids = list(train_ids), list(val_ids), list(test_ids)
        return {
            "train": train_ids,
            "val": val_ids,
            "test": test_ids,
            "seed": seed,
            "fractions": {"train": train, "val": val, "test": test},
            "counts": {
                "train": len(train_ids),
                "val": len(val_ids),
                "test": len(test_ids),
            },
            "backend": "sklearn",
        }

    def preview_article_split(
        self,
        root: Path,
        *,
        dataset_relpath: str,
        seed: int,
        train: float = DEFAULT_TRAIN_FRACTION,
        val: float = DEFAULT_VAL_FRACTION,
        test: float = DEFAULT_TEST_FRACTION,
        backend: str = "numpy",
    ) -> dict[str, Any]:
        """Counts only — does not write disk."""
        table = _load_annotation_table(_resolve_dataset(root, dataset_relpath))
        ids = table["item_id"].astype(str).unique().tolist()
        split = self.split_item_ids(
            ids, seed=int(seed), train=train, val=val, test=test, backend=backend
        )
        return {
            "dataset": dataset_relpath,
            "seed": split["seed"],
            "fractions": split["fractions"],
            "counts": split["counts"],
            "backend": split.get("backend", backend),
            "n_articles": len(ids),
            "n_rows": len(table),
        }

    def apply_article_split(
        self,
        root: Path,
        *,
        dataset_relpath: str,
        seed: int,
        train: float = DEFAULT_TRAIN_FRACTION,
        val: float = DEFAULT_VAL_FRACTION,
        test: float = DEFAULT_TEST_FRACTION,
        backend: str = "numpy",
    ) -> dict[str, Any]:
        """Write ``outputs/dpo_splits/article_split.json`` only (no preference pairs)."""
        root = Path(root)
        table = _load_annotation_table(_resolve_dataset(root, dataset_relpath))
        split = self.split_item_ids(
            table["item_id"].astype(str).unique().tolist(),
            seed=int(seed),
            train=train,
            val=val,
            test=test,
            backend=backend,
        )
        split["dataset"] = dataset_relpath
        split_path = root / "outputs" / "dpo_splits" / "article_split.json"
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(
            json.dumps(split, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return {
            "split_path": str(split_path),
            "dataset": dataset_relpath,
            "seed": split["seed"],
            "fractions": split["fractions"],
            "counts": split["counts"],
            "backend": split.get("backend", backend),
            "pairs": {},
        }


_article_split = _ArticleSplit()

@dataclass(frozen=True)
class ArticleSplit(_ArticleSplit):
    """Frozen id partition on disk (``outputs/dpo_splits/article_split.json``).

    Extends ``_ArticleSplit`` for list/preview/apply. Preference dims live on
    ``PreferencePairs`` / module ``SET_NAMES`` (not here).
    """

    # Re-exported so older UI code can still read ArticleSplit.SET_NAMES
    SET_NAMES = SET_NAMES
    MATCHED_SETS = MATCHED_SETS
    HUMAN_CHOICE_SETS = HUMAN_CHOICE_SETS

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



def article_split_info(news_root: Path) -> ArticleSplit:
    """Read the frozen split from disk."""
    return ArticleSplit.from_root(news_root)


def load_article_split(news_root: Path) -> dict[str, set[str]]:
    """Return the split as train/validation/test ID sets."""
    return article_split_info(news_root).id_sets()


def article_partition(news_root: Path) -> dict[str, int] | None:
    """Return counts for the frozen split and optional size-matched subset."""
    return article_split_info(news_root).partition_counts()


def list_annotation_datasets(news_root: Path) -> list[dict[str, Any]]:
    """List annotation JSONL files suitable for the PrefSum picker."""
    rows = _article_split.list_annotation_datasets(news_root)
    return [{k: (str(v) if k == "path" else v) for k, v in row.items()} for row in rows]


def preview_article_split(
    news_root: Path,
    *,
    dataset_relpath: str,
    seed: int,
    train: float,
    val: float,
    test: float,
    backend: str = "numpy",
) -> dict[str, Any]:
    """Return split counts without writing the split file."""
    return _article_split.preview_article_split(
        news_root,
        dataset_relpath=dataset_relpath,
        seed=int(seed),
        train=float(train),
        val=float(val),
        test=float(test),
        backend=backend,
    )
