"""Build preference pairs from annotation comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from uqlab.summarization._prefsum_article_split import (
    _COST_SET_SPECS,
    HUMAN_CHOICE_SETS,
    MATCHED_SETS,
    SCORE_RULE_HIGHER_OTHER_TIED,
    SCORE_RULE_HIGHER_OTHER_TIED_OR_LOWER,
    SET_NAMES,
    ArticleSplit,
    _load_annotation_table,
    _resolve_dataset,
    delta_columns,
    delta_view_for_set,
    normalize_score_specs,
    rating_column_names,
)


class _PreferencePairs:
    """ONLY DPO preference pairs from a frozen ArticleSplit.train.

    Writes ``outputs/dpo_pairs/held_out/full/{dim}.jsonl`` (+ optional size_matched).
    Does **not** write ``article_split.json``.
    """

    SET_NAMES = SET_NAMES
    HUMAN_CHOICE_SETS = HUMAN_CHOICE_SETS
    MATCHED_SETS = MATCHED_SETS
    MAX_ARTICLE_CHARS = 1400

    def build_train_preference_pairs(
        self,
        root: Path,
        *,
        set_names: tuple[str, ...] | list[str] | None = None,
        write_all_data: bool = False,
        size_match_seeds: list[int] | tuple[int, ...] | None = None,
        write_full: bool = True,
        score_specs: dict[str, dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Frozen ArticleSplit.train → ``dpo_pairs/held_out/…`` preference jsonls.

        ``score_specs`` parametrizes faithfulness and coverage only.
        ``None`` keeps higher ``d7`` with ``d6`` tied, and higher ``d6`` with ``d7`` tied.
        Joint, overall, and tradeoff stay on ``d6`` / ``d7`` and the annotator choice.
        """
        root = Path(root)
        frozen = ArticleSplit.from_root(root)
        if not frozen.exists:
            raise FileNotFoundError(
                f"No frozen ArticleSplit at {frozen.path}; apply_article_split first."
            )
        names = tuple(set_names) if set_names is not None else self.SET_NAMES
        unknown = [n for n in names if n not in self.SET_NAMES]
        if unknown:
            raise ValueError(f"Unknown preference set(s): {unknown}; known={self.SET_NAMES}")
        if not frozen.train:
            raise ValueError("Frozen ArticleSplit has empty train id list.")
        specs = normalize_score_specs(score_specs)

        dataset_relpath = frozen.dataset or "data/annotations_clean.jsonl"
        table = _load_annotation_table(_resolve_dataset(root, dataset_relpath))
        comparisons = self._comparisons_from_annotations(table, delta_columns(specs))
        train_ids = set(frozen.train)
        train_comps = comparisons.loc[
            comparisons["item_id"].astype(str).isin(train_ids)
        ]
        pairs_train = self._pairs_by_set(train_comps, names, specs)
        split_stamp = {
            "dataset": dataset_relpath,
            "split_seed": frozen.seed,
            "fractions": dict(frozen.fractions or {}),
            "counts": dict(frozen.counts or {}),
            "set_names": list(names),
            "score_specs": {key: specs[key] for key in ("faithfulness", "coverage")},
        }
        pairs_root = root / "outputs" / "dpo_pairs"
        result: dict[str, Any] = {
            "set_names": list(names),
            "train_articles": len(train_ids),
            "pairs": {},
        }
        if write_all_data:
            result["pairs"]["all_data"] = self._write_pairs_dir(
                pairs_root,
                self._pairs_by_set(comparisons, names, specs),
                {**split_stamp, "regime": "all_data"},
            )
        if write_full:
            result["pairs"]["held_out/full"] = self._write_pairs_dir(
                pairs_root / "held_out" / "full",
                pairs_train,
                {**split_stamp, "regime": "held_out_full"},
            )
            result["n_pairs"] = dict(result["pairs"]["held_out/full"] or {})
            result["pairs_dir"] = str(pairs_root / "held_out" / "full")

        matched_names = tuple(n for n in names if n in self.MATCHED_SETS)
        for match_seed in list(size_match_seeds or []):
            if len(matched_names) < 2:
                break
            matched = self._one_pair_per_article(
                {name: pairs_train[name] for name in matched_names if name in pairs_train},
                seed=int(match_seed),
                set_names=matched_names,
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

    def _write_pairs_dir(
        self,
        directory: Path,
        pairs_by_set: dict[str, pd.DataFrame],
        split_stamp: dict[str, Any],
    ) -> dict[str, int]:
        directory.mkdir(parents=True, exist_ok=True)
        keep = set(pairs_by_set)
        for name in self.SET_NAMES:
            if name in keep:
                continue
            stale = directory / f"{name}.jsonl"
            if stale.is_file():
                stale.unlink()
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

    def _rule_from_deltas(self, d6_delta: int, d7_delta: int) -> str:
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

    def _comparisons_from_annotations(
        self,
        annotations: pd.DataFrame,
        columns: tuple[str, ...] = ("d6", "d7"),
    ) -> pd.DataFrame:
        columns = tuple(dict.fromkeys(("d6", "d7", *columns)))
        missing = [column for column in columns if column not in annotations.columns]
        if missing:
            have = ", ".join(rating_column_names(list(annotations.columns))) or "(none)"
            raise ValueError(
                f"Annotation column(s) {', '.join(missing)} not in the dataset. "
                f"Rating columns: {have}"
            )
        rows: list[dict[str, Any]] = []
        for (_, _), group in annotations.groupby(["row_idx", "annotator"], sort=False):
            group = group.sort_values("annotation_id")
            if len(group) != 2 or int(group["preferred"].sum()) != 1:
                continue
            left, right = group.iloc[0], group.iloc[1]
            deltas = {
                column: int(left[column]) - int(right[column]) for column in columns
            }
            d6, d7 = deltas["d6"], deltas["d7"]
            rule = self._rule_from_deltas(d6, d7)
            row: dict[str, Any] = {
                "item_id": str(left["item_id"]),
                "label": rule,
                "left_wins": self._score_says_left_wins(rule, d6, d7),
                "pref_left": int(left["preferred"]) == 1,
                "article": str(left["article"])[: self.MAX_ARTICLE_CHARS],
                "summary_left": str(left["summary"]),
                "summary_right": str(right["summary"]),
                "model_left": left["model"],
                "model_right": right["model"],
            }
            for column, delta in deltas.items():
                row[f"{column}_delta"] = delta
            rows.append(row)
        return pd.DataFrame(rows)

    def _score_frame(
        self,
        comparisons: pd.DataFrame,
        spec: dict[str, str],
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Existing score rule: higher on ``attribute``, other tied or tied-or-lower."""
        focus_name = f"{spec['attribute']}_delta"
        other_name = f"{spec['other']}_delta"
        if comparisons.empty or focus_name not in comparisons.columns:
            return comparisons.iloc[0:0], pd.Series(dtype=bool)
        focus = comparisons[focus_name]
        other = comparisons[other_name]
        if spec["rule"] == SCORE_RULE_HIGHER_OTHER_TIED:
            mask = (focus != 0) & (other == 0)
        elif spec["rule"] == SCORE_RULE_HIGHER_OTHER_TIED_OR_LOWER:
            same_direction = (focus != 0) & (other != 0) & ((focus > 0) == (other > 0))
            mask = (focus != 0) & ~same_direction
        else:
            raise ValueError(f"Unknown score rule: {spec['rule']}")
        frame = comparisons.loc[mask]
        wins = frame[focus_name] > 0
        return frame, wins

    def _frame_and_wins(
        self,
        comparisons: pd.DataFrame,
        name: str,
        specs: dict[str, dict[str, str]],
    ) -> tuple[pd.DataFrame, pd.Series]:
        if name in specs:
            return self._score_frame(comparisons, specs[name])
        if name in _COST_SET_SPECS:
            return self._score_frame(comparisons, _COST_SET_SPECS[name])
        if comparisons.empty or "label" not in comparisons.columns:
            return comparisons.iloc[0:0], pd.Series(dtype=bool)
        if name == "overall":
            return comparisons, comparisons["pref_left"]
        frame = comparisons[comparisons["label"] == name]
        wins = (
            frame["pref_left"]
            if name in self.HUMAN_CHOICE_SETS
            else frame["left_wins"].astype(bool)
        )
        return frame, wins

    def _to_chosen_rejected(self, frame: pd.DataFrame, left_wins: pd.Series) -> pd.DataFrame:
        out = []
        for record, wins in zip(frame.itertuples(index=False), left_wins.to_numpy(), strict=True):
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

    def _pairs_by_set(
        self,
        comparisons: pd.DataFrame,
        set_names: tuple[str, ...] | list[str] | None = None,
        score_specs: dict[str, dict[str, str]] | None = None,
    ) -> dict[str, pd.DataFrame]:
        names = tuple(set_names) if set_names is not None else self.SET_NAMES
        specs = normalize_score_specs(score_specs)
        pairs: dict[str, pd.DataFrame] = {}
        for name in names:
            frame, wins = self._frame_and_wins(comparisons, name, specs)
            pairs[name] = self._to_chosen_rejected(frame, wins)
        return pairs

    def _directed_deltas(
        self,
        frame: pd.DataFrame,
        left_wins: pd.Series,
        attribute: str,
        other: str,
    ) -> list[dict[str, Any]]:
        """Chosen − rejected on the two columns the rule reads. Not written to jsonl."""
        if frame.empty:
            return []
        focus = frame[f"{attribute}_delta"].to_numpy()
        other_delta = frame[f"{other}_delta"].to_numpy()
        rows: list[dict[str, Any]] = []
        for record, wins, focus_delta, other_value in zip(
            frame.itertuples(index=False),
            left_wins.to_numpy(),
            focus,
            other_delta,
            strict=True,
        ):
            sign = 1 if wins else -1
            if wins:
                chosen, rejected = record.summary_left, record.summary_right
            else:
                chosen, rejected = record.summary_right, record.summary_left
            rows.append(
                {
                    "item_id": str(record.item_id),
                    "chosen": str(chosen),
                    "rejected": str(rejected),
                    f"{attribute}_delta": int(sign * focus_delta),
                    f"{other}_delta": int(sign * other_value),
                }
            )
        return rows

    def explain_saved_pair_deltas(
        self,
        comparisons: pd.DataFrame,
        pairs: pd.DataFrame,
        set_name: str,
        score_specs: dict[str, dict[str, str]] | None = None,
    ) -> pd.DataFrame:
        """Attach chosen−rejected rating deltas to pairs already stored in a jsonl.

        Matches ``(item_id, chosen, rejected)``. Does not write a new pair build.
        The pair jsonl has no annotator id, so identical summary text can match
        more than one rating; ``n_ratings`` counts those distinct deltas.
        """
        view = delta_view_for_set(set_name, score_specs)
        attribute, other = view["attribute"], view["other"]
        columns = ["item_id", f"{attribute}_delta", f"{other}_delta", "n_ratings"]
        if not attribute or pairs is None or pairs.empty:
            return pd.DataFrame(columns=columns)
        specs = normalize_score_specs(score_specs)
        frame, wins = self._frame_and_wins(comparisons, set_name, specs)
        directed = self._directed_deltas(frame, wins, attribute, other)
        pools: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
        for row in directed:
            key = (row["item_id"], row["chosen"], row["rejected"])
            pools.setdefault(key, []).append(
                (int(row[f"{attribute}_delta"]), int(row[f"{other}_delta"]))
            )
        wanted: dict[tuple[str, str, str], int] = {}
        for record in pairs.itertuples(index=False):
            key = (str(record.item_id), str(record.chosen), str(record.rejected))
            wanted[key] = wanted.get(key, 0) + 1
        # Same text, several ratings, and the file kept fewer rows than that:
        # the jsonl has no annotator id, so the popped delta is one of the matches.
        ambiguous = {
            key
            for key, count in wanted.items()
            if key in pools
            and len(set(pools[key])) > 1
            and len(pools[key]) != count
        }
        distinct_count = {key: len(set(values)) for key, values in pools.items()}
        out: list[dict[str, Any]] = []
        for record in pairs.itertuples(index=False):
            key = (str(record.item_id), str(record.chosen), str(record.rejected))
            pool = pools.get(key)
            if not pool:
                out.append(
                    {
                        "item_id": str(record.item_id),
                        f"{attribute}_delta": None,
                        f"{other}_delta": None,
                        "n_ratings": 0,
                    }
                )
                continue
            focus_delta, other_value = pool.pop()
            out.append(
                {
                    "item_id": str(record.item_id),
                    f"{attribute}_delta": focus_delta,
                    f"{other}_delta": other_value,
                    "n_ratings": distinct_count[key] if key in ambiguous else 1,
                }
            )
        return pd.DataFrame(out)

    def _one_pair_per_article(
        self,
        pairs_by_set: dict[str, pd.DataFrame],
        *,
        seed: int,
        set_names: tuple[str, ...] | None = None,
    ) -> dict[str, pd.DataFrame]:
        names = tuple(
            name
            for name in (set_names if set_names is not None else self.MATCHED_SETS)
            if name in pairs_by_set
        )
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
            by_article = {  # noqa: C416 — pandas GroupBy iteration needs the explicit mapping here.
                item_id: group for item_id, group in pairs.groupby("item_id", sort=False)
            }
            rng = np.random.default_rng((seed, set_index))
            kept = [
                by_article[item_id].iloc[int(rng.integers(0, len(by_article[item_id])))]
                for item_id in shared_ids
            ]
            capped[name] = pd.DataFrame(kept).reset_index(drop=True)
        return capped


_preference_pairs = _PreferencePairs()
PreferencePairs = _PreferencePairs


def build_train_preference_pairs(
    news_root: Path,
    *,
    set_names: tuple[str, ...] | list[str] | None = None,
    write_all_data: bool = False,
    size_match_seeds: list[int] | tuple[int, ...] | None = None,
    write_full: bool = True,
    score_specs: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Build DPO preference JSONL files from the frozen training IDs."""
    return _preference_pairs.build_train_preference_pairs(
        news_root,
        set_names=set_names,
        write_all_data=bool(write_all_data),
        size_match_seeds=size_match_seeds,
        write_full=bool(write_full),
        score_specs=score_specs,
    )


def explain_saved_pair_folder(
    dataset_path: Path,
    folder: Path,
    set_names: list[str] | tuple[str, ...],
    *,
    score_specs: dict[str, dict[str, str]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Attach chosen-minus-rejected annotation deltas to saved pair files."""
    specs = normalize_score_specs(score_specs)
    # Pair files already store repaired summaries; only repair summaries here.
    annotations = _load_annotation_table(Path(dataset_path), repair_columns=("summary",))
    comparisons = _preference_pairs._comparisons_from_annotations(
        annotations, delta_columns(specs)
    )
    explained: dict[str, pd.DataFrame] = {}
    for name in set_names:
        path = Path(folder) / f"{name}.jsonl"
        if path.is_file():
            pairs = pd.read_json(path, lines=True)
            explained[name] = _preference_pairs.explain_saved_pair_deltas(
                comparisons, pairs, name, specs
            )
    return explained
