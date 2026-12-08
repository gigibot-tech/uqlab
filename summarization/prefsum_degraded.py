"""Degraded preference pairs: a good summary against a damaged copy of itself.

The size match keeps only train articles that have a faithfulness, a coverage and
a joint pair. The other train articles get one degraded pair per component here,
with no new human judgment:

- chosen   is the preferred summary rated at least 4 on both coverage (d6) and
           faithfulness (d7). Highest ratings first, then the longest.
- rejected is that same summary with one component damaged.

  coverage      drop the last sentence
  faithfulness  add 1 to the first number with two or more digits; without one,
                append a sentence the article does not support
  joint         both

This is the only implementation. The PrefSum app (``write_degraded_fill``) and the thesis
repo (``features/degraded.py``, a shim) both use it. It needs only pandas.

Known properties of the result (see annotated-news-summaries/notebooks/02_pipeline.ipynb §3):
the rejected summary is shorter in every coverage and joint pair, and about half
of the faithfulness pairs differ only by the fixed appended sentence.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

COVERAGE, FAITHFULNESS = "d6", "d7"
ARTICLE_CHARS_IN_PAIR_FILE = 1400
UNSUPPORTED_SENTENCE = " Dies steht so nicht im Artikel."

__all__ = [
    "COVERAGE",
    "FAITHFULNESS",
    "ARTICLE_CHARS_IN_PAIR_FILE",
    "UNSUPPORTED_SENTENCE",
    "DEGRADED_COMPONENTS",
    "drop_last_sentence",
    "change_one_number",
    "drop_sentence_and_change_number",
    "best_rated_summary",
    "build_degraded_pairs",
    "articles_to_fill",
    "write_degraded_pairs",
]

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_NUMBER = re.compile(r"\d{2,}")


def drop_last_sentence(summary: str) -> str | None:
    """Lower coverage. None when the summary has only one sentence."""
    sentences = [sentence.strip() for sentence in _SENTENCE_END.split(summary.strip()) if sentence.strip()]
    if len(sentences) < 2:
        return None
    return " ".join(sentences[:-1])


def change_one_number(summary: str) -> str:
    """Lower faithfulness: 2019 becomes 2020. Without a number, add an unsupported sentence."""
    number = _NUMBER.search(summary)
    if number is None:
        return summary.rstrip() + UNSUPPORTED_SENTENCE
    return summary[: number.start()] + str(int(number.group()) + 1) + summary[number.end() :]


def drop_sentence_and_change_number(summary: str) -> str:
    return change_one_number(drop_last_sentence(summary))


DEGRADED_COMPONENTS = {
    "faithfulness": change_one_number,
    "coverage": drop_last_sentence,
    "joint": drop_sentence_and_change_number,
}


def best_rated_summary(annotation_rows: pd.DataFrame) -> pd.Series | None:
    """The preferred summary rated 4 or 5 on both scales, or None."""
    good = annotation_rows[
        (annotation_rows[COVERAGE] >= 4) & (annotation_rows[FAITHFULNESS] >= 4) & (annotation_rows["preferred"] == 1)
    ]
    if good.empty:
        return None
    good = good.assign(rating=good[COVERAGE] + good[FAITHFULNESS], length=good["summary"].str.len())
    return good.sort_values(["rating", "length"], ascending=False).iloc[0]


def build_degraded_pairs(
    annotations: pd.DataFrame, article_ids: set[str]
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """One degraded pair per article and component, and the number of skipped articles."""
    rows: dict[str, list[dict]] = {component: [] for component in DEGRADED_COMPONENTS}
    skipped = {"no summary rated 4+ on both": 0, "summary has one sentence": 0}

    wanted = annotations[annotations["item_id"].astype(str).isin(article_ids)]
    for article_id, annotation_rows in wanted.groupby("item_id", sort=False):
        best = best_rated_summary(annotation_rows)
        if best is None:
            skipped["no summary rated 4+ on both"] += 1
            continue
        if drop_last_sentence(best["summary"]) is None:
            skipped["summary has one sentence"] += 1
            continue
        for component, damage in DEGRADED_COMPONENTS.items():
            rows[component].append(
                {
                    "item_id": str(article_id),
                    "optimizer": "dpo",
                    "article": best["article"][:ARTICLE_CHARS_IN_PAIR_FILE],
                    "chosen": best["summary"],
                    "chosen_model": best["model"],
                    "source": "degraded",
                    "rejected": damage(best["summary"]),
                    "rejected_model": f"degraded_{component}",
                }
            )
    return {component: pd.DataFrame(component_rows) for component, component_rows in rows.items()}, skipped


def articles_to_fill(split_path: Path, size_matched_dir: Path) -> set[str]:
    """Train articles that the size-matched pair files do not contain."""
    train = set(json.loads(split_path.read_text(encoding="utf-8"))["train"])
    matched: set[str] = set()
    for path in size_matched_dir.glob("*.jsonl"):
        with path.open(encoding="utf-8") as lines:
            matched |= {str(json.loads(line)["item_id"]) for line in lines if line.strip()}
    return train - matched


def write_degraded_pairs(pairs: dict[str, pd.DataFrame], out_dir: Path, provenance: dict) -> dict[str, Path]:
    """One jsonl per component plus SPLIT_PROVENANCE.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for component, frame in pairs.items():
        path = out_dir / f"{component}.jsonl"
        with path.open("w", encoding="utf-8") as out:
            for row in frame.to_dict("records"):
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        written[component] = path
    (out_dir / "SPLIT_PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return written
