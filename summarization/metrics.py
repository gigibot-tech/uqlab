"""Metrics PrefSum can show. Scoring stays in annotated-news-summaries.

Lexical scores are word overlap. LLM scores are the FeedSum judge, 1–5.
Add a row here and the select box picks it up.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    group: str
    aliases: tuple[str, ...] = ()


METRICS: tuple[Metric, ...] = (
    Metric("lexical_coverage", "Lexical coverage", "lexical", ("coverage",)),
    Metric("lexical_faithfulness", "Lexical faithfulness", "lexical", ("faithfulness_proxy",)),
    Metric("lexical_f_score", "Lexical F-score", "lexical", ("f_score",)),
    Metric("llm_coverage", "LLM coverage", "llm"),
    Metric("llm_faithfulness", "LLM faithfulness", "llm"),
    Metric("sentences", "Sentences", "length"),
    Metric("words", "Words", "length"),
)

# Same stopword list as annotated-news-summaries/features/metrics.py
_STOPWORDS = {
    "aber", "als", "also", "auf", "aus", "bei", "bis", "dass", "dem", "den", "der", "des",
    "die", "das", "doch", "ein", "eine", "einem", "einen", "einer", "für", "hat", "hier",
    "ich", "ihr", "ihre", "im", "in", "ist", "man", "mit", "nach", "nicht", "noch", "nur",
    "oder", "sich", "sie", "sind", "über", "und", "vom", "von", "vor", "war", "was", "wie",
    "wird", "wurde", "zum", "zur",
}


def metric_keys() -> list[str]:
    return [metric.key for metric in METRICS]


def metric_labels() -> dict[str, str]:
    return {metric.key: metric.label for metric in METRICS}


def alias_to_key() -> dict[str, str]:
    names = {metric.key: metric.key for metric in METRICS}
    for metric in METRICS:
        for alias in metric.aliases:
            names[alias] = metric.key
    return names


def content_words(text: str) -> set[str]:
    tokens = re.findall(r"[A-Za-zÄÖÜäöüß]{4,}", (text or "").lower())
    return {token for token in tokens if token not in _STOPWORDS}


def looks_complete(text: str) -> bool:
    """True when the text ends on sentence punctuation (stored text looks finished)."""
    stripped = (text or "").rstrip()
    if not stripped:
        return False
    if stripped.endswith(("</strong>", "<br/>", "<br>", "Keine Ausnahmen")):
        return False
    return stripped[-1] in ".!?\"" or stripped.endswith(".)")


# UTF-8 bytes mis-decoded as Latin-1/CP1252, then saved again as Unicode.
_MOJIBAKE_MARKERS = ("Ã", "Â", "â€", "ï»¿")
_MOJIBAKE_REPLACEMENTS = (
    ("Ã¤", "ä"),
    ("Ã¶", "ö"),
    ("Ã¼", "ü"),
    ("Ã„", "Ä"),
    ("Ã–", "Ö"),
    ("Ãœ", "Ü"),
    ("ÃŸ", "ß"),
    ("Ã©", "é"),
    ("Ã¨", "è"),
    ("Ã ", "à"),
    ("â€ž", "„"),
    ("â€œ", "“"),
    ("â€\x9d", "”"),
    ("â€˜", "‘"),
    ("â€™", "’"),
    ("â€“", "–"),
    ("â€”", "—"),
    ("â€¦", "…"),
    ("â€¢", "•"),
    ("Â§", "§"),
    ("Â ", " "),
    ("Â", ""),
)


def looks_mojibake(text: str) -> bool:
    return any(marker in (text or "") for marker in _MOJIBAKE_MARKERS)


def repair_display_text(text: str) -> str:
    """Fix common German mojibake for PrefSum display (annotations_clean has some)."""
    if not text or not looks_mojibake(text):
        return text or ""
    try:
        import ftfy

        return ftfy.fix_text(text)
    except Exception:
        pass
    for encoding in ("latin-1", "cp1252"):
        try:
            return text.encode(encoding).decode("utf-8")
        except UnicodeError:
            continue
    fixed = text
    for bad, good in _MOJIBAKE_REPLACEMENTS:
        fixed = fixed.replace(bad, good)
    return fixed


def lexical_breakdown(summary: str, article: str, metric_key: str) -> dict:
    """Shared / missing content words that build one lexical score.

    Content words = tokens ≥4 letters after German stopword drop (same as training metrics).
    """
    source = content_words(article)
    draft = content_words(summary)
    shared = sorted(draft & source)
    only_summary = sorted(draft - source)
    only_article = sorted(source - draft)
    n_shared, n_source, n_draft = len(shared), len(source), len(draft)
    coverage = (n_shared / n_source) if n_source else float("nan")
    faithfulness = (n_shared / n_draft) if n_draft else float("nan")
    if coverage == coverage and faithfulness == faithfulness and (coverage + faithfulness) > 0:
        f_score = 2.0 * coverage * faithfulness / (coverage + faithfulness)
    else:
        f_score = float("nan")

    base = {
        "n_shared": n_shared,
        "n_article": n_source,
        "n_summary": n_draft,
        "shared": shared,
        "missing": only_article,
        "extra": only_summary,
        "coverage": coverage,
        "faithfulness": faithfulness,
        "f_score": f_score,
    }
    if metric_key == "lexical_coverage":
        return {
            **base,
            "score": coverage,
            "formula": (
                f"lexical_coverage = |summary ∩ article| / |article| "
                f"= {n_shared} / {n_source} = {coverage:.3f}"
                if n_source
                else "lexical_coverage undefined (no article content words)"
            ),
        }
    if metric_key == "lexical_faithfulness":
        return {
            **base,
            "score": faithfulness,
            "formula": (
                f"lexical_faithfulness = |summary ∩ article| / |summary| "
                f"= {n_shared} / {n_draft} = {faithfulness:.3f}"
                if n_draft
                else "lexical_faithfulness undefined (no summary content words)"
            ),
        }
    if metric_key == "lexical_f_score":
        return {
            **base,
            "score": f_score,
            "formula": (
                f"lexical_f_score = 2·cov·faith / (cov+faith) "
                f"= 2·{coverage:.3f}·{faithfulness:.3f} / "
                f"({coverage:.3f}+{faithfulness:.3f}) = {f_score:.3f}"
                if coverage == coverage and faithfulness == faithfulness
                else "lexical_f_score undefined"
            ),
        }
    return {
        **base,
        "score": float("nan"),
        "formula": "No word-overlap breakdown for this metric.",
    }


def lexical_metric_keys() -> list[str]:
    return [metric.key for metric in METRICS if metric.group == "lexical"]
