"""Metrics PrefSum can show. Scoring stays in annotated-news-summaries.

Lexical scores are word-overlap heuristics.
``non_h_*`` scores are BERTScore (library) — P≈faithfulness, R≈coverage.
LLM scores are the FeedSum judge, 1–5.
Add a row here and the select box picks it up.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    group: str
    aliases: tuple[str, ...] = ()


# Multilingual BERT — German news; override with NON_H_BERT_MODEL env if needed.
NON_H_BERT_MODEL = "bert-base-multilingual-cased"

METRICS: tuple[Metric, ...] = (
    # Bake-off primary metrics first (BERT / LLM), then heuristic lexical.
    Metric(
        "non_h_coverage",
        "Coverage (BERTScore R)",
        "non_h",
        ("bertscore_recall",),
    ),
    Metric(
        "non_h_faithfulness",
        "Faithfulness (BERTScore P)",
        "non_h",
        ("bertscore_precision",),
    ),
    Metric(
        "non_h_f_score",
        "F-score (BERTScore F1)",
        "non_h",
        ("bertscore_f1",),
    ),
    Metric("llm_coverage", "LLM coverage", "llm"),
    Metric("llm_faithfulness", "LLM faithfulness", "llm"),
    Metric("lexical_coverage", "Lexical coverage (heuristic)", "lexical", ("coverage",)),
    Metric(
        "lexical_faithfulness",
        "Lexical faithfulness (heuristic)",
        "lexical",
        ("faithfulness_proxy",),
    ),
    Metric("lexical_f_score", "Lexical F-score (heuristic)", "lexical", ("f_score",)),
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


def non_h_metric_keys() -> list[str]:
    return [metric.key for metric in METRICS if metric.group == "non_h"]


def bert_score_available() -> bool:
    try:
        import bert_score  # noqa: F401

        return True
    except ImportError:
        return False


_BERT_SCORERS: dict[str, Any] = {}


def _bert_scorer(model_type: str = NON_H_BERT_MODEL):
    """Reuse one BERTScorer per model (avoid reloading weights every pair)."""
    cached = _BERT_SCORERS.get(model_type)
    if cached is not None:
        return cached
    try:
        from bert_score import BERTScorer
    except ImportError as exc:
        raise ImportError(
            "non_h_* metrics need the bert-score package "
            "(pip/uv add bert-score)."
        ) from exc
    scorer = BERTScorer(
        model_type=model_type,
        lang="de",
        device="cpu",
        rescale_with_baseline=False,
    )
    _BERT_SCORERS[model_type] = scorer
    return scorer


def non_h_bert_scores_batch(
    summaries: list[str],
    articles: list[str],
    *,
    model_type: str = NON_H_BERT_MODEL,
    batch_size: int = 32,
) -> list[dict[str, float]]:
    """BERTScore for many pairs (one model load). Empty texts → NaNs."""
    if len(summaries) != len(articles):
        raise ValueError("summaries and articles must have the same length")
    empty = {
        "non_h_coverage": float("nan"),
        "non_h_faithfulness": float("nan"),
        "non_h_f_score": float("nan"),
    }
    if not summaries:
        return []
    out: list[dict[str, float]] = [dict(empty) for _ in summaries]
    keep_idx = [
        i
        for i, (s, a) in enumerate(zip(summaries, articles))
        if (s or "").strip() and (a or "").strip()
    ]
    if not keep_idx:
        return out
    cands = [(summaries[i] or "").strip() for i in keep_idx]
    refs = [(articles[i] or "").strip() for i in keep_idx]
    scorer = _bert_scorer(model_type)
    precision, recall, f1 = scorer.score(cands, refs, batch_size=batch_size)
    for j, i in enumerate(keep_idx):
        out[i] = {
            "non_h_coverage": float(recall[j].item()),
            "non_h_faithfulness": float(precision[j].item()),
            "non_h_f_score": float(f1[j].item()),
        }
    return out


def non_h_bert_scores(
    summary: str,
    article: str,
    *,
    model_type: str = NON_H_BERT_MODEL,
) -> dict[str, float]:
    """BERTScore for one (summary, article) pair.

    Library mapping (``bert_score``; cands=summary, refs=article):
      P → non_h_faithfulness (summary tokens supported by article)
      R → non_h_coverage (article tokens covered by summary)
      F1 → non_h_f_score
    """
    return non_h_bert_scores_batch([summary], [article], model_type=model_type)[0]


def non_h_breakdown(
    summary: str,
    article: str,
    metric_key: str,
    *,
    model_type: str = NON_H_BERT_MODEL,
    scores: dict[str, float] | None = None,
) -> dict[str, Any]:
    """PrefSum panel breakdown for ``non_h_*`` (no token lists — embedding match)."""
    try:
        values = scores if scores is not None else non_h_bert_scores(
            summary, article, model_type=model_type
        )
        err: str | None = None
    except ImportError as exc:
        values = {
            "non_h_coverage": float("nan"),
            "non_h_faithfulness": float("nan"),
            "non_h_f_score": float("nan"),
        }
        err = str(exc)

    coverage = values.get("non_h_coverage", float("nan"))
    faithfulness = values.get("non_h_faithfulness", float("nan"))
    f_score = values.get("non_h_f_score", float("nan"))
    score_map = {
        "non_h_coverage": coverage,
        "non_h_faithfulness": faithfulness,
        "non_h_f_score": f_score,
    }
    score = score_map.get(metric_key, float("nan"))

    if err:
        formula = err
    elif metric_key == "non_h_coverage":
        formula = (
            f"non_h_coverage = BERTScore recall ({model_type}) = {coverage:.3f}"
            if coverage == coverage
            else "non_h_coverage undefined (empty summary or article)"
        )
    elif metric_key == "non_h_faithfulness":
        formula = (
            f"non_h_faithfulness = BERTScore precision ({model_type}) = {faithfulness:.3f}"
            if faithfulness == faithfulness
            else "non_h_faithfulness undefined (empty summary or article)"
        )
    elif metric_key == "non_h_f_score":
        formula = (
            f"non_h_f_score = BERTScore F1 ({model_type}) = {f_score:.3f}"
            if f_score == f_score
            else "non_h_f_score undefined"
        )
    else:
        formula = "Not a non_h metric."

    return {
        "n_shared": None,
        "n_article": None,
        "n_summary": None,
        "shared": [],
        "missing": [],
        "extra": [],
        "coverage": coverage,
        "faithfulness": faithfulness,
        "f_score": f_score,
        "score": score,
        "formula": formula,
        "library": "bert_score",
        "model": model_type,
        "error": err,
    }
