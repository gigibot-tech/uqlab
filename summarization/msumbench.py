"""Download and overview MSumBench scored summaries (evaluation only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from uqlab.data.text_registry import get_text_dataset_spec, resolve_text_data_root
from uqlab.runtime_paths import repository_root

SOURCE = "https://raw.githubusercontent.com/DISL-Lab/MSumBench/main/dataset"

FILES = {
    "en": "msumbench_en_v2.jsonl",
    "zh": "msumbench_zh_v2.jsonl",
}


def _download(url: str, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = Request(url, headers={"User-Agent": "uqlab-streamlit-msumbench"})
    with urlopen(request, timeout=180) as response:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
    temporary.replace(destination)


class MSumBenchCorpus:
    """English and Chinese MSumBench jsonl files under ``data/msumbench/``."""

    def __init__(self, root: Path | None = None) -> None:
        project = repository_root()
        self.root = root or resolve_text_data_root("msumbench", project_root=project)
        self.spec = get_text_dataset_spec("msumbench")

    def path(self, language: str) -> Path:
        if language not in FILES:
            raise KeyError(f"Unknown language {language!r}. Use one of {tuple(FILES)}.")
        return self.root / FILES[language]

    def ensure(self, language: str | None = None) -> dict[str, Path]:
        names = (language,) if language else tuple(FILES)
        saved: dict[str, Path] = {}
        for item in names:
            destination = self.path(item)
            if not destination.exists() or destination.stat().st_size == 0:
                url = f"{SOURCE}/{FILES[item]}"
                print(f"downloading {FILES[item]} ...", flush=True)
                _download(url, destination)
            saved[item] = destination
        return saved

    def overview(self, language: str = "en", max_rows: int | None = None) -> dict[str, Any]:
        path = self.ensure(language)[language]
        domains: dict[str, int] = {}
        models: dict[str, int] = {}
        faithfulness: list[float] = []
        completeness: list[float] = []
        conciseness: list[float] = []
        rows = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                if max_rows is not None and rows >= max_rows:
                    break
                record = json.loads(line)
                rows += 1
                domain = str(record.get("domain", "unknown"))
                model = str(record.get("summary_model", "unknown"))
                domains[domain] = domains.get(domain, 0) + 1
                models[model] = models.get(model, 0) + 1
                if record.get("fv_faithfulness") is not None:
                    faithfulness.append(float(record["fv_faithfulness"]))
                if record.get("ka_completeness") is not None:
                    completeness.append(float(record["ka_completeness"]))
                if record.get("ka_conciseness") is not None:
                    conciseness.append(float(record["ka_conciseness"]))

        def _mean(values: list[float]) -> float | None:
            return round(sum(values) / len(values), 4) if values else None

        return {
            "dataset": "msumbench",
            "language": language,
            "path": str(path),
            "rows": rows,
            "domains": dict(sorted(domains.items(), key=lambda item: (-item[1], item[0]))),
            "summarizers": len(models),
            "top_summarizers": dict(
                sorted(models.items(), key=lambda item: (-item[1], item[0]))[:8]
            ),
            "mean_fv_faithfulness": _mean(faithfulness),
            "mean_ka_completeness": _mean(completeness),
            "mean_ka_conciseness": _mean(conciseness),
            "kind": self.spec.kind,
        }
