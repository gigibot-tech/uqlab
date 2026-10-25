# PrefSum UI

Streamlit workflow for annotated-news DPO: split → train → continue → eval.

Entry: `streamlit_app_prefsum.py` (`make run-prefsum`, port **8502**).

## How to read the code

1. Open `streamlit_app_prefsum.py` — composition root only (`build_contracts` + `PrefSumPage`).
2. Open `contracts.py` — what each port can do (`PrefSumDataContract.article_split_info`, …).
3. Open `page.py` at **`PrefSumPage.render`** (bottom), then jump to the §0–§4 section classes.
4. Domain adapters: `annotated_pair_data` / `annotated_news_training` / `annotated_news_eval`.

### §0 data flow (what goes where)

```
annotated-news-summaries/data/{annotation}.jsonl     ← drop Konvens annotation here
        │  Streamlit §0 · **Apply & freeze split**
        ▼
outputs/dpo_splits/article_split.json                ← ArticleSplit = article ids only
        │                                              train ∪ val ∪ test (disjoint)
        │  if Rebuild checked ↓
        ▼
outputs/dpo_pairs/held_out/full/{set}.jsonl          ← pairs with item_id ∈ train  (§1 default)
outputs/dpo_pairs/held_out/size_matched/seed_k/      ← optional ⊂ of those train pairs
outputs/dpo_pairs/{set}.jsonl                        ← all_data = train∪val∪test (LEAK)

No val/ or test/ pair folders. Val/test ids are scored in §4, not trained as DPO jsonls.
```

**Drop-in folder:** `{annotated_news_root}/data/`

| Accepted | Required fields (first row is probed) |
|----------|----------------------------------------|
| `*.jsonl` Konvens annotation table | `item_id` **and** at least one of `article`, `preferred`, `d6`, `d7` |

Default: `data/annotations_clean.jsonl`. PrefSum **lists** every matching file in the §0 picker (`list_annotation_datasets`). Non-matching jsonl in `data/` (e.g. unrelated dumps) are **not** listed.

`contracts.data.article_split_info(root) -> ArticleSplit`. Pair files are `PreferencePairFile` paths on the same port.

## Where sections are embedded

Composition root builds contracts, then `PrefSumPage` owns every section:

```
streamlit_app_prefsum.main()
  └─ PrefSumContracts.create(root, data, training, evaluation)
  └─ PrefSumPage(contracts).render()
        ├─ DataPreprocessingSection.render(...)   # §0 → article_split.json
        ├─ TrainingSection.render(...)            # §1
        ├─ ContinueSection.render(...)            # §2
        ├─ CurrentRunsSection.render()            # §3
        └─ EvaluationSection.render(...)          # §4
```

| Section | Class | Defined in | Constructed |
|---------|--------|------------|-------------|
| §0 Data preprocessing | `DataPreprocessingSection` | `page.py` | `PrefSumPage.model_post_init` → `self.preprocessing` |
| §1 Train | `TrainingSection` | `page.py` | `self.training` |
| §2 Continue | `ContinueSection` | `page.py` | `self.continue_` |
| §3 Current runs | `CurrentRunsSection` | `page.py` | `self.current_runs` |
| §4 Eval & compare | `EvaluationSection` | `page.py` (+ `compare.py`) | `self.evaluation` |

`PrefSumPage.render()` calls them in order §0→§4. DI / `main` live only in `streamlit_app_prefsum.py` — not a second entry in `page.py`.

Re-exports: `prefsum/__init__.py`, `workflow/summarization_runs.py`, lazy `workflow/__init__.py`.

## DI

Ports live in `contracts.py`. Composition root (`streamlit_app_prefsum.build_contracts`) injects **separate modules**:

| Port | Protocol | Injected module |
|------|----------|-----------------|
| `contracts.data` | `PrefSumDataContract` | `annotated_pair_data` |
| `contracts.training` | `PrefSumTrainingContract` | `annotated_news_training` |
| `contracts.evaluation` | `PrefSumEvalContract` | `annotated_news_eval` |

Shared paths: `annotated_news_paths`. Facade `annotated_news` re-exports all three for older imports.

`PrefSumContracts.create(...)` checks required attrs (`_DATA_ATTRS`, …) then `model_construct`s. Sections call `self.contracts.data` / `.training` / `.evaluation` only.

**No** `load_runs_and_sources` helper — that was a useless tuple wrapper. `PrefSumPage.render` calls:

```python
runs = self.contracts.data.list_checkpoint_runs(news)
sources = self.contracts.data.list_pair_sources(news)
```

## Summarization adapter layout (`uqlab.summarization`)

| Module | Role |
|--------|------|
| `annotated_news_paths` | Root discovery, `dpo_*_root`, `CHECKPOINT_SET_NAMES` |
| `annotated_pair_data` | data port: `_ArticleSplit` / `ArticleSplit` (§0) + re-exports catalog |
| `annotated_pair_catalog` | pair/checkpoint catalogs, lineage, §1–§2 helpers |
| `annotated_news_eval` | Scores, means, inventory, LLM explain (~eval port) |
| `annotated_news_training` | Train / continue / download (~training port) |
| `annotated_news` | Thin re-export facade (compat) |

## §0 Apply & freeze — call chain

Button **Apply & freeze split** in `DataPreprocessingSection` →

1. `contracts.data.apply_article_split(...)` (`annotated_pair_data._article_split`)
2. Writes `{news_root}/outputs/dpo_splits/article_split.json` (in-process; no news `features/`)
4. Optional rebuild → `{news_root}/outputs/dpo_pairs/…`

Preview / list: same module. News `features/preprocessing.py` remains for notebooks only.
Train / eval still use the news `.venv`.

## Package layout

| File | Role |
|------|------|
| `contracts.py` | `PrefSumContracts` + data/training/eval Protocols |
| `page.py` | UI sections §0–§4 + `PrefSumPage` |
| `helpers.py` | Tables, leak banners, job progress, inventory |
| `compare.py` | §4 pair / two-checkpoint panel |
| `__init__.py` | Public exports |

## Domain roots (outside this package)

- News project: `ai/research/annotated-news-summaries/`
- Pair / split / DPO logic: `…/features/{preprocessing,held_out,dpo_training,dpo_eval}.py`
- Broader registry notes: `docs/features/text-summarization-registry.md`, `docs/features/experiment-facets.md`
