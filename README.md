# University Policy QA — Retrieval-Augmented Generation Prototype

A research prototype that answers UMBC university-policy questions with citations, comparing three configurations on a curated benchmark:

1. **standalone** — a bare LLM with no retrieval (parametric-knowledge baseline)
2. **bm25** — lexical (keyword) retrieval + LLM
3. **dense** — semantic (embedding) retrieval + LLM

The goal is to answer three research questions (from `proposal.md`):

- **RQ1.** Does retrieval improve factual correctness and source grounding vs. a bare LLM?
- **RQ2.** How do BM25 (lexical) and dense (semantic) retrieval differ at finding supporting passages?
- **RQ3.** How well do the systems separate temporally-valid from outdated evidence, and what error types occur?

> **Note:** This is a research prototype, **not** an official academic-advising service. It may produce wrong or outdated advice.

---

## Results at a glance

Measured on a 40-question benchmark over 30 UMBC policy pages (18 current + 12 historical), using `deepseek-flash`:

| Config | Correctness | Citation support | Abstention acc. | Recall@5 |
|---|---|---|---|---|
| standalone | 0.375 | — | 0.775 | — |
| bm25 | **0.950** | 1.000 | 0.925 | **0.882** |
| dense | **0.900** | 0.975 | 0.925 | **0.794** |

- **RQ1** — RAG beats the bare LLM decisively (0.375 → 0.90/0.95) and adds citable grounding.
- **RQ2** — on this small, terminology-heavy corpus, BM25 edges out dense retrieval, driven by exact date/year matching on temporal questions (see `QNA.md` §5 for the nuance).
- **RQ3** — the error taxonomy distinguishes `temporal` errors (dense retrieving wrong-year pages) from `unsupported_factual` errors (standalone hallucinating facts).

These are first-pass human-review numbers; the proposal requires dual-researcher review, so treat them as provisional pending a second scorer.

---

## Repository layout

```
unipolicy_rag/          # the Python package
├── config.py           # Settings (pydantic) + load/save
├── models.py           # SourceDocument, Passage, Question, Answer, EvalResult, ...
├── llm/                # LLMClient interface + DeepSeek client + build_llm factory
├── ingestion/          # collector (web→raw) → loader (raw→Documents) → chunker (→Passages)
├── retrieval/          # base → bm25 → dense
├── generation/         # prompts + generator (citations, abstention)
├── benchmark/          # questions.py (load/validate the curated set)
├── evaluation/         # metrics, judge (human review), ragas_eval (optional)
└── experiments/        # runner (3 configs) + compare (summary table)

data/
├── urls.json           # the 30 source pages (doc_id, url, title, academic year)
├── manifest.csv        # provenance per source version
├── raw/                # collected page text
├── processed/          # passages.jsonl (shared chunks)
├── benchmark/          # questions.jsonl (40 curated questions)
└── outputs/
    ├── predictions/    # per-config answers (standalone/bm25/dense).jsonl
    ├── retrieval/      # per-config retrieved passages
    └── eval/           # reviews.csv (human) + evals.jsonl (typed scores)

tests/                  # pytest: chunker, bm25, dense, metrics

```

---

## Setup

### 1. Create the environment

The project was developed in a conda env named `cmsc671-project` (Python 3.12).

```bash
conda create -n cmsc671-project python=3.12
conda activate cmsc671-project
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

> `requirements.txt` is a full `pip freeze` of the environment. The core pipeline only needs a small subset (`requests`, `beautifulsoup4`, `lxml`, `pandas`, `pydantic`, `langchain-text-splitters`, `langchain-community`, `rank-bm25`, `numpy`, `openai`, `python-dotenv`). Heavy ML deps (`torch`, `sentence-transformers`, `ragas`, `datasets`) are imported lazily and are only required for the dense retriever and optional RAGAS evaluation.

### 3. Configure the LLM

The LLM provider is **DeepSeek** (an OpenAI-compatible chat API). Copy the example env file and add your key:

```bash
cp .env.example .env
# edit .env and set DEEPSEEK_API_KEY=sk-...
```

The model and base URL live in `unipolicy_rag/config.py` (`deepseek_model` defaults to `deepseek-flash`; `deepseek_base_url` defaults to `https://api.deepseek.com`).

If no key is present, `build_llm()` falls back to a deterministic `MockLLMClient` so the pipeline still runs end-to-end for plumbing tests.

---

## Usage

All entry points are run with `python -m`, from the project root.

### Run the experiment (all 3 configs × all questions)

```bash
python -m unipolicy_rag.experiments.runner
```

This reads `data/processed/passages.jsonl` + `data/benchmark/questions.jsonl`, generates 120 answers, and writes:

- `data/outputs/predictions/{standalone,bm25,dense}.jsonl`
- `data/outputs/retrieval/{bm25,dense}.jsonl` (for Recall@k / RAGAS)

### Human review (primary evaluation)

```bash
python -m unipolicy_rag.evaluation.judge \
  --questions data/benchmark/questions.jsonl \
  --answers data/outputs/predictions \
  --out data/outputs/eval/reviews.csv --interactive
```

The review harness is **resumable**: it saves after every row, skips completed rows on restart, and continues from the first unanswered row. Add `--fresh` to start over.

### Produce the comparison table

```bash
python -m unipolicy_rag.experiments.compare \
  --answers data/outputs/predictions \
  --evals data/outputs/eval/evals.jsonl
```

### Optional automated evaluation (RAGAS)

```bash
python -m unipolicy_rag.evaluation.ragas_eval
```

Requires the heavy `ragas`/`datasets` deps and a real LLM-as-judge; best-effort and not yet verified against the installed `ragas 0.4.4` API.

### Run tests

```bash
python -m pytest -q
```

---

## How the three configurations stay controlled

All three configs share the **same model, same prompts, same decoding settings, same `top_k`, and the same passages**; only the retrieval step differs. `standalone` gets the question only; `bm25` and `dense` get the question + the top-5 retrieved passages (rendered as `[passage_id] text`). Both retrievers index the identical `list[Passage]`, so any difference in correctness/citations is attributable to retrieval.

See `flow.md` for the full stage-by-stage pipeline.

## Key implementation notes

- **Provider-agnostic LLM layer** — everything talks to the model through `LLMClient` (`unipolicy_rag/llm/base.py`). The DeepSeek client reuses the `openai` SDK with a custom `base_url`, so swapping to OpenAI/Claude/local means writing one new subclass.
- **Lazy imports** — `torch`, `sentence-transformers`, and `ragas` are imported lazily so the core pipeline runs without them.
- **Abstention + citations** — post-processing regexes detect refusals and extract bracketed `[passage_id]` citations; a known limitation (see `QNA.md` §8 and `better.md`).
- **Chunking** — `RecursiveCharacterTextSplitter` with `chunk_size=1200`, `chunk_overlap=100` (characters). The size was chosen so tabular refund schedules stay in one coherent chunk (see `records.md`).
- **Temporal traps (RQ3)** — historical versions of the drop/withdraw schedule pages are indexed alongside current ones; each passage's title ("Fall 2023 Drop/Withdrawal Schedule") is prepended so the year stays retrievable.

---

## Known limitations

- **Small benchmark** (40 questions) → suggestive, not statistically strong.
- **Single model** (`deepseek-flash`) → conclusions may not transfer to other LLMs.
- **Heuristic abstention/citation parsing** → human review is authoritative.
- **HTML/text corpus only** → PDF policies are largely avoided.
- **Single-reviewer scoring so far** → the proposal's dual-researcher review is still outstanding.
