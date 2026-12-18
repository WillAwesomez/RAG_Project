# University Policy QA — Retrieval-Augmented Generation Prototype

A research prototype that answers UMBC university-policy questions with citations, comparing three configurations on a curated benchmark:

1. **standalone** — a bare LLM with no retrieval (parametric-knowledge baseline)
2. **bm25** — lexical (keyword) retrieval + LLM
3. **dense** — semantic (embedding) retrieval + LLM

The goal is to answer three research questions:

- **RQ1.** Does retrieval improve factual correctness and source grounding vs. a bare LLM?
- **RQ2.** How do BM25 (lexical) and dense (semantic) retrieval differ at finding supporting passages?
- **RQ3.** How well do the systems separate temporally-valid from outdated evidence, and what error types occur?

> **Note:** This is a research prototype, **not** an official academic-advising service. It may produce wrong or outdated advice.

---


## Results at a glance

We evaluated three configurations on a 40-question benchmark using 30 collected UMBC policy documents and the `deepseek-flash` language model. All 120 generated responses received an initial human review, followed by a targeted secondary audit of 23 responses.

The following results incorporate the final human-reviewed judgments:

| Config | Correctness | Citation-ID support* | Appropriate abstention | Recall@5 |
|---|---|---|---|---|
| standalone | 0.325 | — | 0.625 | — |
| bm25 | **0.950** | 1.000 | 0.950 | **0.882** |
| dense | **0.900** | 0.975 | 0.925 | **0.794** |

*Citation-ID support is a heuristic that checks cited passage identifiers. It does not establish whether every factual claim is fully supported.

- **RQ1:** Both RAG configurations achieved substantially higher correctness than the standalone baseline on this benchmark. However, prompt differences mean the full improvement cannot be attributed solely to retrieval.
- **RQ2:** BM25 performed better on historical schedule questions requiring exact semester and year matching, while dense retrieval showed an advantage on certain paraphrased questions.
- **RQ3:** Representative temporal failures involved dense retrieval missing the appropriate academic-year passages, followed by model abstention. These cases were retrieval failures, not confidently generated outdated answers.

The final evaluation files are available at `data/outputs/eval/CMSC671_Final_Human_Reviewed_Evaluation.csv` and `.xlsx`. The archived model predictions were preserved during the secondary audit.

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
    └── eval/           # original reviews/evals + final audited CSV/XLSX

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

The LLM provider is **DeepSeek** (an OpenAI-compatible chat API).

Create a `.env` file in the project root containing your DeepSeek API key:

```text
DEEPSEEK_API_KEY=your_api_key_here
```

The model and base URL are configured in `unipolicy_rag/config.py` (`deepseek_model` defaults to `deepseek-flash`; `deepseek_base_url` defaults to `https://api.deepseek.com`).

Do not commit your `.env` file or API credentials to version control.

If no API key is provided, `build_llm()` falls back to a deterministic `MockLLMClient` for pipeline testing. Mock outputs should not be used to reproduce the reported evaluation results.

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
> **Important:** The archived `evals.jsonl` contains the original evaluation labels and does not incorporate the targeted secondary audit. Running this command with the supplied JSONL may therefore produce different scores from the final report. To reproduce the published results, use `CMSC671_Final_Human_Reviewed_Evaluation.csv` and its `final_correct` and `abstention_appropriate` columns, or convert those audited values into the comparison utility's expected JSONL schema.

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

All three configurations use the same language model (`deepseek-flash`) and generation settings (temperature 0; maximum 512 output tokens).

The two RAG configurations share the same 102 indexed passages, retrieval depth (`top_k=5`), and prompting instructions. They differ in how passages are ranked: BM25 uses lexical matching, while dense retrieval uses semantic embeddings.

The standalone configuration receives no retrieved passages and follows a more general prompt that encourages acknowledging uncertainty.

Therefore, the BM25-versus-dense comparison primarily tests differences in retrieval strategy, while the standalone-versus-RAG comparison also includes differences in available evidence and prompting instructions. The latter does not isolate retrieval as the only experimental variable.

## Key implementation notes

- **Provider-agnostic LLM layer** — everything talks to the model through `LLMClient` (`unipolicy_rag/llm/base.py`). The DeepSeek client reuses the `openai` SDK with a custom `base_url`, so swapping to OpenAI/Claude/local means writing one new subclass.
- **Lazy imports** — `torch`, `sentence-transformers`, and `ragas` are imported lazily so the core pipeline runs without them.
- **Abstention + citations** — Post-processing regexes identify refusals and extract valid bracketed passage identifiers. These heuristic checks may miss certain refusals or fail to determine whether the cited text genuinely supports a generated claim, so the final evaluation incorporates human review.
- **Chunking** — `RecursiveCharacterTextSplitter` with `chunk_size=1200`, `chunk_overlap=100` (characters). The size was chosen so tabular refund schedules stay in one coherent chunk.
- **Temporal traps (RQ3)** — historical versions of the drop/withdraw schedule pages are indexed alongside current ones; each passage's title ("Fall 2023 Drop/Withdrawal Schedule") is prepended so the year stays retrievable.

---

## Known limitations

- **Small benchmark** (40 questions) → suggestive, not statistically strong.
- **Single model** (`deepseek-flash`) → conclusions may not transfer to other LLMs.
- **Heuristic abstention/citation parsing** → human review is authoritative.
- **HTML/text corpus only** → PDF policies are largely avoided.
- **Limited secondary review** → All 120 responses received an initial human review, but only 23 targeted cases underwent a secondary audit. Independent inter-rater agreement was not measured.
- **Abstention classification** → Two empty standalone responses were classified as non-abstentions by the recorded measure, illustrating that answer-versus-abstention accuracy does not necessarily reflect successful answer generation.
