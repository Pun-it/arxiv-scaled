# arxiv-scaled

`arxiv-scaled` fetches arXiv papers each day, classifies them, and indexes them on your computer.
It then finds papers, answers questions with cited quotes, and maps how papers cite each other.

It needs no API key and no server. An LLM is optional, and a small local one is supported.

## Quick start

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Pun-it/arxiv-scaled && cd arxiv-scaled
uv sync --all-extras
uv run arxiv-scaled ingest --text "retrieval augmented generation" --category cs.CL --max 30 --abstract-only
uv run arxiv-scaled ask "How can retrieval help small language models?"
```

The first run downloads an embedding model (BAAI/bge-small-en-v1.5).

This is real output with no LLM. The program selects sentences and cites them. It is shortened here:

```text
Retrieval-augmented generation (RAG) is a widely used approach for grounding large
language models (LLMs) in external knowledge [5].

[5] Agentic AutoRAG: RAG Pipeline Optimization through Reasoning-Driven Agents (2610.08452)
    https://arxiv.org/abs/2610.08452v1

Supported claims: 100%
```

"Supported claims" compares words and numbers with the quote. It cannot detect a wrong relation.

## Features

| Feature | Command |
|---|---|
| Fetch, classify, and index papers. Run it each day | `ingest`, `daily`, `schedule` |
| Hybrid search with filters such as `cat:cs.LG after:2026-01-01 min_citations:50` | `search --explain` |
| Answers with citations, and conversations | `ask`, `chat`, `threads` |
| Compare papers, summarize one, or write a cited report | `compare`, `summarize`, `research` |
| Citation counts, references, and citing papers from OpenAlex | `cite sync`, `cite counts`, `cite refs` |
| Citations between fields, bridge papers, and missing papers | `cite matrix`, `cite bridges`, `cite missing` |
| The sentences in which paper A cites paper B | `cite why` |
| Interactive citation map in one HTML file, with JSON, GraphML, and CSV | `cite map` |
| Digests, trends, and saved watches | `digest`, `trends`, `watch` |
| BibTeX, RIS, and CSL-JSON | `export` |
| Search over retrieval pipelines on your own development questions | `compose` |
| Small-model layer: probe, calibration, and procedures | `model`, `procedure` |
| HTTP API, web page, and MCP server | `serve`, `ui`, `mcp` |
| Index checks, snapshots, failed papers, and setup checks | `index`, `dead-letter`, `doctor` |

Run `uv run arxiv-scaled <command> --help` for the options.

## How it works

```mermaid
flowchart LR
    A[arXiv API] --> B[Parse and chunk] --> C[Classify] --> D[(Vectors and BM25)]
    O[OpenAlex] --> G[(Citation graph)]
    Q[Question] --> R[Retrieve] --> E[Grade] --> W[Answer] --> V[Check citations]
    D --> R
    G --> R
    E -->|not enough| R
```

Each part is a port with a named implementation in a registry. You change a part in settings, not in
code. For example, the vector store is SQLite, Qdrant, or Pinecone.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Retrieval stages

You can combine these stages in one pipeline: `hybrid`, `graph` (PageRank over terms, with no LLM at
index time), `citation`, `tree` (RAPTOR style), `sections`, `contextual`, `late` (ColBERT), `splade`,
`compress`, `corrective`, and `tools`.

### Small-model layer

A study reports that models of 7B or smaller often ignore the passage that holds the answer, and that
added context can destroy answers that they knew ([2603.11513](https://arxiv.org/abs/2603.11513)).
So the program does the thinking and gives the model small tasks:

- The model reads one passage for each call and copies a quote. The program checks that the quote is
  real ([2606.25191](https://arxiv.org/abs/2606.25191)).
- The program splits a question into single facts ([2603.14045](https://arxiv.org/abs/2603.14045)).
- A separate scorer selects the answer. The model does not judge itself
  ([2605.02915](https://arxiv.org/abs/2605.02915)).
- A gate keeps a correct answer that the model already had.

```bash
ollama pull qwen3.5:0.8b
ARXIV_SCALED_LLM__PROVIDER=ollama ARXIV_SCALED_LLM__MODEL=qwen3.5:0.8b \
  uv run arxiv-scaled ask "How can retrieval help small language models?" --boost on
```

**This layer is not benchmarked.** It answered six easy questions correctly with qwen3.5:0.8b, which
shows only that it runs. `eval small-model` compares it with plain RAG.

## Results

### Retrieval: BEIR SciFact, 300 test queries, 5183 documents

| Method | nDCG@10 (95% interval) | Recall@10 | Median time |
|---|---|---|---|
| BM25 | 0.681 (0.635 to 0.725) | 0.803 | 19 ms |
| Dense, bge-small | 0.713 (0.669 to 0.756) | 0.836 | 193 ms |
| Hybrid (default) | 0.730 (0.686 to 0.770) | 0.863 | 209 ms |
| Hybrid and MMR | 0.722 (0.677 to 0.763) | 0.851 | 212 ms |
| Hybrid and cross-encoder | 0.694 (0.649 to 0.738) | 0.824 | 787 ms |
| Hybrid and late interaction | **0.756** (0.713 to 0.795) | 0.864 | 1350 ms |

- Late interaction gains 0.026 over hybrid (0.004 to 0.048), but it is about six times slower.
- The cross-encoder and MMR made results worse here, so both are off by default.
- Times are from a laptop with an RTX 3050 GPU.

### Classification: 8 arXiv groups, trained on early 2025, tested on 600 papers from June 2026

| Method | Macro-F1 (95% interval) | Calibration error |
|---|---|---|
| TF-IDF baseline | 0.781 (0.748 to 0.811) | 0.244 |
| Transformer embeddings with a linear head | **0.798** (0.766 to 0.831) | **0.025** |
| Zero-shot transformer | 0.510 (0.474 to 0.543) | not measured |

The F1 intervals of the first two methods overlap, so this test does not show a clear winner. The
linear head gives much better confidence values. Zero-shot needs no training but is much weaker.

The raw results are in [benchmarks/results](benchmarks/results). Run them again with
`uv run arxiv-scaled eval --help`.

## Design decisions

- **SQLite and exact vector search first.** Setup is simple and results are exact. A large library
  needs Qdrant.
- **Rank fusion, not score fusion.** BM25 and cosine scores have different scales.
- **Unproven boosts are off.** Class-aware ranking and citation-count ranking work, but no benchmark
  supports them yet.
- **Model output is never evidence.** Old answers and procedures do not enter the index.
- **Paper text is untrusted.** Prompts mark it as data, and the output is checked.

## Configuration

Copy [.env.example](.env.example) to `.env`. Common settings:

| Setting | Use |
|---|---|
| `ARXIV_SCALED_INGEST__CATEGORIES='["cs.LG"]'` | Categories for the daily run |
| `ARXIV_SCALED_LLM__PROVIDER` | `none`, `openai`, `anthropic`, `groq`, `gemini`, `openrouter`, or `ollama` |
| `ARXIV_SCALED_RETRIEVAL__RETRIEVER=pipeline` | Use the stages in the next setting |
| `ARXIV_SCALED_STRATEGIES__PIPELINE='["hybrid","late"]'` | The best pipeline in the SciFact test |
| `ARXIV_SCALED_VECTOR__BACKEND` | `sqlite`, `qdrant`, or `pinecone` |
| `ARXIV_SCALED_API__TOKEN` | Necessary when the API is open to a network |

## Limits

- Not run: Docker, the Pinecone cloud, a Qdrant server, and paid LLM providers. Their adapters have
  tests with fakes or with Qdrant in-process mode.
- Not benchmarked: the small-model layer, class-aware ranking, citation ranking, and the other
  retrieval stages.
- The purpose label of a citation (background, method, and so on) is a hint. It was correct in 19 of
  28 cases in a small hand check.
- OpenAlex has no references for some recent papers, so the map can have gaps.
- Term extraction and question rules are for English.

## Development

```bash
uv run pytest
uv run ruff check .
uv run mypy
```

## License

[MIT](LICENSE). SciFact is CC BY-NC 4.0. The benchmark downloads it, and this repository does not
contain it. Paper metadata and citation data come from arXiv and OpenAlex.
