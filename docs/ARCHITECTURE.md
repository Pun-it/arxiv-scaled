# Architecture

arxiv-scaled fetches new arXiv papers, classifies them, indexes them, and answers research questions
with cited sources. The default setup needs no API key and no server.

## Package map

All packages are in `src/arxiv_scaled/`.

| Package | Contents | May import |
|---|---|---|
| `core` | models, ports, errors, settings, registry, container, shared helpers | nothing |
| `ingest` | sources, PDF parsing, chunking, classification, pipeline, state, scheduler | `core` |
| `index` | embedders, vector stores, lexical index, fusion, rerank, retrieval | `core` |
| `llm` | providers, routing, cache, cost records | `core` |
| `agent` | answer generation, LangGraph workflow, citation checks, memory | `core`, `llm` |
| `strategies` | newer retrieval families, pipelines, research reports, composer | `core` |
| `citations` | citation store, analysis, in-text mapping, citation map, search filters | `core`, `index` |
| `research` | digests, trends, exports | `core` |
| `evaluation` | metrics, benchmarks, ablations | `core`, `boost` |
| `observability` | logs, metrics, traces | `core` |
| `interfaces` | CLI, HTTP API, Streamlit UI, MCP server | `core`, `research`, `evaluation`, `observability` |

`tests/core/test_dependency_direction.py` fails when an import breaks this table.
A package gets the objects of another package from the `Container`, through a port.

```mermaid
flowchart TD
    interfaces --> research
    interfaces --> evaluation
    interfaces --> observability
    interfaces --> core
    research --> core
    evaluation --> core
    evaluation --> boost
    observability --> core
    agent --> llm
    agent --> core
    llm --> core
    ingest --> core
    index --> core
    core -. "lazy load by name" .-> ingest
    core -. "lazy load by name" .-> index
    core -. "lazy load by name" .-> llm
    core -. "lazy load by name" .-> agent
    core -. "lazy load by name" .-> observability
```

## Execution model

All ports are synchronous. Streams are plain iterators. There is no `asyncio` in the contracts.
SQLite, fastembed, and pdfium are synchronous, and arXiv allows one request at a time.
FastAPI runs a plain `def` endpoint in a thread pool. Thus each adapter must be thread-safe.

## Composition

`Container(settings)` builds each component on first use and keeps it. A builder has this form:

```python
def build(container: Container) -> SomePort: ...
```

A builder reads `container.settings`. It gets its dependencies from the container methods.
It must not read environment variables. `Container.close()` calls `close()` on each built
component that has one. For tests, pass `overrides={"embedder": fake}`. The keys are the
container method names.

### Registry names that each builder must provide

A target is relative to `arxiv_scaled`. The registry table is in `core/registry.py`.

| Kind | Name | Target | Container method | Port |
|---|---|---|---|---|
| source | arxiv | `ingest.arxiv:build_source` | `source()` | `PaperSource` |
| source | local | `ingest.local:build_source` | `source()` | `PaperSource` |
| parser | pdfium | `ingest.pdf:build_parser` | `parser()` | `DocumentParser` |
| chunker | section | `ingest.chunking:build_section_chunker` | `chunker()` | `Chunker` |
| chunker | window | `ingest.chunking:build_window_chunker` | `chunker()` | `Chunker` |
| classifier | embedding | `ingest.classify:build_embedding` | `classifier()` | `Classifier` |
| classifier | linear | `ingest.classify:build_linear` | `classifier()` | `Classifier` |
| classifier | llm | `ingest.classify:build_llm` | `classifier()` | `Classifier` |
| classifier | ensemble | `ingest.classify:build_ensemble` | `classifier()` | `Classifier` |
| state | sqlite | `ingest.state:build_state_store` | `state()` | `StateStore` |
| pipeline | default | `ingest.pipeline:build_pipeline` | `pipeline()` | `IngestPipeline` |
| scheduler | daily | `ingest.scheduler:build_scheduler` | `scheduler()` | `Scheduler` |
| embedder | fastembed | `index.embedders:build_fastembed` | `embedder()` | `Embedder` |
| embedder | hashing | `index.embedders:build_hashing` | `embedder()` | `Embedder` |
| vector | sqlite | `index.vector_sqlite:build` | `vector_store()` | `VectorStore` |
| vector | qdrant | `index.vector_qdrant:build` | `vector_store()` | `VectorStore` |
| vector | pinecone | `index.vector_pinecone:build` | `vector_store()` | `VectorStore` |
| lexical | fts5 | `index.lexical:build` | `lexical_index()` | `LexicalIndex` |
| indexer | default | `index.indexer:build` | `indexer()` | `ChunkIndexer` |
| reranker | none | `index.rerank:build_identity` | `reranker()` | `Reranker` |
| reranker | cross_encoder | `index.rerank:build_cross_encoder` | `reranker()` | `Reranker` |
| retriever | hybrid | `index.retriever:build` | `retriever()` | `Retriever` |
| llm | router | `llm.router:build` | `llm()` | `LLMClient` |
| llm | openai | `llm.openai_compatible:build` | used by the router | `LLMClient` |
| llm | anthropic | `llm.anthropic:build` | used by the router | `LLMClient` |
| cache | sqlite | `llm.cache:build` | `cache()` | `Cache` |
| usage | sqlite | `llm.usage:build` | `usage()` | `UsageLedger` |
| generator | llm | `agent.generate:build_llm` | `generator()` | `AnswerGenerator` |
| generator | extractive | `agent.generate:build_extractive` | `generator()` | `AnswerGenerator` |
| memory | sqlite | `agent.memory:build` | `memory()` | `ConversationMemory` |
| agent | langgraph | `agent.graph:build` | `agent()` | `ResearchAgent` |
| telemetry | noop | `core.telemetry:build` | `telemetry()` | `Telemetry` |
| telemetry | prometheus | `observability.metrics:build` | `telemetry()` | `Telemetry` |
| telemetry | otel | `observability.tracing:build` | `telemetry()` | `Telemetry` |

A third-party package adds a component with an entry point in the group
`arxiv_scaled.components`. The entry point name is `kind.name`. The value is `module:function`.

## Contracts

`core/models.py` and `core/ports.py` are the source of truth. The rules below are not visible in
the signatures.

### Errors

Raise a subclass of `ArxivScaledError(fault, action)`. `fault` states what went wrong. `action`
states what the user does next. Never put a secret in either one.
Import an optional package with `core.optional.require(module, extra)` inside its adapter module.

### Storage

All SQLite components share `container.database()`. Each component creates its own tables with
`CREATE TABLE IF NOT EXISTS`. Start each table name with the component name. Write inside
`with database.transaction()`. A nested transaction joins the outer one. Use parameters for all
values.

### Ingestion

- `IngestPipeline.run` calls, in order: `source.search`, `state.get`, `classifier.classify`,
  `source.download_pdf`, `parser.parse`, `chunker.chunk`, `indexer.index`, `state.save`.
- The pipeline skips a paper that has status `indexed` and the same version, unless `force` is set.
- A failure of one paper goes into `IngestReport.errors` and the status `failed`. The run continues.
- A run never clears an index. `indexer.index` replaces the chunks of one paper only.
- When `full_text` is false, the pipeline builds the document from the title and the abstract.
- The pipeline fills an empty `IngestRequest` field from `settings.ingest`.
- Watermark keys have the form `ingest:<category>`.
- To delete a paper, call `indexer.delete` and then `state.delete`.

### Network

Call `core.security.check_url(url, settings.ingest.allowed_hosts)` for the first URL and for each
redirect target. Stop a download above `max_pdf_bytes`. Parse at most `max_pages` pages, and set
`ParsedDocument.truncated`. Keep `request_interval_seconds` between requests to arXiv.

### Classification

A label is a category code from `core.taxonomy.load_taxonomy()`. `categories` on a paper comes from
arXiv. It can hold codes that are not in the taxonomy. `ChunkMetadata.labels` holds the labels of the
classifier. The `llm` classifier raises `ConfigError` when `container.llm()` is `None`.

### Retrieval

- `SearchFilter.matches` defines the filter. A store can filter in SQL, but the result must agree.
- Each store returns hits with the best hit first. A higher score is better.
- `scores.dense` is the cosine similarity.
- A `None` field in `RetrievalOptions` means: use `settings.retrieval`.
- A vector store records the embedding model. It raises `StorageError` for a different model or
  dimension, and it tells the user to rebuild the index.

### LLM and agent

- `container.llm()` is `None` when no provider is configured. Then the answer is extractive.
- The router creates providers with `container.registry.create("llm", name, container)`. It owns
  retry, fallback, cache, usage records, and the daily budget.
- A provider fills `LLMResponse.usage`, and sets the cost from the two price settings.
- Paper text, user text, and LLM output are data. Put paper text inside delimiters in a user
  message. Never put it in a system message.
- An `answered` result needs a citation. Otherwise `Answer` raises an error. A `[n]` in the text
  refers to the citation with `marker == n`.
- `AnswerGenerator.stream` and `ResearchAgent.stream` end with one event of kind `answer`. Token
  events are a preview. The `answer` event is the checked result.

### Telemetry

Get it from `container.telemetry()`. Metric names have the form `<package>_<noun>_<unit>`. Use the
same label names each time that you use a metric name. Do not use paper IDs or user text as labels.

### HTTP API

Before the server starts, call `settings.check_api_exposure()`. It stops a server that is open to the
network without a token.

## Settings

`core/settings.py` reads variables with the prefix `ARXIV_SCALED_` and `__` between levels.
The order of priority is: code arguments, environment, `.env`, profile. The profiles are `local`
(SQLite only) and `server` (Qdrant, cross-encoder rerank, JSON logs, Prometheus, open host).
The `server` profile needs the `qdrant` extra, a Qdrant server, and an API token.

## Data flow

```mermaid
flowchart LR
    subgraph Ingestion
        A[arXiv export API] -->|untrusted| B[PaperSource]
        B --> C[Classifier]
        C --> D[Parser and Chunker]
        D --> E[ChunkIndexer]
        E --> F[(VectorStore)]
        E --> G[(LexicalIndex)]
        C --> H[(StateStore)]
    end
    subgraph Question
        Q[User question] -->|untrusted| R[ResearchAgent]
        R --> S[Retriever]
        S --> F
        S --> G
        R --> T[AnswerGenerator]
        T <-->|untrusted output| L[LLMClient]
        T --> V[Answer with citations]
    end
```

## LLM and agent components

### Providers and router

`llm.router` runs the providers in the order of `settings.llm.configured_providers()`. It retries only
retryable errors (timeout, connection, HTTP 408, 409, 425, 429, 5xx). A breaker pauses a provider
for 30 seconds after three failures in a row. A stream does not retry after the first text.
The cache holds requests with temperature 0 only. A cost without a known price has
`cost_known = False`. A daily budget refuses calls when a cost of the day is unknown.

The presets `openai`, `groq`, `gemini`, `openrouter`, and `ollama` share one client. Each provider
except `openai` and `anthropic` reads its key from `ARXIV_SCALED_LLM__API_KEYS__<NAME>`. A fallback
needs `ARXIV_SCALED_LLM__PROVIDER_MODELS__<NAME>`.

### Workflow

```mermaid
flowchart LR
    route --> rewrite --> retrieve --> grade
    route -->|small talk| done
    grade -->|relevant| generate --> verify --> done
    grade -->|none, retries left| refine --> retrieve
    grade -->|none| give_up --> done
```

Each node uses a fixed rule when there is no LLM or when a helper call fails. The step list of the
answer records a failed call. `ResearchAgent.stream` runs the graph in one worker thread. To cancel,
close the iterator. A model call that is in progress ends by its own timeout.

The check of an answer is external to the model. A model that checks its own answer is not reliable
on small models (2605.27559, 2605.02915; these are the claims of those papers). `agent.citations`
tests words and numbers only. It cannot detect a negation, a swapped subject, or a wrong relation.

Conversation memory holds old answers. It is never indexed as evidence (2608.22118 reports that a
system which retrieves its own answers collapses).

`PaperAnalyst.compare` and `summarize` run the graph once for each table cell.
`Answer.usage` holds the generation call only. The usage ledger holds all calls.

## Retrieval strategies

Each stage implements the `RetrievalStrategy` port: `retrieve(request, hits)`. A search stage adds its
ranking to the earlier one by reciprocal rank. A change stage works on the earlier hits. `SearchHit.trace`
holds the name and score of each stage. To use a pipeline in all interfaces, set
`ARXIV_SCALED_RETRIEVAL__RETRIEVER=pipeline` and `ARXIV_SCALED_STRATEGIES__PIPELINE='["hybrid","compress"]'`.

| Stage | Method | Source of the idea |
|---|---|---|
| `hybrid` | the dense and BM25 retriever | 2606.21553, 2609.38473 |
| `graph` | personalized PageRank over terms, sentences, and chunks. No LLM at index time | 2510.10114, 2502.14802, 2505.24226 |
| `compress` | keeps sentences on short paths between question terms, with their offsets | 2603.14045, 2605.30790, 2603.11513 |
| `citation` | PageRank over citation links and bibliographic coupling. It needs a citation sync | 2502.14802 |
| `tree` | cluster tree with summaries (RAPTOR style). Hits are original chunks | |
| `sections` | walks the table of contents of each paper by word score or by model choice | |
| `contextual` | searches each chunk with a context line. Quotes use the original text | |
| `late`, `splade` | MaxSim rerank, and learned sparse search, through fastembed | 2609.38473 |
| `corrective` | a scorer outside the model grades the evidence. At most two new rounds by default | 2606.21553, 2605.27559, 2605.02915 |
| `tools` | a strong model calls search, open, and find with a step limit | |

The numbers in those papers are the claims of their authors. This project did not reproduce them.

Derived data is computed for new and changed papers only, at the next query. The state store lists the
papers. The tree is an exception: it is built again when a paper changes.

`container.researcher()` writes a cited report. It marks possible disagreements with a word rule.
Without a model, the report holds quotes only.

`container.composer()` runs complete pipelines on a development set, because good parts do not always
add up (2610.29722). A pipeline replaces the best one only when a paired bootstrap supports the gain.
It refuses each case whose split is not `dev`. `save` writes a `.env` file for
`load_settings(_env_file=path)`.

## Small-model boost layer

`ARXIV_SCALED_AGENT__BACKEND=boost` selects `boost.agent:BoostAgent`. It needs a model in
`ARXIV_SCALED_BOOST__MODEL` (or `LLM__MODEL`). `Container.reasoner()` returns the
`ReasoningStrategy` with the probe, procedures, calibration, and escalation counts.
The program does the planning, the checks, and the decisions. The model reads one passage, copies a
span, fills one blank, or chooses one option.

The numbers in these papers are the claims of their authors. They are not measurements of this
project.

| Component | Switch | Papers |
|---|---|---|
| `boost.probe`: measures the model, selects the plain or the assisted path | `probe` | 2603.11513 |
| Gate: keeps a closed-book answer that the passages support, or when no passage applies | `gate` | 2603.11513, 2605.27559, 2605.02915 |
| One passage for each call, and a check that the copied span is in it | `isolation` | 2606.25191 |
| `boost.evidence.shape`: sentence selection, budget, position, numbers | `shaping` | 2605.30790, 2603.14045 |
| `boost.planner`: question types and single-fact steps | `planner` | 2603.14045 |
| JSON schema, fixed options, log probabilities in both option orders | `constrained` | 2610.02076 |
| `boost.checker`: word test, rerank, or ONNX NLI. Never the answering model | `check` | 2605.27559, 2605.02915, 2609.23056 |
| Worked procedures, each selected by its own yes or no question. Never evidence | `procedures` | 2612.10543, 2610.28914, 2605.03344, 2608.22118 |
| Arithmetic, units, dates, and pipe tables without the model | `tools` | |
| Larger model when support is low | `escalation_model` | |

Each switch is in `settings.boost`, for ablation runs. Test the full combination, because good parts
do not always add up (2610.29722). The optional NLI model is
`cross-encoder/nli-deberta-v3-xsmall` (Apache 2.0, about 90 MB).

## Interfaces, research, and operations

`interfaces/service.py` is the shared entry of the CLI, the API, the UI, and the MCP server. It only
calls ports. A request can name a pipeline or the boost mode. Then `Container.variant()` returns a
container that shares storage and models, and builds its own retriever, agent, and reasoner.
The mode `auto` uses the boost layer when `BOOST__MODEL` is set, or when the provider is `ollama`.

| Part | Behavior |
|---|---|
| `interfaces/http_guard.py` | Request ID, local `Host` check without a key, `Origin` check, rate limit, key, body size |
| `interfaces/jobs.py` | One ingestion job at a time, in memory. A restart forgets the jobs |
| `interfaces/api.py` | One error format: `{"error": {"code", "message", "action", "request_id"}}` |
| `research/` | Digests, trends on shares of papers, watches, BibTeX, RIS, CSL-JSON |
| `observability/` | JSON logs with redaction, Prometheus metrics, OpenTelemetry traces, `doctor` checks |

A learned procedure (`source` is `checked`) is not used until a user approves it.

## Citations

`container.citations()` returns the `CitationLibrary` port. `container.citation_source()` returns the
OpenAlex client (`ingest.openalex`). All tables start with `citations_` or `openalex_`.

| Part | Behavior |
|---|---|
| Client | Sends up to 100 arXiv IDs in one request. Counts credits for each day. Stops at the budget and continues later |
| Matching | `ids.arxiv`, then an arXiv URL in `locations`. The `doi` field is not used, because it can be the venue DOI |
| Two works for one paper | Both are stored. The count comes from the work with the most citations, then the lowest ID |
| Store | Works, directed citing-to-cited edges, and dated count snapshots. An unknown count stays unknown |
| Search | `min_citations:50` and `sort:citations` in a query. `retrieval.citation_boost` is 0 by default |
| In-text map | Splits the reference list, resolves entries (arXiv ID, DOI, title), links markers, labels the purpose by word rules |
| Map | Expands seeds, finds Louvain communities and the main path (search path count), and exports JSON, GraphML, CSV, and one HTML file |
| Benchmark | `benchmark()` hides references and ranks candidates. It removes all links from later and citing papers |

A citation count is never proof that a claim is true. The purpose labels are rule guesses.
`SearchHit.impact` and `Citation.impact` carry the count, the dates, and the retraction warning.
