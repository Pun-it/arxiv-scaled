from pathlib import Path
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from arxiv_scaled.core.errors import ConfigError
from arxiv_scaled.core.taxonomy import check_categories

ProfileName = Literal["local", "server"]

# Only the values that differ from the field defaults.
PROFILES: dict[str, dict[str, Any]] = {
    "local": {},
    "server": {
        "vector": {"backend": "qdrant"},
        "retrieval": {"rerank": True, "reranker": "cross_encoder"},
        "api": {"host": "0.0.0.0"},  # noqa: S104
        "observability": {"log_format": "json", "telemetry": "prometheus"},
    },
}


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class IngestSettings(Section):
    source: str = "arxiv"
    parser: str = "pdfium"
    chunker: str = "section"
    pipeline: str = "default"
    state: str = "sqlite"
    categories: tuple[str, ...] = ("cs.LG", "cs.CL")
    max_papers: int = Field(default=50, ge=1, le=10_000)
    lookback_days: int = Field(default=2, ge=1)
    full_text: bool = True
    chunk_size: int = Field(default=1200, ge=200)
    chunk_overlap: int = Field(default=150, ge=0)
    chunk_unit: Literal["characters", "tokens"] = "characters"
    # Semantic chunker: split where the sentence distance is above this percentile.
    semantic_percentile: float = Field(default=90.0, gt=0, lt=100)
    max_attempts: int = Field(default=3, ge=1)
    enrich: bool = False
    max_pdf_bytes: int = Field(default=30_000_000, ge=1)
    max_pages: int = Field(default=80, ge=1)
    allowed_hosts: tuple[str, ...] = ("export.arxiv.org", "arxiv.org")
    api_url: str = "https://export.arxiv.org/api/query"
    request_interval_seconds: float = Field(default=3.0, ge=3.0)
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    user_agent: str = "arxiv-scaled/1.0"
    # Used by the "local" source: a folder of PDF files and JSON metadata.
    local_dir: Path | None = None

    _categories = field_validator("categories")(check_categories)

    @model_validator(mode="after")
    def _check_overlap(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class ClassifySettings(Section):
    classifier: str = "embedding"
    top_k: int = Field(default=3, ge=1)
    min_score: float = Field(default=0.3, ge=0, le=1)
    model_path: Path | None = None
    ensemble: tuple[str, ...] = ("embedding", "linear")


class EmbedSettings(Section):
    backend: str = "fastembed"
    model: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = Field(default=16, ge=1)
    threads: int = Field(default=1, ge=1)
    # ONNX Runtime providers for each local model, for example DmlExecutionProvider. Empty is CPU.
    providers: tuple[str, ...] = ()
    # Used by the "hashing" backend only.
    hashing_dimension: int = Field(default=384, ge=8)
    # Used by the "openai" backend only.
    base_url: str = "https://api.openai.com/v1"
    api_key: SecretStr | None = None
    cache: bool = True


class VectorSettings(Section):
    backend: str = "sqlite"
    collection: str = "arxiv_scaled"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    pinecone_api_key: SecretStr | None = None
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"


class RetrievalSettings(Section):
    retriever: str = "hybrid"
    lexical_backend: str = "fts5"
    indexer: str = "default"
    reranker: str = "cross_encoder"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    top_k: int = Field(default=8, ge=1, le=100)
    candidates: int = Field(default=50, ge=1, le=1000)
    dense: bool = True
    lexical: bool = True
    rerank: bool = False
    # Off until a benchmark supports it.
    class_aware: bool = False
    # MMR gives more varied results but lowered nDCG@10 on SciFact.
    mmr: bool = False
    rrf_k: int = Field(default=60, ge=1)
    mmr_lambda: float = Field(default=0.7, ge=0, le=1)
    class_boost: float = Field(default=0.1, ge=0)
    max_per_paper: int = Field(default=3, ge=1)
    fusion: Literal["rrf", "weighted"] = "rrf"
    # The dense share of the weighted fusion.
    dense_weight: float = Field(default=0.5, ge=0, le=1)
    expand_neighbors: int = Field(default=0, ge=0, le=5)
    title_weight: float = Field(default=8.0, ge=0)
    abstract_weight: float = Field(default=3.0, ge=0)
    body_weight: float = Field(default=1.0, ge=0)
    duplicate_threshold: float = Field(default=0.95, ge=0, le=1)
    # Rank gain for a much cited paper. Off until a benchmark supports it.
    citation_boost: float = Field(default=0.0, ge=0, le=1)


class StrategySettings(Section):
    """Used when ARXIV_SCALED_RETRIEVAL__RETRIEVER=pipeline."""

    pipeline: tuple[str, ...] = Field(default=("hybrid",), min_length=1)
    # Each source stage returns top_k times this number.
    pool_factor: int = Field(default=4, ge=1, le=20)
    graph_damping: float = Field(default=0.5, gt=0, lt=1)
    graph_synonym_threshold: float = Field(default=0.9, gt=0, le=1)
    graph_passage_weight: float = Field(default=0.05, ge=0, le=1)
    graph_max_terms: int = Field(default=20_000, ge=100)
    compress_max_hops: int = Field(default=4, ge=2)
    compress_neighbors: int = Field(default=1, ge=0, le=3)
    tree_branch: int = Field(default=6, ge=2)
    tree_beam: int = Field(default=3, ge=1)
    late_model: str = "answerdotai/answerai-colbert-small-v1"
    splade_model: str = "prithivida/Splade_PP_en_v1"
    contextual_llm: bool = False
    grader: Literal["coverage", "reranker"] = "coverage"
    corrective_rounds: int = Field(default=2, ge=0, le=5)
    corrective_threshold: float = Field(default=0.6, ge=0, le=1)
    tool_steps: int = Field(default=6, ge=1, le=20)
    research_questions: int = Field(default=4, ge=1, le=10)
    composer_budget: int = Field(default=12, ge=1, le=200)
    composer_stages: tuple[str, ...] = (
        "hybrid",
        "graph",
        "contextual",
        "sections",
        "tree",
        "citation",
        "late",
        "compress",
        "corrective",
    )


class CitationSettings(Section):
    url: str = "https://api.openalex.org/works"
    api_key: SecretStr | None = None
    # One list request costs one credit. A key or no key, this program stops here.
    daily_credits: int = Field(default=500, ge=0)
    refresh_days: int = Field(default=30, ge=0)
    # Referenced works to describe in one sync.
    max_reference_fetch: int = Field(default=1000, ge=0)
    # Citing works to read in one forward step of a map.
    forward_limit: int = Field(default=100, ge=1, le=1000)
    # Smallest year and category group that gets a percentile.
    min_cohort: int = Field(default=5, ge=2)


class LLMSettings(Section):
    # "auto" picks a provider from the keys that are set. "none" stays extractive.
    provider: str = "auto"
    fallbacks: tuple[str, ...] = ()
    model: str | None = None
    task_models: dict[str, str] = Field(default_factory=dict)
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: SecretStr | None = None
    anthropic_base_url: str = "https://api.anthropic.com"
    timeout_seconds: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    cache_backend: str = "sqlite"
    cache_enabled: bool = True
    cache_ttl_seconds: float | None = Field(default=None, gt=0)
    usage_backend: str = "sqlite"
    daily_budget_usd: float | None = Field(default=None, ge=0)
    input_usd_per_mtok: float = Field(default=0.0, ge=0)
    output_usd_per_mtok: float = Field(default=0.0, ge=0)
    # Keys are provider names.
    provider_models: dict[str, str] = Field(default_factory=dict)
    api_keys: dict[str, SecretStr] = Field(default_factory=dict)
    base_urls: dict[str, str] = Field(default_factory=dict)
    # Model name to (input, output) USD per million tokens.
    prices: dict[str, tuple[float, float]] = Field(default_factory=dict)

    def configured_providers(self) -> tuple[str, ...]:
        if self.provider == "none":
            return ()
        if self.provider != "auto":
            return (self.provider, *self.fallbacks)
        keys = (("openai", self.openai_api_key), ("anthropic", self.anthropic_api_key))
        return tuple(name for name, key in keys if key and key.get_secret_value())


class AgentSettings(Section):
    backend: str = "langgraph"
    generator: str = "auto"
    memory: str = "sqlite"
    history_turns: int = Field(default=6, ge=0)
    max_rewrites: int = Field(default=1, ge=0)
    # Abstain when the best scores.dense is below this value. Skipped without dense scores.
    min_evidence_score: float = 0.0
    verify_citations: bool = True
    query_expansion: tuple[Literal["multi_query", "hyde", "sub_questions"], ...] = ()


class BoostSettings(Section):
    """The small-model layer. Select it with ARXIV_SCALED_AGENT__BACKEND=boost."""

    reasoner: str = "boost"
    # None means: use llm.model.
    model: str | None = None
    api: Literal["ollama", "openai"] = "ollama"
    base_url: str | None = None
    api_key: SecretStr | None = None
    timeout_seconds: float = Field(default=120.0, gt=0)
    context_tokens: int = Field(default=4096, ge=512)
    # One switch for each part, for ablation runs.
    probe: bool = True
    gate: bool = True
    isolation: bool = True
    shaping: bool = True
    planner: bool = True
    constrained: bool = True
    check: bool = True
    procedures: bool = True
    tools: bool = True
    learn: bool = False
    checker: Literal["lexical", "rerank", "nli"] = "lexical"
    nli_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    nli_file: str = "onnx/model_quint8_avx2.onnx"
    threshold: float = Field(default=0.5, ge=0, le=1)
    samples: int = Field(default=3, ge=1, le=9)
    max_passages: int = Field(default=5, ge=1, le=20)
    # Character budget of the shaped evidence. The probe can lower it.
    evidence_chars: int = Field(default=2400, ge=200)
    # No escalation when this is None.
    escalation_model: str | None = None
    escalation_api: Literal["ollama", "openai"] = "openai"
    escalation_base_url: str | None = None
    escalation_api_key: SecretStr | None = None


class ScheduleSettings(Section):
    scheduler: str = "daily"
    run_at: str = Field(default="06:00", pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    interval_hours: float | None = Field(default=None, gt=0)


class ResearchSettings(Section):
    topics: tuple[str, ...] = ()
    digest_days: int = Field(default=1, ge=1)
    output_dir: Path | None = None


class ApiSettings(Section):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    token: SecretStr | None = None
    rate_limit_per_minute: int = Field(default=120, ge=1)
    cors_origins: tuple[str, ...] = ()
    max_body_bytes: int = Field(default=65_536, ge=1024)


class ObservabilitySettings(Section):
    telemetry: str = "noop"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["console", "json"] = "console"
    otel_endpoint: str | None = None


class _ProfileSource(PydanticBaseSettingsSource):
    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        return PROFILES.get(self.current_state.get("profile", "local"), {})


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ARXIV_SCALED_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    profile: ProfileName = "local"
    data_dir: Path = Path(".arxiv-scaled")
    ingest: IngestSettings = IngestSettings()
    classify: ClassifySettings = ClassifySettings()
    embed: EmbedSettings = EmbedSettings()
    vector: VectorSettings = VectorSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    strategies: StrategySettings = StrategySettings()
    citations: CitationSettings = CitationSettings()
    llm: LLMSettings = LLMSettings()
    agent: AgentSettings = AgentSettings()
    boost: BoostSettings = BoostSettings()
    schedule: ScheduleSettings = ScheduleSettings()
    research: ResearchSettings = ResearchSettings()
    api: ApiSettings = ApiSettings()
    observability: ObservabilitySettings = ObservabilitySettings()

    @property
    def database_path(self) -> Path:
        return self.data_dir / "arxiv-scaled.db"

    @property
    def model_cache_dir(self) -> Path:
        return self.data_dir / "models"

    def check_api_exposure(self) -> None:
        if self.api.host not in ("127.0.0.1", "localhost", "::1") and not (
            self.api.token and self.api.token.get_secret_value()
        ):
            raise ConfigError(
                f"The API host '{self.api.host}' is open to the network and has no token.",
                "Set ARXIV_SCALED_API__TOKEN, or set ARXIV_SCALED_API__HOST to 127.0.0.1.",
            )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Earlier sources win. The profile is last, so it only fills gaps.
        return (init_settings, env_settings, dotenv_settings, _ProfileSource(settings_cls))


def load_settings(**overrides: Any) -> Settings:
    try:
        return Settings(**overrides)
    except ValidationError as error:
        faults = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors(include_input=False, include_url=False)
        )
        raise ConfigError(
            f"The configuration is not valid ({faults}).",
            "Fix the ARXIV_SCALED_ variables in the environment or in .env.",
        ) from None
