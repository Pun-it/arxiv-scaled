import hashlib
import re
from datetime import date, datetime
from enum import StrEnum
from typing import Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

_ID = r"(?:\d{4}\.\d{4,5}|[a-z]+(?:-[a-z]+)*(?:\.[A-Z]{2})?/\d{7})"
ARXIV_ID_PATTERN = rf"^{_ID}$"
_REFERENCE = re.compile(
    rf"^(?:arxiv:|https?://(?:export\.|www\.)?arxiv\.org/(?:abs|pdf)/)?({_ID})"
    r"(?:v([1-9]\d*))?(?:\.pdf)?$",
    re.IGNORECASE,
)


def parse_arxiv_id(reference: str) -> tuple[str, int | None]:
    match = _REFERENCE.match(reference.strip())
    if match is None:
        raise ValueError(
            f"'{reference}' is not an arXiv ID. Use a form such as 2401.01234 or hep-th/9901001."
        )
    return match[1], int(match[2]) if match[2] else None


class Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# Papers and documents


class Paper(Model):
    arxiv_id: str = Field(pattern=ARXIV_ID_PATTERN)
    version: int = Field(default=1, ge=1)
    title: str = Field(min_length=1)
    abstract: str
    authors: tuple[str, ...]
    categories: tuple[str, ...] = Field(min_length=1)
    primary_category: str
    published: AwareDatetime
    updated: AwareDatetime
    doi: str | None = None
    journal_ref: str | None = None
    comment: str | None = None
    abs_url: str
    pdf_url: str

    @property
    def versioned_id(self) -> str:
        return f"{self.arxiv_id}v{self.version}"


class Section(Model):
    title: str
    text: str
    page_start: int | None = Field(default=None, ge=1)
    # Offsets in text where each later page starts.
    page_breaks: tuple[int, ...] = ()


class ParsedDocument(Model):
    arxiv_id: str
    version: int
    sections: tuple[Section, ...]
    page_count: int = Field(ge=0)
    truncated: bool = False


class ChunkMetadata(Model):
    title: str
    authors: tuple[str, ...]
    categories: tuple[str, ...]
    primary_category: str
    published: AwareDatetime
    url: str
    labels: tuple[str, ...] = ()


class Chunk(Model):
    chunk_id: str
    arxiv_id: str
    version: int
    ordinal: int = Field(ge=0)
    text: str = Field(min_length=1)
    section: str = ""
    page_start: int | None = None
    # Offsets in the section texts joined with a blank line.
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)
    metadata: ChunkMetadata

    @classmethod
    def build(
        cls,
        paper: Paper,
        ordinal: int,
        text: str,
        section: str = "",
        page_start: int | None = None,
        labels: tuple[str, ...] = (),
        char_start: int | None = None,
        char_end: int | None = None,
    ) -> Self:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
        return cls(
            chunk_id=f"{paper.versioned_id}:{ordinal:04d}:{digest}",
            arxiv_id=paper.arxiv_id,
            version=paper.version,
            ordinal=ordinal,
            text=text,
            section=section,
            page_start=page_start,
            char_start=char_start,
            char_end=char_end,
            metadata=ChunkMetadata(
                title=paper.title,
                authors=paper.authors,
                categories=paper.categories,
                primary_category=paper.primary_category,
                published=paper.published,
                url=paper.abs_url,
                labels=labels,
            ),
        )


class Classification(Model):
    label: str
    score: float = Field(ge=0, le=1)
    method: str


class PaperStatus(StrEnum):
    INDEXED = "indexed"
    FAILED = "failed"
    SKIPPED = "skipped"


class PaperRecord(Model):
    paper: Paper
    status: PaperStatus
    classifications: tuple[Classification, ...] = ()
    chunk_count: int = Field(default=0, ge=0)
    indexed_at: AwareDatetime | None = None
    error: str | None = None
    # Failed tries of this version.
    attempts: int = Field(default=0, ge=0)


# Ingestion


class SourceQuery(Model):
    categories: tuple[str, ...] = ()
    ids: tuple[str, ...] = ()
    text: str | None = None
    authors: tuple[str, ...] = ()
    since: AwareDatetime | None = None
    until: AwareDatetime | None = None
    max_results: int = Field(default=100, ge=1, le=10_000)


class IngestRequest(Model):
    # Empty categories and None values mean: use the settings.
    categories: tuple[str, ...] = ()
    arxiv_ids: tuple[str, ...] = ()
    since: AwareDatetime | None = None
    until: AwareDatetime | None = None
    max_papers: int | None = Field(default=None, ge=1, le=10_000)
    full_text: bool | None = None
    force: bool = False
    text: str | None = None
    authors: tuple[str, ...] = ()
    # Process failed and abstract-only papers again. Other selectors are ignored.
    retry_failed: bool = False


class IngestStage(StrEnum):
    FETCH = "fetch"
    ENRICH = "enrich"
    DOWNLOAD = "download"
    PARSE = "parse"
    CLASSIFY = "classify"
    CHUNK = "chunk"
    INDEX = "index"


class IngestError(Model):
    stage: IngestStage
    message: str
    arxiv_id: str | None = None


class IngestReport(Model):
    run_id: str
    started_at: AwareDatetime
    finished_at: AwareDatetime
    fetched: int = 0
    indexed: int = 0
    updated: int = 0
    skipped: int = 0
    failed: int = 0
    chunks: int = 0
    errors: tuple[IngestError, ...] = ()
    # True when the run did not reach the end of the query.
    truncated: bool = False
    newest_published: AwareDatetime | None = None


# Retrieval


def _overlaps(wanted: tuple[str, ...], actual: tuple[str, ...]) -> bool:
    return not wanted or not set(wanted).isdisjoint(actual)


class SearchFilter(Model):
    categories: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    authors: tuple[str, ...] = ()
    arxiv_ids: tuple[str, ...] = ()
    sections: tuple[str, ...] = ()
    published_after: AwareDatetime | None = None
    published_before: AwareDatetime | None = None
    # Resolved to arxiv_ids from the citation store before any index sees the filter.
    min_citations: int | None = Field(default=None, ge=0)

    @property
    def is_empty(self) -> bool:
        return self == SearchFilter()

    # The reference semantics: any value within a field, every field together.
    def matches(
        self,
        *,
        arxiv_id: str,
        categories: tuple[str, ...],
        labels: tuple[str, ...],
        authors: tuple[str, ...],
        published: datetime,
        # None means a whole paper, which has no section to test.
        section: str | None = None,
    ) -> bool:
        if self.min_citations is not None:
            raise ValueError("Resolve min_citations before a filter is matched.")
        names = [name.casefold() for name in authors]
        return (
            _overlaps(self.categories, categories)
            and _overlaps(self.labels, labels)
            and _overlaps(self.arxiv_ids, (arxiv_id,))
            and (not self.authors or any(a.casefold() in n for a in self.authors for n in names))
            and (self.published_after is None or published >= self.published_after)
            and (self.published_before is None or published <= self.published_before)
            and (
                not self.sections
                or section is None
                or any(s.casefold() in section.casefold() for s in self.sections)
            )
        )

    def matches_chunk(self, chunk: Chunk) -> bool:
        meta = chunk.metadata
        return self.matches(
            arxiv_id=chunk.arxiv_id,
            categories=meta.categories,
            labels=meta.labels,
            authors=meta.authors,
            published=meta.published,
            section=chunk.section,
        )


class StageScores(Model):
    dense: float | None = None
    lexical: float | None = None
    fused: float | None = None
    class_boost: float | None = None
    rerank: float | None = None


class PaperImpact(Model):
    """Citation data of one paper. A count is never proof that a claim is true."""

    arxiv_id: str
    # None means unknown, not zero.
    citation_count: int | None = Field(default=None, ge=0)
    as_of: date | None = None
    published: date | None = None
    # Share of the library papers of the same year and category with fewer citations.
    percentile: float | None = Field(default=None, ge=0, le=1)
    citations_per_year: float | None = None
    retracted: bool = False

    @property
    def warning(self) -> str | None:
        if not self.retracted:
            return None
        return (
            f"Warning: OpenAlex marks {self.arxiv_id} as retracted. "
            "Check the arXiv page before you use it."
        )


class SearchHit(Model):
    chunk: Chunk
    score: float
    scores: StageScores = StageScores()
    # (stage name, score that the stage gave), in pipeline order.
    trace: tuple[tuple[str, float], ...] = ()
    # Set by compression: offsets of the kept sentences in the original chunk text.
    spans: tuple[tuple[int, int], ...] = ()
    impact: PaperImpact | None = None


class RetrievalOptions(Model):
    # None means: use the settings.
    dense: bool | None = None
    lexical: bool | None = None
    rerank: bool | None = None
    class_aware: bool | None = None
    mmr: bool | None = None
    sort: Literal["relevance", "citations"] | None = None
    candidates: int | None = Field(default=None, ge=1, le=1000)


class RetrievalRequest(Model):
    query: str = Field(min_length=1)
    top_k: int = Field(default=8, ge=1, le=100)
    filter: SearchFilter = SearchFilter()
    options: RetrievalOptions = RetrievalOptions()


# Index maintenance


class IndexStats(Model):
    papers: int
    vector_chunks: int
    lexical_chunks: int
    vector_backend: str
    # None until the first chunk is stored.
    model: str | None = None
    dimension: int | None = None


class ConsistencyReport(Model):
    # Chunk IDs that one index has and the other index does not have.
    missing_in_vector: tuple[str, ...] = ()
    missing_in_lexical: tuple[str, ...] = ()

    @property
    def consistent(self) -> bool:
        return not (self.missing_in_vector or self.missing_in_lexical)


class DuplicatePair(Model):
    first: str
    second: str
    similarity: float


# LLM


class Message(Model):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMTask(StrEnum):
    ANSWER = "answer"
    REWRITE = "rewrite"
    GRADE = "grade"
    VERIFY = "verify"
    CLASSIFY = "classify"
    SUMMARIZE = "summarize"


class LLMRequest(Model):
    messages: tuple[Message, ...] = Field(min_length=1)
    task: LLMTask = LLMTask.ANSWER
    max_tokens: int = Field(default=1024, ge=1)
    temperature: float = Field(default=0.0, ge=0, le=2)


class Usage(Model):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)
    # False when no price is known. cost_usd then says nothing.
    cost_known: bool = True
    cached: bool = False


class LLMResponse(Model):
    text: str
    provider: str
    model: str
    usage: Usage = Usage()


class StreamChunk(Model):
    text: str = ""
    # Set on the last chunk only.
    response: LLMResponse | None = None


class UsageRecord(Model):
    at: AwareDatetime
    provider: str
    model: str
    task: LLMTask
    usage: Usage


class UsageSummary(Model):
    calls: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    unpriced_calls: int = 0


# Answers and conversations


class Citation(Model):
    marker: int = Field(ge=1)
    arxiv_id: str
    version: int
    chunk_id: str
    title: str
    url: str
    quote: str = Field(min_length=1)
    impact: PaperImpact | None = None


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    ABSTAINED = "abstained"


# Where the text of an answer comes from.
AnswerOrigin = Literal["evidence", "model_memory", "tool"]


class TraceStep(Model):
    name: str
    input: str = ""
    output: str = ""
    check: str = ""
    # None when the step has no check.
    passed: bool | None = None


class Answer(Model):
    status: AnswerStatus
    text: str
    citations: tuple[Citation, ...] = ()
    abstain_reason: str | None = None
    sources: tuple[SearchHit, ...] = ()
    provider: str | None = None
    model: str | None = None
    usage: Usage = Usage()
    steps: tuple[str, ...] = ()
    # Share of claims that the citation check supports.
    support_score: float | None = Field(default=None, ge=0, le=1)
    unsupported_claims: tuple[str, ...] = ()
    prompt_version: str | None = None
    origin: AnswerOrigin = "evidence"
    trace: tuple[TraceStep, ...] = ()

    @model_validator(mode="after")
    def _check_status(self) -> Self:
        markers = [c.marker for c in self.citations]
        if len(markers) != len(set(markers)):
            raise ValueError("Citation markers must be unique.")
        answered = self.status is AnswerStatus.ANSWERED
        if answered and self.origin == "evidence" and not self.citations:
            raise ValueError("An answered result needs at least one citation.")
        if self.status is AnswerStatus.ABSTAINED and not self.abstain_reason:
            raise ValueError("An abstained result needs a reason.")
        return self


class TableCell(Model):
    text: str
    markers: tuple[int, ...] = ()


class PaperTable(Model):
    arxiv_ids: tuple[str, ...]
    titles: tuple[str, ...]
    aspects: tuple[str, ...]
    # One row for each aspect, one cell for each paper.
    rows: tuple[tuple[TableCell, ...], ...]
    citations: tuple[Citation, ...] = ()
    prompt_version: str | None = None


class Turn(Model):
    session_id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: AwareDatetime


class AskRequest(Model):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=100)
    filter: SearchFilter = SearchFilter()
    options: RetrievalOptions = RetrievalOptions()


class AgentEvent(Model):
    kind: Literal["step", "token", "answer"]
    text: str = ""
    # Set when kind is "answer". This is the last event.
    answer: Answer | None = None


# Small-model boost


class ModelProfile(Model):
    model: str
    digest: str = ""
    # Shares from 0 to 1, measured by the capability probe.
    json_reliability: float = Field(ge=0, le=1)
    passage_use: float = Field(ge=0, le=1)
    distraction: float = Field(ge=0, le=1)
    order_bias: float = Field(ge=0, le=1)
    context_chars: int = Field(ge=0)
    best_position: Literal["first", "last"] = "first"
    logprobs: bool = False
    # Minimum support of an answer. None means: use the settings.
    threshold: float | None = Field(default=None, ge=0, le=1)

    @property
    def strong(self) -> bool:
        return (
            min(self.json_reliability, self.passage_use) >= 0.9
            and max(self.distraction, self.order_bias) <= 0.1
        )


class Procedure(Model):
    procedure_id: str
    name: str
    applies_when: str
    steps: str
    # "shipped", "user", or "checked".
    source: str


class EscalationSummary(Model):
    questions: int = 0
    escalations: int = 0
    accepted: int = 0
    cost_usd: float = 0.0
    unpriced_calls: int = 0


# Retrieval strategies


class ReportSection(Model):
    heading: str
    question: str
    text: str
    markers: tuple[int, ...] = ()


class ClaimConflict(Model):
    first: str
    first_marker: int
    second: str
    second_marker: int


class ResearchReport(Model):
    question: str
    sections: tuple[ReportSection, ...]
    citations: tuple[Citation, ...] = ()
    # A word rule finds these. A reader must confirm them.
    conflicts: tuple[ClaimConflict, ...] = ()
    written_by_model: bool = False


class DevCase(Model):
    question: str = Field(min_length=1)
    relevant: tuple[str, ...] = Field(min_length=1)
    answer: str | None = None
    # Required, so that a test file cannot pass by default.
    split: str


class PipelineScore(Model):
    stages: tuple[str, ...]
    score: float = 0.0
    case_scores: tuple[float, ...] = ()
    # Share of the answers that the returned text holds. None without answers.
    answer_retention: float | None = None
    error: str | None = None


class CompositionReport(Model):
    best: PipelineScore
    baseline: PipelineScore
    tried: tuple[PipelineScore, ...]
    cases: int


# Citation analysis


class Work(Model):
    """One OpenAlex work. IDs have the short form W123."""

    openalex_id: str = Field(pattern=r"^W\d+$")
    arxiv_id: str | None = None
    doi: str | None = None
    title: str = ""
    published: date | None = None
    cited_by_count: int | None = Field(default=None, ge=0)
    # (year, citations in that year)
    counts_by_year: tuple[tuple[int, int], ...] = ()
    referenced_works: tuple[str, ...] = ()
    field: str = ""
    retracted: bool = False


class CitationSync(Model):
    requested: int = 0
    found: int = 0
    # Looked up, and OpenAlex has no work for them.
    missing: tuple[str, ...] = ()
    references: int = 0
    # arXiv IDs that match more than one work. The work with most citations is used.
    duplicates: tuple[str, ...] = ()
    credits_used: int = 0
    # Why the run stopped early. A later run continues.
    stopped: str | None = None


CitationPurpose = Literal["background", "method", "comparison", "support", "contrast", "unknown"]


class ReferenceEntry(Model):
    number: int | None = None
    text: str
    arxiv_id: str | None = None
    doi: str | None = None
    year: int | None = None
    # Node that the entry points to. None means unresolved.
    target: str | None = None
    method: Literal["arxiv", "doi", "title"] | None = None


class CitationContext(Model):
    citing: str
    # arXiv ID or OpenAlex ID of the cited work. None when the entry is unresolved.
    cited: str | None = None
    entry: str
    marker: str
    section: str = ""
    sentence: str
    purpose: CitationPurpose = "unknown"
    # A rule score, not a probability.
    confidence: float = Field(default=0.0, ge=0, le=1)


class ReferenceMap(Model):
    arxiv_id: str
    entries: tuple[ReferenceEntry, ...]
    contexts: tuple[CitationContext, ...]
    # Markers in the text that match no entry.
    unlinked: tuple[str, ...] = ()


class Relatedness(Model):
    arxiv_id: str
    title: str
    direct: bool
    coupling: float
    cocitation: float
    score: float


class CategoryFlow(Model):
    citing: str
    cited: str
    citations: int
    # Observed citations over the number that the category sizes predict.
    lift: float


class BridgePaper(Model):
    paper: str
    title: str
    categories: tuple[str, ...]
    links: int
    score: float


class MissingPaper(Model):
    paper: str
    arxiv_id: str | None
    title: str
    cited_by_library: int
    citation_count: int | None


class MapNode(Model):
    paper: str
    arxiv_id: str | None = None
    title: str = ""
    published: date | None = None
    citation_count: int | None = None
    category: str = ""
    field: str = ""
    community: int = 0
    in_library: bool = False
    seed: bool = False
    retracted: bool = False


class CitationMap(Model):
    nodes: tuple[MapNode, ...]
    # (citing, cited)
    edges: tuple[tuple[str, str], ...]
    # Oldest first.
    main_path: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


class MethodScore(Model):
    method: str
    recall: float
    mrr: float
    # One value for each case, in the order of case_dates.
    recalls: tuple[float, ...] = ()
    reciprocal_ranks: tuple[float, ...] = ()


class ReferenceBenchmark(Model):
    cases: int
    hidden: int
    k: int
    scores: tuple[MethodScore, ...]
    case_dates: tuple[date | None, ...] = ()
