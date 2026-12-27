"""Command line interface. Exit codes: 0 success, 1 fault, 2 wrong usage, 3 partial failure."""

import json
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import BaseModel, ValidationError
from rich.console import Console
from rich.table import Table
from rich.text import Text
from typer.core import TyperGroup

from arxiv_scaled.core.container import BoostMode, Container
from arxiv_scaled.core.errors import ArxivScaledError, ConfigError, NotFoundError
from arxiv_scaled.core.models import (
    Answer,
    IngestReport,
    IngestRequest,
    PaperTable,
    RetrievalOptions,
    SearchHit,
)
from arxiv_scaled.core.optional import require
from arxiv_scaled.evaluation import citation, classaware, classification, scifact, smallmodel
from arxiv_scaled.interfaces import service
from arxiv_scaled.observability.doctor import run_checks
from arxiv_scaled.observability.logs import configure
from arxiv_scaled.research.digest import build_digest, to_markdown, write_digest
from arxiv_scaled.research.exports import export, select_papers
from arxiv_scaled.research.trends import trend_report
from arxiv_scaled.research.watches import Watches


class Boost(StrEnum):
    DEFAULT = "default"
    ON = "on"
    OFF = "off"
    AUTO = "auto"


def _mode(boost: Boost) -> BoostMode:
    modes: dict[Boost, BoostMode] = {
        Boost.DEFAULT: "default",
        Boost.ON: "on",
        Boost.OFF: "off",
        Boost.AUTO: "auto",
    }
    return modes[boost]


class _Errors(TyperGroup):
    """Shows each expected fault in plain words, without a traceback."""

    def invoke(self, ctx: Any) -> Any:
        try:
            return super().invoke(ctx)
        except ArxivScaledError as error:
            _fail(error.fault, error.action)
        except ValidationError as error:
            faults = "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
                for e in error.errors(include_url=False)
            )
            _fail(f"A value is not valid ({faults}).", "Correct the value and run again.")
        except OSError as error:
            _fail(f"A file or network operation failed ({error}).", "Check the path, then retry.")


def _clean(text: str) -> str:
    # Paper text and model output can hold terminal escape codes.
    return "".join(c for c in text if c.isprintable() or c in "\n\t")


def _fail(fault: str, action: str) -> None:
    typer.echo(_clean(f"Error: {fault}\nNext step: {action}"), err=True)
    raise typer.Exit(1)


def _out(text: str = "") -> None:
    Console().print(Text(_clean(text)), soft_wrap=True)


def _note(text: str) -> None:
    Console(stderr=True).print(Text(_clean(text)), soft_wrap=True)


def _table(columns: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    table = Table(*columns)
    for row in rows:
        table.add_row(*(Text(_clean(str("-" if v is None else v))) for v in row))
    Console().print(table)


def _plain(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


def _json(value: Any) -> None:
    typer.echo(json.dumps(_plain(value), default=str, ensure_ascii=True, indent=2))


def make_container() -> Container:
    return Container()


@contextmanager
def _open() -> Iterator[Container]:
    container = make_container()
    configure(container.settings)
    try:
        yield container
    finally:
        container.close()


@contextmanager
def _stop_on_signal() -> Iterator[threading.Event]:
    stop = threading.Event()

    def handle(signum: int, frame: object) -> None:
        if stop.is_set():
            raise KeyboardInterrupt
        _note("Stopping after the current paper. Press Ctrl-C again to stop now.")
        stop.set()

    previous = {s: signal.signal(s, handle) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield stop
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


JsonFlag = Annotated[bool, typer.Option("--json", help="Print JSON.")]
TopK = Annotated[int | None, typer.Option("--top-k", "-k", min=1, max=100)]
Pipeline = Annotated[
    str | None, typer.Option(help="Retrieval stages, for example hybrid,graph,compress.")
]
BoostOption = Annotated[Boost, typer.Option(help="Small-model layer: on, off, or auto.")]


def _group(help: str) -> typer.Typer:
    return typer.Typer(help=help, no_args_is_help=True, cls=_Errors)


app = typer.Typer(
    cls=_Errors,
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
    help="Fetch arXiv papers, search them, and get answers with cited sources.",
)
watch_app = _group("Saved watches that report only new matches.")
threads_app = _group("Conversation threads.")
index_app = _group("Index maintenance.")
dead_app = _group("Papers that failed.")
model_app = _group("Small-model probe and calibration.")
procedure_app = _group("Procedure memory of the small-model layer.")
cite_app = _group("Citation counts, links, and maps.")
eval_app = _group("Benchmarks on public data. They use the network and take a long time.")
for _name, _sub in (
    ("watch", watch_app),
    ("threads", threads_app),
    ("index", index_app),
    ("dead-letter", dead_app),
    ("model", model_app),
    ("procedure", procedure_app),
    ("cite", cite_app),
    ("eval", eval_app),
):
    app.add_typer(_sub, name=_name)


# Ingestion


def _report(report: IngestReport, as_json: bool) -> None:
    if as_json:
        _json(report)
    else:
        _out(
            f"Fetched {report.fetched}. New {report.indexed}, updated {report.updated}, "
            f"skipped {report.skipped}, failed {report.failed}. Chunks {report.chunks}."
        )
        for error in report.errors:
            _note(f"{error.stage}: {error.arxiv_id or ''} {error.message}")
        if report.truncated:
            _note(
                "The run did not reach the end of the query. Run again, or raise --max "
                "(daily job: ARXIV_SCALED_INGEST__MAX_PAPERS)."
            )
    if report.failed or (report.errors and not report.fetched):
        raise typer.Exit(3)


@app.command()
def ingest(
    ids: Annotated[list[str] | None, typer.Argument(help="arXiv IDs.")] = None,
    category: Annotated[list[str] | None, typer.Option("--category", "-c")] = None,
    author: Annotated[list[str] | None, typer.Option("--author")] = None,
    text: Annotated[str | None, typer.Option(help="Words for the arXiv search.")] = None,
    since: Annotated[str | None, typer.Option(help="YYYY-MM-DD")] = None,
    until: Annotated[str | None, typer.Option(help="YYYY-MM-DD")] = None,
    max_papers: Annotated[int | None, typer.Option("--max", min=1, max=10_000)] = None,
    abstract_only: bool = False,
    force: bool = False,
    as_json: JsonFlag = False,
) -> None:
    """Fetch, classify, and index papers."""
    request = IngestRequest(
        arxiv_ids=tuple(service.arxiv_id(i) for i in ids or ()),
        categories=tuple(category or ()),
        authors=tuple(author or ()),
        text=text,
        since=service.day(since),
        until=service.day(until, end=True),
        max_papers=max_papers,
        full_text=False if abstract_only else None,
        force=force,
    )
    with _open() as container, _stop_on_signal() as stop:
        _report(container.pipeline().run(request, stop), as_json)


@app.command()
def daily(as_json: JsonFlag = False) -> None:
    """Run the daily job one time."""
    with _open() as container:
        _report(container.scheduler().run_once(), as_json)


@app.command()
def schedule() -> None:
    """Run the daily job at the configured time until you stop it."""
    with _open() as container, _stop_on_signal() as stop:
        container.scheduler().run_forever(stop)


# Retrieval


def _hits(hits: Sequence[SearchHit], as_json: bool, explain: bool) -> None:
    if as_json:
        return _json(list(hits))
    if not hits:
        return _out("No paper matches. Ingest more papers, or remove a filter.")
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        _out(f"{number}. {chunk.metadata.title} [{chunk.arxiv_id}] score {hit.score:.3f}")
        _out(f"   {chunk.section}: {' '.join(chunk.text.split())[:240]}")
        if explain:
            _out(f"   {service.explain(hit)}")
        if hit.impact and hit.impact.warning:
            _out(f"   {hit.impact.warning}")


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Words and filters, such as cat:cs.LG.")],
    top_k: TopK = None,
    pipeline: Pipeline = None,
    rerank: Annotated[bool | None, typer.Option("--rerank/--no-rerank")] = None,
    explain: Annotated[bool, typer.Option(help="Show the score of each stage.")] = False,
    as_json: JsonFlag = False,
) -> None:
    """Search the indexed papers."""
    with _open() as container:
        options = RetrievalOptions(rerank=rerank)
        hits = service.search(container, query, top_k, options=options, pipeline=pipeline)
        _hits(hits, as_json, explain)


@app.command()
def similar(reference: str, top_k: TopK = None, as_json: JsonFlag = False) -> None:
    """Find papers like one paper."""
    with _open() as container:
        _hits(service.similar(container, reference, top_k or 8), as_json, False)


def _answer(answer: Answer, trace: bool) -> None:
    if answer.abstain_reason:
        _out(f"No answer. {answer.abstain_reason}")
    else:
        _out(answer.text)
    if answer.origin != "evidence":
        source = (
            "the memory of the model, not from a paper"
            if answer.origin == "model_memory"
            else "a calculation"
        )
        _out(f"\nThis answer comes from {source}.")
    for item in answer.citations:
        _out(f"\n[{item.marker}] {item.title} ({item.arxiv_id}) {item.url}")
        _out(f'    "{" ".join(item.quote.split())}"')
        if item.impact and item.impact.warning:
            _out(f"    {item.impact.warning}")
    if answer.support_score is not None:
        _out(f"\nSupported claims: {answer.support_score:.0%}")
    for claim in answer.unsupported_claims:
        _out(f"Removed, no support: {claim}")
    if answer.usage.input_tokens or answer.usage.output_tokens:
        cost = f"{answer.usage.cost_usd:.4f} USD" if answer.usage.cost_known else "unknown"
        used = answer.usage
        _out(f"Tokens: {used.input_tokens} in, {used.output_tokens} out. Cost: {cost}")
    if trace:
        _out("\nTrace:")
        for step in answer.trace:
            mark = "" if step.passed is None else (" [pass]" if step.passed else " [fail]")
            _out(f"- {step.name}{mark}: {step.output} {step.check}".rstrip())
        if not answer.trace:
            for text in answer.steps:
                _out(f"- {text}")


def _ask(
    container: Container,
    question: str,
    session: str | None,
    top_k: int | None,
    pipeline: str | None,
    boost: Boost,
    progress: bool,
) -> Answer:
    request = service.ask_request(container, question, session, top_k)
    agent = service.agent_for(container, pipeline, _mode(boost)).agent()
    events = agent.stream(request)
    try:
        for event in events:
            if event.kind == "step" and progress:
                _note(f"... {event.text}")
            elif event.kind == "answer" and event.answer:
                return event.answer
    finally:
        close = getattr(events, "close", None)
        if close:
            close()
    raise ConfigError("The agent ended without an answer.", "Run the command again.")


@app.command()
def ask(
    question: str,
    top_k: TopK = None,
    thread: Annotated[str | None, typer.Option(help="Conversation thread name.")] = None,
    pipeline: Pipeline = None,
    boost: BoostOption = Boost.DEFAULT,
    trace: Annotated[bool, typer.Option(help="Show each step of the answer.")] = False,
    as_json: JsonFlag = False,
) -> None:
    """Answer a question with cited sources."""
    with _open() as container:
        answer = _ask(container, question, thread, top_k, pipeline, boost, not as_json)
        _json(answer) if as_json else _answer(answer, trace)


@app.command()
def chat(
    thread: str = "chat", pipeline: Pipeline = None, boost: BoostOption = Boost.DEFAULT
) -> None:
    """Ask more than one question in one thread. An empty line ends the chat."""
    with _open() as container:
        while True:
            question = typer.prompt("you", default="", show_default=False).strip()
            if not question:
                break
            try:
                _answer(_ask(container, question, thread, None, pipeline, boost, True), False)
            except ArxivScaledError as error:
                # One bad question must not end the chat.
                _note(f"Error: {error.fault}\nNext step: {error.action}")


def _paper_table(table: PaperTable, as_json: bool) -> None:
    if as_json:
        return _json(table)
    for aspect, row in zip(table.aspects, table.rows, strict=True):
        _out(f"\n== {aspect} ==")
        for title, cell in zip(table.titles, row, strict=True):
            _out(f"{title}: {cell.text}")
    for item in table.citations:
        _out(f"[{item.marker}] {item.arxiv_id} {item.url}")


@app.command()
def compare(
    references: list[str], boost: BoostOption = Boost.DEFAULT, as_json: JsonFlag = False
) -> None:
    """Compare two to six papers in a table with citations."""
    with _open() as container:
        _paper_table(service.compare(container, references, _mode(boost)), as_json)


@app.command()
def summarize(reference: str, as_json: JsonFlag = False) -> None:
    """Summarize one paper with citations."""
    with _open() as container:
        _paper_table(service.compare(container, [reference]), as_json)


@app.command()
def paper(reference: str) -> None:
    """Show the stored record of one paper as JSON."""
    with _open() as container:
        _json(service.get_paper(container, reference))


@app.command()
def research(question: str, pipeline: Pipeline = None, as_json: JsonFlag = False) -> None:
    """Write a cited report on a research question."""
    with _open() as container:
        report = service.agent_for(container, pipeline).researcher().research(question)
        if as_json:
            return _json(report)
        _out(report.question)
        for section in report.sections:
            _out(f"\n== {section.heading} ==\n{section.text}")
        if report.conflicts:
            _out("\nPossible disagreements (a word rule found these, so read both):")
            for c in report.conflicts:
                _out(f"- [{c.first_marker}] {c.first}\n  [{c.second_marker}] {c.second}")
        for item in report.citations:
            _out(f"[{item.marker}] {item.title} ({item.arxiv_id}) {item.url}")


@app.command()
def compose(
    cases: Annotated[Path, typer.Argument(help="JSON lines with question, relevant, split.")],
    save: Annotated[Path | None, typer.Option(help="Write the best profile to this file.")] = None,
    as_json: JsonFlag = False,
) -> None:
    """Find the best retrieval pipeline on a development set."""
    with _open() as container:
        composer = container.composer()
        report = composer.compose(composer.load_cases(cases))
        if save:
            composer.save(report, save)
        if as_json:
            return _json(report)
        _table(
            ("Pipeline", "Score", "Answer retention", "Fault"),
            [
                ("+".join(t.stages), f"{t.score:.4f}", t.answer_retention, t.error)
                for t in report.tried
            ],
        )
        _out(f"Best: {'+'.join(report.best.stages)} on {report.cases} cases.")
        if save:
            _out(f"Saved to {save}. Copy its lines into .env to use it.")


# Research features


@app.command()
def digest(
    topics: Annotated[list[str] | None, typer.Argument()] = None,
    days: Annotated[int | None, typer.Option(min=1)] = None,
    limit: Annotated[int, typer.Option(min=1, max=100)] = 10,
    output: Annotated[Path | None, typer.Option(help="Folder for the files.")] = None,
    as_json: JsonFlag = False,
) -> None:
    """Write a Markdown and an HTML digest for each topic."""
    with _open() as container:
        wanted = topics or list(container.settings.research.topics)
        if not wanted:
            raise ConfigError(
                "There is no digest topic.",
                "Give a topic, or set ARXIV_SCALED_RESEARCH__TOPICS.",
            )
        written = []
        for topic in wanted:
            result = build_digest(container, topic, days, limit)
            written += write_digest(container, result, output)
            if not as_json:
                _out(to_markdown(result))
        if as_json:
            return _json([str(p) for p in written])
        for path in written:
            _note(f"Wrote {path}")


@app.command()
def trends(
    days: Annotated[int, typer.Option(min=2)] = 28,
    bucket_days: Annotated[int, typer.Option(min=1)] = 7,
    top: Annotated[int, typer.Option(min=1, max=100)] = 10,
    as_json: JsonFlag = False,
) -> None:
    """Show categories and terms that rise or fall, as a share of all papers."""
    with _open() as container:
        report = trend_report(container, days, bucket_days, top)
        if as_json:
            return _json(asdict(report))
        _out(f"Papers: {report.earlier_papers} earlier, {report.recent_papers} recent.")
        if not (report.earlier_papers and report.recent_papers):
            return _out(
                "A trend needs papers in both halves of the window. "
                "Ingest newer or older papers, or change --days."
            )
        for title, rows in (("Rising", report.rising), ("Falling", report.falling)):
            _out(title)
            _table(
                ("Kind", "Name", "Earlier share", "Recent share", "z"),
                [
                    (
                        t.kind,
                        t.name,
                        f"{t.earlier_share:.1%}",
                        f"{t.recent_share:.1%}",
                        f"{t.z:.2f}",
                    )
                    for t in rows
                ],
            )


@app.command("export")
def export_command(
    ids: Annotated[list[str] | None, typer.Argument()] = None,
    format: Annotated[str, typer.Option(help="bibtex, ris, or csl")] = "bibtex",
    query: Annotated[str, typer.Option(help="Export the papers that this search finds.")] = "",
    limit: Annotated[int, typer.Option(min=1, max=1000)] = 50,
    output: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Export papers to BibTeX, RIS, or CSL-JSON."""
    with _open() as container:
        text = export(select_papers(container, ids or (), query, limit), format)
        if output:
            output.write_bytes(text.encode("utf-8"))
            _note(f"Wrote {output}")
        else:
            # Bytes keep the CRLF ends of RIS and do not depend on the console code page.
            typer.echo(text.encode("utf-8"), nl=False)


@app.command()
def classify(
    reference: Annotated[str, typer.Argument()] = "",
    title: str = "",
    abstract: str = "",
    as_json: JsonFlag = False,
) -> None:
    """Classify a stored paper, or a title and an abstract."""
    with _open() as container:
        labels = service.classify(container, reference, title, abstract)
        if as_json:
            return _json(list(labels))
        if not labels:
            return _out("No label reached the minimum score.")
        _table(
            ("Label", "Score", "Method"), [(c.label, f"{c.score:.3f}", c.method) for c in labels]
        )


@app.command("train-classifier")
def train_classifier(name: str = "linear", as_json: JsonFlag = False) -> None:
    """Train a classifier on the primary categories of the stored papers."""
    with _open() as container:
        result = service.train_classifier(container, name)
        if as_json:
            return _json(result)
        for key, value in result.items():
            _out(f"{key}: {value:.3f}")


@watch_app.command("add")
def watch_add(name: str, query: str) -> None:
    """Save a watch. The query takes words and filters."""
    with _open() as container:
        Watches(container).add(name, query)
        _out(f"Saved the watch '{name}'.")


@watch_app.command("list")
def watch_list(as_json: JsonFlag = False) -> None:
    with _open() as container:
        found = Watches(container).queries()
        _json(found) if as_json else _table(("Name", "Query"), list(found.items()))


@watch_app.command("remove")
def watch_remove(name: str) -> None:
    with _open() as container:
        Watches(container).remove(name)
        _out(f"Removed the watch '{name}'.")


@watch_app.command("run")
def watch_run(
    name: Annotated[str, typer.Argument(help="Empty means all watches.")] = "",
    as_json: JsonFlag = False,
) -> None:
    """Show the matches that are new since the last run."""
    with _open() as container:
        watches = Watches(container)
        results = {n: watches.run(n) for n in ([name] if name else watches.queries())}
        if as_json:
            return _json(results)
        for watch, papers in results.items():
            _out(f"{watch}: {len(papers)} new")
            for found in papers:
                _out(f"  {found.arxiv_id} {found.title}")


@threads_app.command("list")
def threads_list(as_json: JsonFlag = False) -> None:
    with _open() as container:
        found = container.memory().sessions()
        if as_json:
            return _json(found)
        for name in found:
            _out(name)


@threads_app.command("show")
def threads_show(name: str, limit: int = 20) -> None:
    with _open() as container:
        for turn in container.memory().history(name, limit):
            _out(f"{turn.role}: {turn.content}")


@threads_app.command("delete")
def threads_delete(name: str) -> None:
    with _open() as container:
        count = container.memory().clear(name)
        if not count:
            raise NotFoundError(f"There is no thread '{name}'.", "Run: arxiv-scaled threads list")
        _out(f"Deleted {count} turns.")


# Index and failed papers


@index_app.command("stats")
def index_stats(as_json: JsonFlag = False) -> None:
    with _open() as container:
        stats = container.maintenance().stats()
        if as_json:
            return _json(stats)
        for key, value in stats.model_dump().items():
            _out(f"{key}: {value}")


@index_app.command("check")
def index_check(as_json: JsonFlag = False) -> None:
    """Exit code 1 means that the two indexes do not agree."""
    with _open() as container:
        report = container.maintenance().check()
        if as_json:
            _json(report)
        else:
            _out(
                f"Missing in the vector index: {len(report.missing_in_vector)}. "
                f"Missing in the text index: {len(report.missing_in_lexical)}."
            )
        if not report.consistent:
            _note("Next step: arxiv-scaled index rebuild")
            raise typer.Exit(1)


@index_app.command("rebuild")
def index_rebuild() -> None:
    with _open() as container:
        _out(f"Rebuilt {container.maintenance().rebuild()} chunks.")


@index_app.command("snapshot")
def index_snapshot(path: Path) -> None:
    with _open() as container:
        _out(f"Wrote {container.maintenance().export_snapshot(path)} chunks to {path}.")


@index_app.command("restore")
def index_restore(path: Path) -> None:
    with _open() as container:
        _out(f"Restored {container.maintenance().import_snapshot(path)} chunks.")


@index_app.command("duplicates")
def index_duplicates(threshold: float | None = None, as_json: JsonFlag = False) -> None:
    with _open() as container:
        pairs = container.maintenance().duplicates(threshold)
        if as_json:
            return _json(pairs)
        _table(("First", "Second", "Similarity"), [tuple(p.model_dump().values()) for p in pairs])


@dead_app.command("list")
def dead_list(as_json: JsonFlag = False) -> None:
    with _open() as container:
        records = container.state().list_failed()
        if as_json:
            return _json(records)
        _table(
            ("ID", "Status", "Tries", "Fault"),
            [(r.paper.arxiv_id, r.status, r.attempts, r.error) for r in records],
        )


@dead_app.command("retry")
def dead_retry(
    max_papers: Annotated[int | None, typer.Option("--max", min=1)] = None,
    as_json: JsonFlag = False,
) -> None:
    with _open() as container, _stop_on_signal() as stop:
        request = IngestRequest(retry_failed=True, max_papers=max_papers)
        _report(container.pipeline().run(request, stop), as_json)


# Small model


@model_app.command("probe")
def model_probe(refresh: bool = False, as_json: JsonFlag = False) -> None:
    """Measure what the small model can do."""
    with _open() as container:
        profile = container.reasoner().probe(refresh)
        if as_json:
            return _json(profile)
        for key, value in profile.model_dump().items():
            _out(f"{key}: {value}")
        _out(f"path: {'plain' if profile.strong else 'assisted'}")


@model_app.command("escalations")
def model_escalations() -> None:
    with _open() as container:
        _json(container.reasoner().escalations())


@model_app.command("calibrate")
def model_calibrate(path: Path) -> None:
    """Set the threshold from JSON lines such as {"support": 0.7, "correct": true}."""
    with _open() as container:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
            rows = [json.loads(line) for line in lines if line.strip()]
            examples = [(float(r["support"]), bool(r["correct"])) for r in rows]
        except (ValueError, KeyError, TypeError) as error:
            raise ConfigError(
                f"The file {path} is not a set of examples ({type(error).__name__}).",
                'Write one object per line with "support" and "correct".',
            ) from error
        _out(f"Threshold: {container.reasoner().calibrate(examples):.3f}")


@procedure_app.command("list")
def procedure_list(as_json: JsonFlag = False) -> None:
    """A 'checked' procedure was learned. It is not used until you approve it."""
    with _open() as container:
        found = container.reasoner().procedures()
        if as_json:
            return _json(found)
        _table(
            ("ID", "Source", "Name", "Applies when"),
            [(p.procedure_id, p.source, p.name, p.applies_when) for p in found],
        )


@procedure_app.command("add")
def procedure_add(name: str, applies_when: str, steps: str) -> None:
    with _open() as container:
        added = container.reasoner().add_procedure(name, applies_when, steps)
        _out(f"Added {added.procedure_id}.")


def _procedure_change(procedure_id: str, approve: bool) -> None:
    with _open() as container:
        reasoner = container.reasoner()
        change = reasoner.approve_procedure if approve else reasoner.remove_procedure
        if not change(procedure_id):
            raise NotFoundError(
                f"No procedure {procedure_id} can be {'approved' if approve else 'deleted'}.",
                "Run: arxiv-scaled procedure list",
            )
        _out(f"{'Approved' if approve else 'Deleted'} {procedure_id}.")


@procedure_app.command("approve")
def procedure_approve(procedure_id: str) -> None:
    _procedure_change(procedure_id, True)


@procedure_app.command("delete")
def procedure_delete(procedure_id: str) -> None:
    _procedure_change(procedure_id, False)


# Citations


def _nodes(title: str, nodes: Sequence[Any]) -> None:
    _out(f"{title}: {len(nodes)}")
    _table(
        ("ID", "Citations", "Title"),
        [(n.arxiv_id or n.paper, n.citation_count, n.title) for n in nodes],
    )


@cite_app.command("sync")
def cite_sync(
    ids: Annotated[list[str] | None, typer.Argument()] = None,
    force: bool = False,
    as_json: JsonFlag = False,
) -> None:
    """Get or refresh citation data from OpenAlex."""
    with _open() as container:
        result = container.citations().sync(ids or None, force)
        if as_json:
            return _json(result)
        _out(
            f"Requested {result.requested}, found {result.found}, references "
            f"{result.references}, credits {result.credits_used}."
        )
        if result.stopped:
            _note(result.stopped)
            raise typer.Exit(3)


@cite_app.command("counts")
def cite_counts(ids: list[str], as_json: JsonFlag = False) -> None:
    with _open() as container:
        found = container.citations().impacts([service.arxiv_id(i) for i in ids])
        if as_json:
            return _json(found)
        if not found:
            return _out("No citation data. Run: arxiv-scaled cite sync")
        _table(
            ("ID", "Citations", "As of", "Percentile", "Per year", "Retracted"),
            [
                (
                    i.arxiv_id,
                    i.citation_count,
                    i.as_of,
                    i.percentile,
                    i.citations_per_year,
                    i.retracted,
                )
                for i in found.values()
            ],
        )


@cite_app.command("refs")
def cite_refs(reference: str, as_json: JsonFlag = False) -> None:
    """Show the references of a paper and the papers that cite it."""
    with _open() as container:
        found = service.references(container, reference)
        if as_json:
            return _json(found)
        _nodes("References", found["references"])
        _nodes("Cited by", found["cited_by"])


@cite_app.command("matrix")
def cite_matrix(as_json: JsonFlag = False) -> None:
    """Citations between categories. Lift above 1 means more than size predicts."""
    with _open() as container:
        flows = container.citations().category_flows()
        if as_json:
            return _json(flows)
        _table(
            ("Citing", "Cited", "Citations", "Lift"),
            [(f.citing, f.cited, f.citations, f"{f.lift:.2f}") for f in flows],
        )


@cite_app.command("related")
def cite_related(reference: str, top_k: int = 10, as_json: JsonFlag = False) -> None:
    with _open() as container:
        found = container.citations().related(service.arxiv_id(reference), top_k)
        if as_json:
            return _json(found)
        _table(
            ("ID", "Score", "Direct", "Title"),
            [(r.arxiv_id, f"{r.score:.3f}", r.direct, r.title) for r in found],
        )


@cite_app.command("bridges")
def cite_bridges(top_k: int = 10) -> None:
    with _open() as container:
        _json(container.citations().bridge_papers(top_k))


@cite_app.command("missing")
def cite_missing(
    min_citers: int = 2,
    top_k: int = 20,
    fetch: Annotated[int, typer.Option("--ingest", help="Ingest this many of them.")] = 0,
    as_json: JsonFlag = False,
) -> None:
    """Papers that your library cites often but does not hold."""
    with _open() as container:
        library = container.citations()
        if fetch:
            return _report(library.ingest_missing(fetch, min_citers), as_json)
        found = library.missing_papers(min_citers, top_k)
        if as_json:
            return _json(found)
        _table(
            ("ID", "Cited by library", "Citations", "Title"),
            [(m.arxiv_id or m.paper, m.cited_by_library, m.citation_count, m.title) for m in found],
        )


def _contexts(found: Sequence[Any], as_json: bool) -> None:
    if as_json:
        return _json(list(found))
    if not found:
        return _out("No citation sentence was found.")
    for item in found:
        _out(f"{item.citing} [{item.purpose}] {item.section}: {item.sentence}")


@cite_app.command("why")
def cite_why(citing: str, cited: str, as_json: JsonFlag = False) -> None:
    """Show the sentences in which paper A cites paper B."""
    with _open() as container:
        _contexts(container.citations().why_cites(citing, cited), as_json)


@cite_app.command("said")
def cite_said(cited: str, as_json: JsonFlag = False) -> None:
    """Show what mapped papers say about one paper."""
    with _open() as container:
        _contexts(container.citations().said_about(cited), as_json)


@cite_app.command("map-refs")
def cite_map_refs(reference: str) -> None:
    """Read the PDF of one paper and link each citation sentence to its reference."""
    with _open() as container:
        _json(container.citations().map_references(service.arxiv_id(reference)))


@cite_app.command("map")
def cite_map(
    seeds: list[str],
    output: Annotated[Path | None, typer.Option(help="Default: in the data folder.")] = None,
    backward: Annotated[int, typer.Option(min=0, max=3)] = 1,
    forward: Annotated[int, typer.Option(min=0, max=3)] = 1,
    max_nodes: Annotated[int, typer.Option(min=1, max=2000)] = 200,
    max_credits: Annotated[int, typer.Option(min=0)] = 20,
) -> None:
    """Build the interactive citation map."""
    with _open() as container:
        built = service.build_map(container, seeds, backward, forward, max_nodes, max_credits)
        target = output or container.settings.data_dir / "citation-map"
        for path in container.citations().export_map(built, target):
            _out(f"Wrote {path}")
        for note in built.notes:
            _note(note)


@cite_app.command("benchmark")
def cite_benchmark(k: int = 20, hidden_share: float = 0.2, seed: int = 0) -> None:
    """Hide references, then measure which method finds them again."""
    with _open() as container:
        _json(container.citations().benchmark(k, hidden_share, seed))


# Servers


@app.command()
def serve(host: str | None = None, port: int | None = None) -> None:
    """Start the HTTP API."""
    import uvicorn

    from arxiv_scaled.interfaces.api import create_app

    with _open() as container:
        api = container.settings.api
        api.host, api.port = host or api.host, port or api.port
        application = create_app(container)
        uvicorn.run(application, host=api.host, port=api.port, log_config=None)


@app.command()
def ui(port: Annotated[int, typer.Option(min=1, max=65535)] = 8501) -> None:
    """Start the Streamlit page on this computer."""
    require("streamlit", "ui")
    script = Path(__file__).with_name("ui.py")
    command = [sys.executable, "-m", "streamlit", "run", str(script)]
    command += ["--server.address", "127.0.0.1", "--server.port", str(port)]
    command += ["--browser.gatherUsageStats", "false", "--server.showEmailPrompt", "false"]
    raise typer.Exit(subprocess.call(command))  # noqa: S603 - no user text in the command


@app.command()
def mcp() -> None:
    """Start the MCP server on stdio."""
    from arxiv_scaled.interfaces.mcp_server import create_server

    with _open() as container:
        create_server(container).run()


@app.command()
def doctor(as_json: JsonFlag = False) -> None:
    """Check the local setup."""
    with _open() as container:
        checks = run_checks(container)
        if as_json:
            _json([asdict(c) for c in checks])
        else:
            _table(
                ("Check", "Result", "Detail"),
                [(c.name, "ok" if c.ok else "FAIL", c.detail) for c in checks],
            )
        if not all(c.ok for c in checks):
            raise typer.Exit(1)


# Evaluation

WorkOption = Annotated[
    Path | None, typer.Option(help="Folder for data and resume files. Default: data_dir/eval.")
]
OutputOption = Annotated[Path, typer.Option(help="Folder for the result files.")]
Seed = Annotated[int, typer.Option()]
_RESULTS = Path("benchmarks/results")


def _evaluate(
    name: str,
    bench: Callable[..., Path],
    work: Path | None,
    output: Path,
    seed: int,
    **options: int,
) -> None:
    with _open() as container:
        settings = container.settings
    # The command in the result file has no local paths.
    flags = "".join(f" --{key.replace('_', '-')} {value}" for key, value in options.items())
    path = bench(
        settings,
        work or settings.data_dir / "eval",
        output,
        f"arxiv-scaled eval {name} --seed {seed}{flags}",
        seed=seed,
        progress=_note,
        **options,
    )
    _out(f"Wrote {path}")


@eval_app.command("retrieval")
def eval_retrieval(
    work: WorkOption = None,
    output: OutputOption = _RESULTS,
    seed: Seed = 0,
    dev_cases: Annotated[int, typer.Option(min=0)] = 60,
    budget: Annotated[int, typer.Option(min=1, max=200)] = 8,
) -> None:
    """Retrieval methods and the composer on BEIR SciFact."""
    _evaluate("retrieval", scifact.run, work, output, seed, dev_cases=dev_cases, budget=budget)


@eval_app.command("classifier")
def eval_classifier(
    work: WorkOption = None, output: OutputOption = _RESULTS, seed: Seed = 0
) -> None:
    """Three classifiers on arXiv abstracts, split by date."""
    _evaluate("classifier", classification.run, work, output, seed)


@eval_app.command("small-model")
def eval_small_model(
    work: WorkOption = None,
    output: OutputOption = _RESULTS,
    seed: Seed = 0,
    claims: Annotated[int, typer.Option(min=0, help="Test claims. 0 is a time trial.")] = 100,
    calibration: Annotated[int, typer.Option(min=1)] = 40,
) -> None:
    """Claim verification with a small Ollama model: closed-book, plain RAG, boost."""
    _evaluate(
        "small-model", smallmodel.run, work, output, seed, claims=claims, calibration=calibration
    )


@eval_app.command("class-aware")
def eval_class_aware(
    work: WorkOption = None, output: OutputOption = _RESULTS, seed: Seed = 0
) -> None:
    """The class-aware boost, off against on."""
    _evaluate("class-aware", classaware.run, work, output, seed)


@eval_app.command("citation")
def eval_citation(
    work: WorkOption = None,
    output: OutputOption = _RESULTS,
    seed: Seed = 0,
    credits: Annotated[int, typer.Option(min=1, help="OpenAlex credits for each day.")] = 300,
) -> None:
    """Reference prediction and citation-aware search with OpenAlex data."""
    _evaluate("citation", citation.run, work, output, seed, credits=credits)
