"""Streamlit page. Paper text and model output are untrusted, so they are always escaped."""

import base64
import re
from dataclasses import asdict

import streamlit as st

from arxiv_scaled.core.container import BoostMode, Container
from arxiv_scaled.core.errors import ArxivScaledError, ConfigError
from arxiv_scaled.core.models import (
    Answer,
    Citation,
    DevCase,
    IngestRequest,
    RetrievalOptions,
    SearchFilter,
)
from arxiv_scaled.interfaces import service
from arxiv_scaled.observability.logs import configure
from arxiv_scaled.research.digest import build_digest, to_html, to_markdown
from arxiv_scaled.research.exports import FORMATS, export, select_papers
from arxiv_scaled.research.trends import trend_report

_SPECIAL = re.compile(r"([\\`*_{}\[\]()<>#+\-.!|~$:])")
_MARKER = re.compile(r"\\\[(\d+)\\\]")


def escape(text: str) -> str:
    return _SPECIAL.sub(r"\\\1", text)


def arxiv_url(url: str) -> str:
    safe = url.startswith("https://arxiv.org/") and not set(url) & set(' ()<>"')
    return url if safe else ""


# Turns each [n] of a cited passage into a link.
def linked(text: str, citations: tuple[Citation, ...]) -> str:
    urls = {str(c.marker): arxiv_url(c.url) for c in citations}

    def link(match: re.Match[str]) -> str:
        url = urls.get(match[1])
        return f"[\\[{match[1]}\\]]({url})" if url else match[0]

    return _MARKER.sub(link, escape(text))


@st.cache_resource
def load_container() -> Container:
    container = Container()
    configure(container.settings)
    return container


def show_citations(citations: tuple[Citation, ...]) -> None:
    for item in citations:
        url = arxiv_url(item.url)
        title = escape(f"[{item.marker}] {item.title} ({item.arxiv_id})")
        st.markdown(f"[{title}]({url})" if url else title)
        st.text(item.quote)
        if item.impact and item.impact.warning:
            st.warning(item.impact.warning)


def show_answer(answer: Answer) -> None:
    if answer.abstain_reason:
        st.info(escape(f"No answer. {answer.abstain_reason}"))
    else:
        st.markdown(linked(answer.text, answer.citations))
    if answer.origin != "evidence":
        source = "the memory of the model" if answer.origin == "model_memory" else "a calculation"
        st.warning(f"This answer comes from {source}, not from a paper.")
    if answer.support_score is not None:
        st.caption(f"Supported claims: {answer.support_score:.0%}")
    for claim in answer.unsupported_claims:
        st.caption(escape(f"Removed, no support: {claim}"))
    show_citations(answer.citations)
    if answer.trace or answer.steps:
        with st.expander("Step trace"):
            for step in answer.trace:
                mark = {None: "", True: " (pass)", False: " (fail)"}[step.passed]
                st.text(f"{step.name}{mark}: {step.output} {step.check}")
            if not answer.trace:
                st.text("\n".join(answer.steps))


def ask_page(container: Container, pipeline: list[str], boost: BoostMode) -> None:
    thread = st.text_input("Thread", value="ui", max_chars=100)
    question = st.text_area("Question", max_chars=4000)
    if st.button("Ask") and question:
        request = service.ask_request(container, question, thread or None)
        agent = service.agent_for(container, pipeline, boost).agent()
        answer = None
        with st.status("Working", expanded=True) as status:
            for event in agent.stream(request):
                if event.kind == "step":
                    st.text(event.text)
                elif event.answer:
                    answer = event.answer
            status.update(label="Done", state="complete", expanded=False)
        st.session_state["answer"] = answer
    if answer := st.session_state.get("answer"):
        show_answer(answer)


def search_page(container: Container, pipeline: list[str]) -> None:
    query = st.text_input("Query", max_chars=4000)
    left, middle, right = st.columns(3)
    categories = left.text_input("Categories", placeholder="cs.LG, cs.CL")
    author = middle.text_input("Author")
    top_k = int(right.number_input("Results", 1, 100, 8))
    after = left.text_input("Published after", placeholder="YYYY-MM-DD")
    before = middle.text_input("Published before", placeholder="YYYY-MM-DD")
    rerank = right.checkbox("Rerank")
    if not (st.button("Search") and query):
        return
    filter = SearchFilter(
        categories=tuple(c.strip() for c in categories.split(",") if c.strip()),
        authors=(author,) if author else (),
        published_after=service.day(after),
        published_before=service.day(before, end=True),
    )
    options = RetrievalOptions(rerank=rerank or None)
    hits = service.search(container, query, top_k, filter, options, pipeline)
    if not hits:
        st.info("No paper matches. Ingest more papers, or remove a filter.")
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        st.subheader(escape(f"{number}. {chunk.metadata.title} [{chunk.arxiv_id}]"))
        st.text(chunk.text[:1200])
        if url := arxiv_url(chunk.metadata.url):
            st.link_button("Open on arXiv", url)
        if hit.impact and hit.impact.warning:
            st.warning(hit.impact.warning)
        with st.expander(f"Score {hit.score:.3f}"):
            st.text(service.explain(hit))


def research_page(container: Container, pipeline: list[str]) -> None:
    question = st.text_area("Research question", max_chars=4000)
    if st.button("Research") and question:
        with st.spinner("Searching and writing"):
            researcher = service.agent_for(container, pipeline).researcher()
            report = researcher.research(question)
        for section in report.sections:
            st.subheader(escape(section.heading))
            st.markdown(linked(section.text, report.citations))
        if report.conflicts:
            st.subheader("Possible disagreements")
            st.caption("A word rule found these. Read both sources.")
            for c in report.conflicts:
                st.text(f"[{c.first_marker}] {c.first}\n[{c.second_marker}] {c.second}")
        show_citations(report.citations)

    st.subheader("Auto-compose a pipeline")
    lines = st.text_area("Development cases, one JSON object on each line")
    if st.button("Compose") and lines.strip():
        cases = [DevCase.model_validate_json(x) for x in lines.splitlines() if x.strip()]
        with st.spinner("Running pipelines"):
            result = container.composer().compose(cases)
        st.success(f"Best: {'+'.join(result.best.stages)}")
        st.dataframe(
            [
                {"pipeline": "+".join(t.stages), "score": t.score, "fault": t.error}
                for t in result.tried
            ]
        )


def digest_page(container: Container) -> None:
    topic = st.text_input("Topic", max_chars=200)
    days = int(st.number_input("Days", 1, 365, container.settings.research.digest_days))
    if st.button("Build digest") and topic:
        digest = build_digest(container, topic, days)
        st.markdown(to_markdown(digest))
        st.download_button("Download Markdown", to_markdown(digest), "digest.md")
        st.download_button("Download HTML", to_html(digest), "digest.html")


def trends_page(container: Container) -> None:
    days = int(st.number_input("Window in days", 2, 3650, 28))
    bucket = int(st.number_input("Bucket in days", 1, 365, 7))
    report = trend_report(container, days, bucket)
    st.caption(f"Papers: {report.earlier_papers} earlier, {report.recent_papers} recent.")
    st.bar_chart(
        {"period": [v[0] for v in report.volume], "papers": [v[1] for v in report.volume]},
        x="period",
        y="papers",
    )
    for title, rows in (("Rising", report.rising), ("Falling", report.falling)):
        st.subheader(title)
        st.dataframe([asdict(t) for t in rows])


def citations_page(container: Container) -> None:
    library = container.citations()
    paper = st.text_input("arXiv ID", max_chars=64)
    other = st.text_input("Second arXiv ID, for 'Why A cites B'", max_chars=64)
    columns = st.columns(4)
    if columns[0].button("Refresh counts"):
        result = library.sync([service.arxiv_id(paper)] if paper else None, force=bool(paper))
        st.info(f"Found {result.found} of {result.requested}. Credits {result.credits_used}.")
        if result.stopped:
            st.warning(escape(result.stopped))
    if columns[1].button("References and cited-by") and paper:
        for title, nodes in service.references(container, paper).items():
            st.subheader(title.replace("_", " "))
            st.dataframe([n.model_dump(mode="json") for n in nodes])
        for item in library.impacts([service.arxiv_id(paper)]).values():
            st.text(f"Citations: {item.citation_count} (as of {item.as_of})")
            if item.warning:
                st.warning(item.warning)
    if columns[2].button("Related") and paper:
        st.dataframe([r.model_dump() for r in library.related(service.arxiv_id(paper))])
    if columns[3].button("Why A cites B") and paper and other:
        found = library.why_cites(paper, other)
        if not found:
            st.info("No citation sentence was found.")
        for context in found:
            st.text(f"[{context.purpose}] {context.section}: {context.sentence}")
    if st.button("Category matrix"):
        st.dataframe([f.model_dump() for f in library.category_flows()])
    if st.button("Missing papers"):
        st.dataframe([m.model_dump() for m in library.missing_papers()])
    if st.button("Build citation map") and paper:
        built = service.build_map(container, [paper])
        for note in built.notes:
            st.warning(escape(note))
        page = service.map_html(container, built)
        # A data URL has its own origin, so the map script cannot reach this app.
        data = base64.b64encode(page.encode("utf-8")).decode("ascii")
        st.iframe(f"data:text/html;base64,{data}", height=700)
        st.download_button("Download map", page, "citation-map.html")


def library_page(container: Container) -> None:
    state = container.state()
    st.metric("Papers", state.count_papers())
    st.metric("Chunks", container.vector_store().count())
    st.dataframe(state.count_by_category())
    st.subheader("Ingest")
    ids = st.text_input("arXiv IDs, separated by spaces. Empty means the daily window.")
    if st.button("Ingest"):
        request = IngestRequest(arxiv_ids=tuple(service.arxiv_id(i) for i in ids.split()))
        with st.spinner("Ingesting"):
            report = container.pipeline().run(request)
        st.success(f"New {report.indexed}, updated {report.updated}, failed {report.failed}.")
        for error in report.errors:
            st.text(f"{error.stage}: {error.arxiv_id or ''} {error.message}")
    st.subheader("Recent runs")
    st.dataframe([r.model_dump(mode="json", exclude={"errors"}) for r in state.list_runs()])
    st.subheader("Failed papers")
    st.dataframe(
        [
            {"id": r.paper.arxiv_id, "fault": r.error, "tries": r.attempts}
            for r in state.list_failed()
        ]
    )
    st.subheader("Export")
    format = st.selectbox("Format", list(FORMATS))
    st.download_button(
        "Download", export(select_papers(container, limit=1000), format), f"papers.{format}"
    )


def model_page(container: Container) -> None:
    reasoner = container.reasoner()
    if st.button("Probe the model"):
        with st.spinner("Measuring"):
            profile = reasoner.probe()
        st.json(profile.model_dump(mode="json"))
    st.subheader("Procedure memory")
    st.caption("A 'checked' procedure was learned. It is not used until you approve it.")
    with st.form("procedure", clear_on_submit=True):
        name = st.text_input("Name", max_chars=100)
        applies = st.text_input("Applies when", max_chars=500)
        steps = st.text_area("Steps", max_chars=2000)
        if st.form_submit_button("Add") and name and applies and steps:
            reasoner.add_procedure(name, applies, steps)
    for item in reasoner.procedures():
        st.text(f"{item.name} ({item.source})\n{item.applies_when}\n{item.steps}")
        left, right = st.columns(2)
        if item.source == "checked" and left.button("Approve", key=f"a{item.procedure_id}"):
            reasoner.approve_procedure(item.procedure_id)
            st.rerun()
        if right.button("Delete", key=f"d{item.procedure_id}"):
            reasoner.remove_procedure(item.procedure_id)
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="arxiv-scaled", layout="wide")
    st.title("arxiv-scaled")
    try:
        container = load_container()
        page = st.sidebar.radio(
            "Page",
            [
                "Ask",
                "Search",
                "Research",
                "Digest",
                "Trends",
                "Citations",
                "Library",
                "Small model",
            ],
        )
        pipeline = st.sidebar.multiselect(
            "Retrieval pipeline (empty uses the settings)",
            container.registry.names("strategy"),
        )
        # "hybrid" is a search stage, so it goes first when both are chosen.
        pipeline.sort(key=lambda name: name != "hybrid")
        modes: dict[str, BoostMode] = {
            "Settings": "default",
            "Automatic": "auto",
            "On": "on",
            "Off": "off",
        }
        boost = modes[st.sidebar.radio("Small-model boost", list(modes))]
        if page == "Ask":
            ask_page(container, pipeline, boost)
        elif page == "Search":
            search_page(container, pipeline)
        elif page == "Research":
            research_page(container, pipeline)
        elif page == "Digest":
            digest_page(container)
        elif page == "Trends":
            trends_page(container)
        elif page == "Citations":
            citations_page(container)
        elif page == "Library":
            library_page(container)
        else:
            model_page(container)
    except ArxivScaledError as error:
        st.error(escape(f"{error.fault} Next step: {error.action}"))
    except ValueError as error:
        # Pydantic faults from a form value.
        fault = ConfigError(f"A value is not valid ({error}).", "Correct it and try again.")
        st.error(escape(str(fault)))


if __name__ == "__main__":
    main()
