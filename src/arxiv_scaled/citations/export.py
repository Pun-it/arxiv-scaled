import csv
from collections.abc import Iterable, Sequence
from importlib import resources
from pathlib import Path

import networkx as nx

from arxiv_scaled.core.models import CitationMap


# A spreadsheet runs a cell that starts with one of these characters.
def _cell(value: object) -> object:
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return f"'{value}"
    return "" if value is None else value


def _csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows([_cell(value) for value in row] for row in rows)


def render_html(citation_map: CitationMap) -> str:
    template = resources.files("arxiv_scaled.citations").joinpath("map.html")
    # "<" never appears raw, so a title cannot end the script element.
    data = citation_map.model_dump_json().replace("<", "\\u003c")
    return template.read_text(encoding="utf-8").replace("__DATA__", data)


def export(citation_map: CitationMap, directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / name for name in ("map.json", "map.graphml", "nodes.csv", "edges.csv")]
    paths.append(directory / "map.html")
    json_path, graphml, nodes, edges, html = paths
    json_path.write_text(citation_map.model_dump_json(indent=2), encoding="utf-8")
    graph = nx.DiGraph()
    for node in citation_map.nodes:
        values = node.model_dump(mode="json", exclude={"paper"})
        # GraphML has no null, so an unknown value has no attribute. XML has no control characters.
        graph.add_node(
            node.paper,
            **{
                k: "".join(c for c in v if c.isprintable()) if isinstance(v, str) else v
                for k, v in values.items()
                if v is not None
            },
        )
    graph.add_edges_from(citation_map.edges)
    nx.write_graphml(graph, graphml, encoding="utf-8")
    fields = list(type(citation_map.nodes[0]).model_fields) if citation_map.nodes else ["paper"]
    _csv(nodes, fields, [[getattr(n, f) for f in fields] for n in citation_map.nodes])
    _csv(edges, ("citing", "cited"), citation_map.edges)
    html.write_text(render_html(citation_map), encoding="utf-8")
    return paths
