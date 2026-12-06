"""Eulerian circuits and paths with Hierholzer's algorithm.

An *Eulerian circuit* uses every edge exactly once and ends where it started.
An *Eulerian path* uses every edge exactly once but may end somewhere else.
Euler settled when they exist in 1736, with the Königsberg bridges problem,
which is often called the founding result of graph theory:

* **Undirected**: a circuit exists if every node has even degree, and a path
  if exactly 0 or 2 nodes have odd degree. In both cases every edge must be in
  one connected component.
* **Directed**: a circuit exists if every node has in-degree equal to
  out-degree, and a path if one node has ``out - in = 1`` (the start) and one
  has ``in - out = 1`` (the end). The edges must be connected when direction is
  ignored.

Hierholzer's algorithm (1873) builds one in O(E) time. Walk unused edges
until you get stuck. Backtrack, splicing in sub-tours from any node on the
way that still has unused edges. The nodes, in the order they are popped,
form the circuit in reverse.

Uses: route inspection (snow ploughs, mail delivery), DNA fragment assembly
on de Bruijn graphs, and drawing a figure without lifting the pen.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

from .exceptions import NotEulerian
from .graph import _BaseGraph, _undirected_adj

__all__ = ["eulerian_circuit", "eulerian_path", "has_eulerian_circuit", "has_eulerian_path"]


def _degree_imbalance(graph: _BaseGraph[Any]) -> dict[Any, int]:
    """Directed: ``out - in``. Undirected: degree mod 2 (1 means odd)."""
    if graph.is_directed:
        return {v: len(graph._adj[v]) - len(graph._pred[v]) for v in graph._adj}  # type: ignore[attr-defined]
    return {v: graph.degree(v) % 2 for v in graph._adj}  # type: ignore[attr-defined]


def _edges_connected(graph: _BaseGraph[Any]) -> bool:
    """True if every node that has an edge is in one (weakly) connected piece."""
    adj = _undirected_adj(graph)
    with_edges = [v for v, nbrs in adj.items() if nbrs]
    if not with_edges:
        return True
    seen = {with_edges[0]}
    stack = [with_edges[0]]
    while stack:
        for v in adj[stack.pop()]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return all(v in seen for v in with_edges)


def has_eulerian_circuit(graph: _BaseGraph[Any]) -> bool:
    """Return True if ``graph`` has an Eulerian circuit."""
    return _edges_connected(graph) and not any(_degree_imbalance(graph).values())


def _path_endpoints(graph: _BaseGraph[Any]) -> tuple[Any, Any] | None:
    """Return the required ``(start, end)`` of an Eulerian path.

    Returns ``(None, None)`` when any start works (a circuit exists), and None
    when no Eulerian path exists.
    """
    if not _edges_connected(graph):
        return None
    imbalance = _degree_imbalance(graph)
    if graph.is_directed:
        starts = [v for v, d in imbalance.items() if d == 1]
        ends = [v for v, d in imbalance.items() if d == -1]
        if any(abs(d) > 1 for d in imbalance.values()):
            return None
        if not starts and not ends:
            return (None, None)
        if len(starts) == 1 and len(ends) == 1:
            return (starts[0], ends[0])
        return None
    odd = [v for v, d in imbalance.items() if d]
    if not odd:
        return (None, None)
    if len(odd) == 2:
        return (odd[0], odd[1])
    return None


def has_eulerian_path(graph: _BaseGraph[Any]) -> bool:
    """Return True if ``graph`` has an Eulerian path (a circuit counts as one)."""
    return _path_endpoints(graph) is not None


def _hierholzer(graph: _BaseGraph[Any], start: Any) -> list[Any]:
    # Work on a copy of the adjacency, so the caller's graph is never changed.
    remaining = {u: list(nbrs) for u, nbrs in graph._adj.items()}
    directed = graph.is_directed
    stack = [start]
    circuit = []
    while stack:
        u = stack[-1]
        if remaining[u]:
            v = remaining[u].pop()
            if not directed and v != u:
                remaining[v].remove(u)  # undirected: use up the edge from both ends
            stack.append(v)
        else:
            circuit.append(stack.pop())
    circuit.reverse()
    return circuit


def _first_node_with_edges(graph: _BaseGraph[Any]) -> Any:
    for v, nbrs in graph._adj.items():
        if nbrs:
            return v
    return next(iter(graph._adj))


def eulerian_circuit(graph: _BaseGraph[Any], source: Hashable | None = None) -> list[Any]:
    """Return an Eulerian circuit as a list of nodes, ``[source, ..., source]``.

    The list has ``E + 1`` entries, and consecutive pairs are the edges in the
    order they are walked. Raises :class:`NotEulerian` if no circuit exists.

    >>> from graphwise import DiGraph
    >>> eulerian_circuit(DiGraph([(0, 1), (1, 2), (2, 0)]), source=0)
    [0, 1, 2, 0]
    """
    if len(graph) == 0:
        raise NotEulerian("the empty graph has no Eulerian circuit")
    if not has_eulerian_circuit(graph):
        raise NotEulerian("graph has no Eulerian circuit")
    if source is None:
        source = _first_node_with_edges(graph)
    else:
        graph._check_node(source)
        if graph.number_of_edges() and not graph._adj[source]:
            raise NotEulerian(f"source {source!r} has no edges")
    return _hierholzer(graph, source)


def eulerian_path(graph: _BaseGraph[Any], source: Hashable | None = None) -> list[Any]:
    """Return an Eulerian path as a list of nodes (``E + 1`` entries).

    If the graph has an Eulerian circuit, that circuit is returned (starting at
    ``source`` if given). Otherwise the path must start at the one node whose
    degree allows it. Raises :class:`NotEulerian` if no path exists, or if
    ``source`` cannot be a start.

    >>> from graphwise import Graph
    >>> eulerian_path(Graph([("a", "b"), ("b", "c")]))
    ['a', 'b', 'c']
    """
    if len(graph) == 0:
        raise NotEulerian("the empty graph has no Eulerian path")
    ends = _path_endpoints(graph)
    if ends is None:
        raise NotEulerian("graph has no Eulerian path")
    start, end = ends
    if start is None:
        return eulerian_circuit(graph, source)
    if source is not None:
        if source == end and not graph.is_directed:
            start = end  # undirected paths can run in either direction
        elif source != start:
            raise NotEulerian(f"an Eulerian path cannot start at {source!r}")
    return _hierholzer(graph, start)
