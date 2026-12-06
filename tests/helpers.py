"""Shared Hypothesis strategies and helpers for the test suite.

Most tests are *differential*. Hypothesis generates random graphs, and
graphwise's answer is checked against networkx, the reference implementation.
On top of that, many tests check invariants straight from the definitions
(a topological order respects every edge, an Eulerian circuit uses each edge
once, and so on), so a shared bug in both libraries would not slip through.
"""

from __future__ import annotations

import os
from typing import Any

import networkx as nx
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

import graphwise as gw

settings.register_profile(
    "default", max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.register_profile("ci", max_examples=400, deadline=None)
settings.register_profile("quick", max_examples=25, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))


@st.composite
def graphs(
    draw: st.DrawFn,
    *,
    directed: bool = False,
    min_nodes: int = 0,
    max_nodes: int = 9,
    weights: st.SearchStrategy[float] = st.integers(1, 20),
    self_loops: bool = False,
    string_labels: bool | None = None,
) -> gw.Graph[Any] | gw.DiGraph[Any]:
    """A random simple graph. Labels are ints or strings, so 0..n-1 is never assumed."""
    n = draw(st.integers(min_nodes, max_nodes))
    if string_labels is None:
        string_labels = draw(st.booleans())
    nodes: list[Any] = [f"v{i}" for i in range(n)] if string_labels else list(range(n))
    pairs = [
        (nodes[i], nodes[j])
        for i in range(n)
        for j in range(n)
        if (i != j or self_loops) and (directed or i <= j)
    ]
    chosen = draw(st.lists(st.sampled_from(pairs), unique=True)) if pairs else []
    edges = [(u, v, draw(weights)) for u, v in chosen]
    cls = gw.DiGraph if directed else gw.Graph
    return cls(edges, nodes=nodes)


def digraphs(**kwargs: Any) -> st.SearchStrategy[gw.DiGraph[Any]]:
    return graphs(directed=True, **kwargs)  # type: ignore[return-value]


def any_graphs(**kwargs: Any) -> st.SearchStrategy[gw.Graph[Any] | gw.DiGraph[Any]]:
    return st.booleans().flatmap(lambda d: graphs(directed=d, **kwargs))


def to_nx(g: gw.Graph[Any] | gw.DiGraph[Any]) -> nx.Graph:
    """Convert to networkx, keeping node order and adjacency order."""
    G = nx.DiGraph() if g.is_directed else nx.Graph()
    G.add_nodes_from(g.nodes())
    G.add_weighted_edges_from(g.edges())
    return G


def assert_dicts_close(a: dict[Any, float], b: dict[Any, float], tol: float = 1e-9) -> None:
    assert a.keys() == b.keys()
    for k in a:
        assert abs(a[k] - b[k]) <= tol, (k, a[k], b[k])


def partition(sets: list[set[Any]]) -> set[frozenset[Any]]:
    return {frozenset(s) for s in sets}
