from __future__ import annotations

import itertools
from collections import Counter

import networkx as nx
import pytest
from helpers import any_graphs, to_nx
from hypothesis import given

import graphwise as gw


def edge_multiset(g, walk):
    """Count how often the walk uses each edge. Undirected edges ignore direction."""
    norm = (lambda a, b: (a, b)) if g.is_directed else (lambda a, b: frozenset((a, b)))
    return Counter(norm(a, b) for a, b in itertools.pairwise(walk)), Counter(
        norm(u, v) for u, v, _ in g.edges()
    )


def nx_without_isolates(g):
    G = to_nx(g)
    G.remove_nodes_from(list(nx.isolates(G)))
    return G


@given(any_graphs(self_loops=True, max_nodes=7))
def test_existence_matches_networkx(g):
    G = nx_without_isolates(g)
    if G.number_of_edges() == 0:
        assert gw.has_eulerian_circuit(g) and gw.has_eulerian_path(g)
        return
    assert gw.has_eulerian_circuit(g) == nx.is_eulerian(G)
    assert gw.has_eulerian_path(g) == nx.has_eulerian_path(G)


@given(any_graphs(self_loops=True, min_nodes=1, max_nodes=7))
def test_circuits_and_paths_use_every_edge_once(g):
    if gw.has_eulerian_path(g):
        path = gw.eulerian_path(g)
        used, edges = edge_multiset(g, path)
        assert used == edges
        assert len(path) == g.number_of_edges() + 1
    else:
        with pytest.raises(gw.NotEulerian):
            gw.eulerian_path(g)
    if gw.has_eulerian_circuit(g):
        circuit = gw.eulerian_circuit(g)
        used, edges = edge_multiset(g, circuit)
        assert used == edges and circuit[0] == circuit[-1]
    else:
        with pytest.raises(gw.NotEulerian):
            gw.eulerian_circuit(g)


def test_does_not_mutate_input():
    # The original popped edges off the caller's graph.
    g = gw.DiGraph([(0, 1), (1, 2), (2, 0)])
    before = g.copy()
    assert gw.eulerian_circuit(g, source=1) == [1, 2, 0, 1]
    assert g == before


def test_figure_eight_with_two_subtours():
    g = gw.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)])
    circuit = gw.eulerian_circuit(g, source=0)
    assert circuit[0] == circuit[-1] == 0 and len(circuit) == 7


def test_source_handling():
    g = gw.Graph([("a", "b"), ("b", "c")], nodes=["z"])
    assert gw.eulerian_path(g, source="c") == ["c", "b", "a"]  # undirected: either end works
    assert gw.eulerian_path(g, source="a") == ["a", "b", "c"]
    with pytest.raises(gw.NotEulerian, match="cannot start"):
        gw.eulerian_path(g, source="b")
    d = gw.DiGraph([("a", "b"), ("b", "c")])
    with pytest.raises(gw.NotEulerian, match="cannot start"):
        gw.eulerian_path(d, source="c")
    cyc = gw.Graph([(1, 2), (2, 3), (3, 1)], nodes=[9])
    assert gw.eulerian_path(cyc, source=2)[0] == 2  # circuit case: any start
    with pytest.raises(gw.NotEulerian, match="has no edges"):
        gw.eulerian_circuit(cyc, source=9)
    with pytest.raises(gw.NodeNotFound):
        gw.eulerian_circuit(cyc, source=42)


def test_degenerate_graphs():
    for fn in (gw.eulerian_circuit, gw.eulerian_path):
        with pytest.raises(gw.NotEulerian, match="empty"):
            fn(gw.Graph())
    assert gw.eulerian_circuit(gw.Graph(nodes=[1])) == [1]
    assert gw.eulerian_circuit(gw.Graph([(1, 1)])) == [1, 1]


def test_directed_imbalance_rules():
    # Two nodes with out - in = 1 (and two with in - out = 1), connected: no path.
    assert not gw.has_eulerian_path(gw.DiGraph([(1, 2), (3, 2), (2, 4), (2, 5)]))
    # Out - in = 2 at one node: no path.
    assert not gw.has_eulerian_path(gw.DiGraph([(1, 2), (1, 3)]))
    # Disconnected edges: no path even though the degrees balance.
    assert not gw.has_eulerian_circuit(gw.DiGraph([(1, 2), (2, 1), (3, 4), (4, 3)]))
    # Four odd-degree nodes (a star with three leaves): no undirected path.
    assert not gw.has_eulerian_path(gw.Graph([(0, 1), (0, 2), (0, 3)]))
