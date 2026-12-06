from __future__ import annotations

import networkx as nx
import pytest
from helpers import graphs, to_nx
from hypothesis import given

import graphwise as gw


def is_spanning_forest(g, edges):
    ds = gw.DisjointSet(g.nodes())
    for u, v, w in edges:
        assert g.weight(u, v) == w
        assert ds.union(u, v), "MST edges must not form a cycle"
    return ds.n_sets == len(gw.connected_components(g))


@given(graphs(self_loops=True))
def test_mst_weight_matches_networkx(g):
    G = to_nx(g)
    expected = sum(d["weight"] for *_, d in nx.minimum_spanning_edges(G, data=True))
    n_components = nx.number_connected_components(G) if len(G) else 0
    for method in ("kruskal", "prim"):
        edges = gw.minimum_spanning_tree(g, method=method)
        assert sum(w for *_, w in edges) == expected, method
        assert len(edges) == len(g) - n_components
        assert is_spanning_forest(g, edges)


@given(graphs(min_nodes=1))
def test_prim_any_start(g):
    start = g.nodes()[-1]
    assert sum(w for *_, w in gw.prim_mst(g, start=start)) == sum(w for *_, w in gw.kruskal_mst(g))


def test_original_example():
    g = gw.Graph([(0, 1, 10), (0, 2, 6), (0, 3, 5), (1, 3, 15), (2, 3, 4)])
    assert gw.kruskal_mst(g) == [(2, 3, 4), (0, 3, 5), (0, 1, 10)]
    assert gw.prim_mst(g, 0) == [(0, 3, 5), (3, 2, 4), (0, 1, 10)]


def test_disconnected_graph_gives_forest():
    # The original Kruskal raised IndexError here.
    g = gw.Graph([(0, 1, 1), (2, 3, 1)])
    assert len(gw.kruskal_mst(g)) == 2
    assert len(gw.prim_mst(g)) == 2


def test_errors():
    with pytest.raises(TypeError, match="undirected"):
        gw.kruskal_mst(gw.DiGraph([(1, 2)]))
    with pytest.raises(TypeError):
        gw.prim_mst(gw.DiGraph([(1, 2)]))
    with pytest.raises(gw.NodeNotFound):
        gw.prim_mst(gw.Graph([(1, 2)]), start=3)
    with pytest.raises(ValueError, match="unknown method"):
        gw.minimum_spanning_tree(gw.Graph(), method="boruvka")
