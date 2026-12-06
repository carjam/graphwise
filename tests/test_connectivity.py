from __future__ import annotations

import networkx as nx
import pytest
from helpers import digraphs, graphs, partition, to_nx
from hypothesis import given

import graphwise as gw


@given(graphs(self_loops=True))
def test_connected_components_match_networkx(g):
    G = to_nx(g)
    assert partition(gw.connected_components(g)) == partition(list(nx.connected_components(G)))
    if len(g):
        assert gw.is_connected(g) == nx.is_connected(G)


@given(digraphs())
def test_weak_components_of_digraph(g):
    expected = partition(list(nx.weakly_connected_components(to_nx(g))))
    assert partition(gw.connected_components(g)) == expected


def test_is_connected_empty():
    with pytest.raises(ValueError, match="empty"):
        gw.is_connected(gw.Graph())


@given(digraphs(self_loops=True))
def test_scc_match_networkx_and_come_in_reverse_topological_order(g):
    G = to_nx(g)
    sccs = gw.strongly_connected_components(g)
    assert partition(sccs) == partition(list(nx.strongly_connected_components(G)))
    index = {v: i for i, comp in enumerate(sccs) for v in comp}
    for u, v, _ in g.edges():
        assert index[u] >= index[v]  # edges only point to components emitted earlier
    dag, member = gw.condensation(g)
    assert member == index
    assert gw.is_dag(dag)
    assert dag.number_of_edges() == nx.condensation(G).number_of_edges()


def test_scc_regression_from_original_code():
    # The original used DFS depth instead of discovery time, and got graphs like this wrong.
    g = gw.DiGraph([(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 5), (5, 3), (2, 4), (5, 1)])
    assert partition(gw.strongly_connected_components(g)) == {frozenset(range(6))}


def test_scc_requires_digraph():
    with pytest.raises(TypeError):
        gw.strongly_connected_components(gw.Graph([(1, 2)]))


@given(graphs(self_loops=True))
def test_bridges_and_articulation_points_match_networkx(g):
    G = to_nx(g)
    assert {frozenset(e) for e in gw.bridges(g)} == {frozenset(e) for e in nx.bridges(G)}
    assert gw.articulation_points(g) == set(nx.articulation_points(G))


def test_dfs_root_is_a_cut_vertex_when_it_has_two_children():
    assert gw.articulation_points(gw.Graph([("hub", "a"), ("hub", "b")])) == {"hub"}


def test_bridges_found_in_every_component():
    # The original only searched from node 0, so it missed this bridge.
    g = gw.Graph([(2, 3)], nodes=[0, 1])
    assert gw.bridges(g) == [(2, 3)]


def test_bridges_requires_undirected():
    with pytest.raises(TypeError, match="undirected"):
        gw.bridges(gw.DiGraph([(1, 2)]))
    with pytest.raises(TypeError):
        gw.articulation_points(gw.DiGraph([(1, 2)]))


def test_long_paths_do_not_hit_recursion_limit():
    n = 20_000
    path = gw.Graph((i, i + 1) for i in range(n))
    assert len(gw.bridges(path)) == n
    assert gw.articulation_points(path) == set(range(1, n))
    cycle = gw.DiGraph([(i, (i + 1) % n) for i in range(n)])
    assert len(gw.strongly_connected_components(cycle)) == 1
