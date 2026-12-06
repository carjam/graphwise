from __future__ import annotations

import itertools

import networkx as nx
import pytest
from helpers import graphs, to_nx
from hypothesis import given
from hypothesis import strategies as st

import graphwise as gw


@st.composite
def dags(draw):
    g = draw(graphs(directed=True))
    order = {v: i for i, v in enumerate(g.nodes())}
    for u, v, _ in g.edges():
        if order[u] >= order[v]:
            g.remove_edge(u, v)
    return g


def assert_topological(g, order):
    assert sorted(map(repr, order)) == sorted(map(repr, g.nodes()))
    pos = {v: i for i, v in enumerate(order)}
    assert all(pos[u] < pos[v] for u, v, _ in g.edges())


@given(dags())
def test_both_sorts_produce_valid_orders(g):
    assert_topological(g, gw.topological_sort_kahn(g))
    assert_topological(g, gw.topological_sort_dfs(g))
    assert_topological(g, gw.topological_sort(g, method="dfs"))
    assert gw.is_dag(g)
    assert gw.find_cycle(g) is None


@given(dags())
def test_generations_match_networkx(g):
    ours = [set(layer) for layer in gw.topological_generations(g)]
    assert ours == [set(layer) for layer in nx.topological_generations(to_nx(g))]


@given(graphs(directed=True, self_loops=True))
def test_cycle_detection_matches_networkx(g):
    acyclic = nx.is_directed_acyclic_graph(to_nx(g))
    assert gw.is_dag(g) == acyclic
    cycle = gw.find_cycle(g)
    if acyclic:
        assert cycle is None
        return
    assert cycle is not None and cycle[0] == cycle[-1]
    assert all(g.has_edge(a, b) for a, b in itertools.pairwise(cycle))
    with pytest.raises(gw.NotADAG):
        gw.topological_sort_kahn(g)
    with pytest.raises(gw.NotADAG, match="cycle"):
        gw.topological_sort_dfs(g)


def test_known_examples():
    g = gw.DiGraph([(5, 2), (5, 0), (4, 0), (4, 1), (2, 3), (3, 1)])
    assert gw.topological_sort(g) == [5, 4, 2, 0, 3, 1]
    assert gw.topological_generations(g) == [[5, 4], [2, 0], [3], [1]]
    assert gw.find_cycle(gw.DiGraph([(1, 1)])) == [1, 1]


def test_rejects_undirected_and_bad_method():
    with pytest.raises(TypeError):
        gw.topological_sort(gw.Graph([(1, 2)]))
    with pytest.raises(TypeError):
        gw.topological_sort_dfs(gw.Graph([(1, 2)]))
    assert gw.is_dag(gw.Graph([(1, 2)])) is False
    with pytest.raises(ValueError, match="unknown method"):
        gw.topological_sort(gw.DiGraph(), method="bogus")


def test_deep_dag_does_not_hit_recursion_limit():
    g = gw.DiGraph((i, i + 1) for i in range(20_000))
    assert gw.topological_sort_dfs(g) == list(range(20_001))
