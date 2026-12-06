from __future__ import annotations

import itertools
import random
from collections import Counter

import networkx as nx
import pytest
from helpers import any_graphs, to_nx
from hypothesis import given

import graphwise as gw


def recursive_dfs(g, u, seen=None):
    """The textbook definition, used as the reference order."""
    seen = set() if seen is None else seen
    seen.add(u)
    out = [u]
    for v in g.neighbors(u):
        if v not in seen:
            out += recursive_dfs(g, v, seen)
    return out


@given(any_graphs(min_nodes=1))
def test_bfs_and_dfs_orders(g):
    G = to_nx(g)
    source = g.nodes()[0]
    order = list(gw.dfs(g, source))
    assert order == recursive_dfs(g, source)
    assert set(order) == set(nx.dfs_preorder_nodes(G, source))
    layers = list(gw.bfs_layers(g, source))
    assert [set(layer) for layer in layers] == [set(layer) for layer in nx.bfs_layers(G, source)]
    assert list(gw.bfs(g, source)) == [v for layer in layers for v in layer]


def test_traversal_unknown_source():
    g = gw.Graph([(1, 2)])
    with pytest.raises(gw.NodeNotFound):
        list(gw.bfs(g, 9))
    with pytest.raises(gw.NodeNotFound):
        list(gw.dfs(g, 9))


def test_dfs_handles_long_paths_without_recursion():
    g = gw.DiGraph((i, i + 1) for i in range(20_000))
    assert sum(1 for _ in gw.dfs(g, 0)) == 20_001


class TestRandomWalk:
    def test_follows_edges_and_is_reproducible(self):
        g = gw.Graph([(i, j) for i in range(6) for j in range(i + 1, 6)])
        walk = gw.random_walk(g, 0, steps=50, seed=7)
        assert len(walk) == 51 and walk[0] == 0
        assert all(g.has_edge(a, b) for a, b in itertools.pairwise(walk))
        assert walk == gw.random_walk(g, 0, steps=50, seed=7)
        assert walk == gw.random_walk(g, 0, steps=50, seed=random.Random(7))

    def test_stops_at_dead_end(self):
        assert gw.random_walk(gw.DiGraph([(1, 2)]), 1, steps=10) == [1, 2]
        assert gw.random_walk(gw.DiGraph([(1, 2)]), 1, steps=0) == [1]

    def test_weighted_follows_weights(self):
        g = gw.DiGraph([("s", "heavy", 99), ("s", "light", 1), ("s", "never", 0)])
        rng = random.Random(0)
        counts = Counter(gw.random_walk(g, "s", 1, weighted=True, seed=rng)[1] for _ in range(2000))
        assert counts["never"] == 0
        assert counts["heavy"] > 1900

    def test_weighted_zero_total_weight_stops(self):
        assert gw.random_walk(gw.DiGraph([(1, 2, 0)]), 1, 5, weighted=True) == [1]

    def test_errors(self):
        g = gw.DiGraph([(1, 2, -1)])
        with pytest.raises(ValueError, match="non-negative"):
            gw.random_walk(g, 1, 3, weighted=True)
        with pytest.raises(ValueError, match="steps"):
            gw.random_walk(g, 1, -1)
        with pytest.raises(gw.NodeNotFound):
            gw.random_walk(g, 3, 1)
