from __future__ import annotations

import random

import networkx as nx
import pytest
from helpers import any_graphs, assert_dicts_close, graphs, partition, to_nx
from hypothesis import given
from hypothesis import strategies as st

import graphwise as gw


def ring_of_cliques(n_cliques, size):
    g = gw.Graph()
    for c in range(n_cliques):
        members = [(c, i) for i in range(size)]
        g.add_edges_from((a, b) for i, a in enumerate(members) for b in members[i + 1 :])
        g.add_edge((c, 0), ((c + 1) % n_cliques, 1))
    return g


def from_nx(G):
    g = gw.Graph(nodes=G.nodes())
    g.add_edges_from((u, v, d.get("weight", 1)) for u, v, d in G.edges(data=True))
    return g


# ---------------------------------------------------------------- clustering
@given(graphs(self_loops=True), st.booleans())
def test_clustering_matches_networkx(g, weighted):
    expected = nx.clustering(to_nx(g), weight="weight" if weighted else None)
    assert_dicts_close(gw.clustering(g, weighted=weighted), expected)
    if len(g):
        assert gw.average_clustering(g, weighted=weighted) == pytest.approx(
            nx.average_clustering(to_nx(g), weight="weight" if weighted else None)
        )


def test_weighted_clustering_uses_geometric_mean():
    g = gw.Graph([(1, 2, 8), (2, 3, 1), (3, 1, 1), (3, 4, 2)])
    c = gw.clustering(g, weighted=True)
    assert c[1] == pytest.approx((8 * 1 * 1 / 8**3) ** (1 / 3))
    assert_dicts_close(c, nx.clustering(to_nx(g), weight="weight"))


def test_clustering_errors():
    with pytest.raises(TypeError):
        gw.clustering(gw.DiGraph([(1, 2)]))
    with pytest.raises(TypeError):
        gw.approximate_average_clustering(gw.DiGraph([(1, 2)]))
    with pytest.raises(ValueError, match="empty"):
        gw.average_clustering(gw.Graph())
    with pytest.raises(ValueError, match="empty"):
        gw.approximate_average_clustering(gw.Graph())


def test_approximate_clustering():
    complete = gw.Graph([(i, j) for i in range(6) for j in range(i + 1, 6)])
    assert gw.approximate_average_clustering(complete, seed=0) == 1.0
    star = gw.Graph([(0, i) for i in range(1, 6)])
    assert gw.approximate_average_clustering(star, seed=0) == 0.0
    G = nx.gnp_random_graph(200, 0.08, seed=3)
    g = from_nx(G)
    exact = gw.average_clustering(g)
    approx = gw.approximate_average_clustering(g, trials=20_000, seed=random.Random(1))
    assert abs(exact - approx) < 0.02


# ---------------------------------------------------------------- modularity
@given(any_graphs(min_nodes=1, self_loops=True), st.data(), st.booleans())
def test_modularity_matches_networkx(g, data, weighted):
    G = to_nx(g)
    if G.size() == 0:
        with pytest.raises(ValueError, match="no edge"):
            gw.modularity(g, [set(g)])
        return
    labels = data.draw(st.lists(st.integers(0, 3), min_size=len(g), max_size=len(g)))
    groups: dict[int, set] = {}
    for v, lbl in zip(g.nodes(), labels, strict=False):
        groups.setdefault(lbl, set()).add(v)
    comms = list(groups.values())
    resolution = data.draw(st.sampled_from([0.5, 1.0, 2.0]))
    expected = nx.community.modularity(
        G, comms, weight="weight" if weighted else None, resolution=resolution
    )
    ours = gw.modularity(g, comms, weighted=weighted, resolution=resolution)
    assert ours == pytest.approx(expected)


def test_modularity_rejects_non_partitions():
    g = gw.Graph([(1, 2), (2, 3)])
    with pytest.raises(ValueError, match="overlap"):
        gw.modularity(g, [{1, 2}, {2, 3}])
    with pytest.raises(ValueError, match="cover"):
        gw.modularity(g, [{1, 2}])


# --------------------------------------------------------- label propagation
def test_label_propagation_finds_disjoint_cliques():
    g = gw.Graph()
    for base in (0, 10, 20):
        g.add_edges_from((base + i, base + j) for i in range(5) for j in range(i + 1, 5))
    comms = gw.label_propagation(g, seed=0)
    assert partition(comms) == {frozenset(range(b, b + 5)) for b in (0, 10, 20)}


@given(any_graphs(self_loops=True), st.integers(0, 10), st.booleans())
def test_label_propagation_returns_a_stable_partition(g, seed, weighted):
    comms = gw.label_propagation(g, seed=seed, weighted=weighted, max_iter=1000)
    assert sorted(v for c in comms for v in map(repr, c)) == sorted(map(repr, g.nodes()))
    assert comms == gw.label_propagation(g, seed=seed, weighted=weighted, max_iter=1000)


def test_label_propagation_respects_max_iter():
    g = gw.Graph([(1, 2), (2, 3)])
    assert len(gw.label_propagation(g, max_iter=0)) == 3  # no passes: still singletons


def test_propagate_labels_semi_supervised():
    g = gw.Graph([("a", "b"), ("b", "c"), ("c", "d"), ("d", "e")], nodes=["island"])
    labels = gw.propagate_labels(g, {"a": "fraud", "e": "legit"}, seed=0)
    assert labels["a"] == "fraud" and labels["e"] == "legit"  # seeds never change
    assert labels["b"] == "fraud" and labels["d"] == "legit"
    assert labels["c"] in {"fraud", "legit"}
    assert labels["island"] is None
    with pytest.raises(gw.NodeNotFound):
        gw.propagate_labels(g, {"nope": 1})


def test_propagate_labels_on_digraph_ignores_direction():
    g = gw.DiGraph([("x", "seed"), ("seed", "y")])
    labels = gw.propagate_labels(g, {"seed": 1}, weighted=True)
    assert labels == {"x": 1, "seed": 1, "y": 1}


# ------------------------------------------------------------------- Louvain
def test_louvain_recovers_ring_of_cliques():
    g = ring_of_cliques(8, 5)
    comms = gw.louvain(g, seed=0)
    assert partition(comms) == {frozenset((c, i) for i in range(5)) for c in range(8)}


def test_louvain_quality_on_karate_club():
    g = from_nx(nx.karate_club_graph())
    best_nx = max(
        nx.community.modularity(
            nx.karate_club_graph(), nx.community.louvain_communities(nx.karate_club_graph(), seed=s)
        )
        for s in range(5)
    )
    ours = max(gw.modularity(g, gw.louvain(g, seed=s)) for s in range(5))
    assert ours >= best_nx - 0.01
    assert ours > 0.41


@given(any_graphs(self_loops=True), st.integers(0, 5), st.booleans())
def test_louvain_returns_partition_no_worse_than_singletons(g, seed, weighted):
    comms = gw.louvain(g, seed=seed, weighted=weighted)
    assert sorted(v for c in comms for v in map(repr, c)) == sorted(map(repr, g.nodes()))
    assert [len(c) for c in comms] == sorted((len(c) for c in comms), reverse=True)
    u = g.to_undirected() if g.is_directed else g
    if u.number_of_edges():
        singles = [{v} for v in u]
        q = gw.modularity(u, comms, weighted=weighted)
        assert q >= gw.modularity(u, singles, weighted=weighted) - 1e-9


def test_louvain_resolution_controls_granularity():
    g = ring_of_cliques(6, 4)
    coarse = gw.louvain(g, resolution=0.05, seed=0)
    fine = gw.louvain(g, resolution=1.0, seed=0)
    assert len(coarse) < len(fine)


def test_louvain_without_edges():
    assert partition(gw.louvain(gw.Graph(nodes=[1, 2]))) == {frozenset({1}), frozenset({2})}
    assert len(gw.louvain(gw.Graph([(1, 2, 0)]))) == 2
