from __future__ import annotations

import networkx as nx
import pytest
from helpers import any_graphs, assert_dicts_close, digraphs, to_nx
from hypothesis import given
from hypothesis import strategies as st

import graphwise as gw


def inward(G):
    """networkx measures closeness and harmonic centrality inward; graphwise measures outward."""
    return G.reverse() if G.is_directed() else G


@given(any_graphs(self_loops=True))
def test_degree_centrality(g):
    G = to_nx(g)
    assert_dicts_close(gw.degree_centrality(g), nx.degree_centrality(G))
    if g.is_directed:
        assert_dicts_close(gw.in_degree_centrality(g), nx.in_degree_centrality(G))
        assert_dicts_close(gw.out_degree_centrality(g), nx.out_degree_centrality(G))


def test_degree_centrality_variants_need_digraph():
    with pytest.raises(TypeError):
        gw.in_degree_centrality(gw.Graph())
    with pytest.raises(TypeError):
        gw.out_degree_centrality(gw.Graph())
    assert gw.degree_centrality(gw.Graph(nodes=["solo"])) == {"solo": 1.0}


@given(any_graphs(), st.booleans(), st.booleans())
def test_closeness_matches_networkx(g, weighted, wf):
    G = inward(to_nx(g))
    expected = nx.closeness_centrality(G, distance="weight" if weighted else None, wf_improved=wf)
    assert_dicts_close(gw.closeness_centrality(g, weighted=weighted, wf_improved=wf), expected)


@given(any_graphs(), st.booleans())
def test_harmonic_matches_networkx(g, weighted):
    G = inward(to_nx(g))
    expected = nx.harmonic_centrality(G, distance="weight" if weighted else None)
    assert_dicts_close(gw.harmonic_centrality(g, weighted=weighted), expected)
    if len(g) > 1:
        normed = gw.harmonic_centrality(g, weighted=weighted, normalized=True)
        assert_dicts_close(normed, {v: c / (len(g) - 1) for v, c in expected.items()})


@given(any_graphs(), st.booleans(), st.booleans())
def test_betweenness_matches_networkx(g, weighted, normalized):
    expected = nx.betweenness_centrality(
        to_nx(g), normalized=normalized, weight="weight" if weighted else None
    )
    ours = gw.betweenness_centrality(g, normalized=normalized, weighted=weighted)
    assert_dicts_close(ours, expected)


def test_weighted_betweenness_splits_ties_between_equal_paths():
    diamond = gw.Graph([(1, 2, 3), (1, 3, 3), (2, 4, 3), (3, 4, 3)])
    bc = gw.betweenness_centrality(diamond, normalized=False)
    assert bc == nx.betweenness_centrality(to_nx(diamond), normalized=False, weight="weight")
    assert bc[2] == bc[3] == 0.5
    # b is first reached at distance 5, then at 2 via a, so its first heap entry goes stale.
    g = gw.DiGraph([("s", "a", 1), ("s", "b", 5), ("a", "b", 1), ("b", "t", 1)])
    assert gw.betweenness_centrality(g) == nx.betweenness_centrality(to_nx(g), weight="weight")


def test_betweenness_star():
    star = gw.Graph([("hub", leaf) for leaf in "abcd"])
    bc = gw.betweenness_centrality(star)
    assert bc["hub"] == 1.0 and bc["a"] == 0.0


@given(any_graphs(min_nodes=1, self_loops=True), st.booleans())
def test_pagerank_matches_networkx(g, weighted):
    expected = nx.pagerank(
        to_nx(g), weight="weight" if weighted else None, tol=1e-10, max_iter=1000
    )
    ours = gw.pagerank(g, weighted=weighted, tol=1e-10, max_iter=1000)
    assert_dicts_close(ours, expected, tol=1e-6)
    assert sum(ours.values()) == pytest.approx(1.0)


@given(digraphs(min_nodes=2), st.data())
def test_personalized_pagerank_matches_networkx(g, data):
    seeds = data.draw(st.lists(st.sampled_from(g.nodes()), min_size=1, unique=True))
    personalization = dict.fromkeys(seeds, 1)
    expected = nx.pagerank(to_nx(g), personalization=personalization, tol=1e-10, max_iter=1000)
    ours = gw.pagerank(g, personalization=personalization, tol=1e-10, max_iter=1000)
    assert_dicts_close(ours, expected, tol=1e-6)


def test_pagerank_edge_cases():
    assert gw.pagerank(gw.DiGraph()) == {}
    g = gw.DiGraph([(1, 2), (2, 3)])
    with pytest.raises(gw.GraphError, match="not in the graph"):
        gw.pagerank(g, personalization={9: 1})
    with pytest.raises(ValueError, match="positive"):
        gw.pagerank(g, personalization={1: 0})
    with pytest.raises(gw.GraphError, match="converge"):
        gw.pagerank(gw.DiGraph([(1, 2), (2, 1), (2, 3)]), max_iter=1, tol=1e-12)
