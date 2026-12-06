from __future__ import annotations

import networkx as nx
import pytest
from helpers import any_graphs, to_nx
from hypothesis import given
from hypothesis import strategies as st

import graphwise as gw


def nx_capacity_graph(g):
    G = to_nx(g)
    for _, _, d in G.edges(data=True):
        d["capacity"] = d["weight"]
    return G


@given(any_graphs(min_nodes=2, self_loops=True, weights=st.integers(0, 20)), st.data())
def test_max_flow_matches_networkx_and_is_feasible(g, data):
    s, t = data.draw(st.permutations(g.nodes()))[:2]
    value, flow = gw.max_flow(g, s, t)
    assert value == nx.maximum_flow_value(nx_capacity_graph(g), s, t)

    # Capacity constraint, on every edge.
    for u, v, c in g.edges():
        assert 0 <= flow[u][v] <= c
    # Conservation: net outflow is 0 everywhere except at the source and sink.
    net = dict.fromkeys(g, 0)
    for u, v, _ in g.edges():
        f = flow[u][v]
        if not g.is_directed:
            f = flow[u][v] - flow[v][u]  # an undirected edge carries flow one way
        net[u] += f
        net[v] -= f
    assert net[s] == value and net[t] == -value
    assert all(net[v] == 0 for v in g if v not in (s, t))


@given(any_graphs(min_nodes=2, weights=st.integers(0, 20)), st.data())
def test_min_cut_equals_max_flow(g, data):
    s, t = data.draw(st.permutations(g.nodes()))[:2]
    value, (S, T) = gw.minimum_cut(g, s, t)
    assert s in S and t in T and set(g) == S | T and not S & T
    crossing = sum(c for u, v, c in g.edges() if u in S and v in T)
    if not g.is_directed:
        crossing += sum(c for u, v, c in g.edges() if v in S and u in T)
    assert crossing == value == gw.max_flow(g, s, t)[0]


def test_classic_clrs_network_with_string_labels():
    # CLRS figure 26.1. The original needed nodes 0..n-1 and hand-built reverse edges.
    g = gw.DiGraph(
        [
            ("s", "v1", 16),
            ("s", "v2", 13),
            ("v1", "v3", 12),
            ("v2", "v1", 4),
            ("v2", "v4", 14),
            ("v3", "v2", 9),
            ("v3", "t", 20),
            ("v4", "v3", 7),
            ("v4", "t", 4),
        ]
    )
    assert gw.max_flow(g, "s", "t")[0] == 23


def test_antiparallel_edges():
    g = gw.DiGraph([("s", "a", 5), ("a", "s", 3), ("a", "t", 4)])
    value, flow = gw.max_flow(g, "s", "t")
    assert value == 4 and flow["s"]["a"] == 4 and flow["a"]["s"] == 0


def test_errors():
    g = gw.DiGraph([(1, 2, 3)])
    with pytest.raises(ValueError, match="different"):
        gw.max_flow(g, 1, 1)
    with pytest.raises(gw.NodeNotFound):
        gw.max_flow(g, 1, 9)
    with pytest.raises(ValueError, match="negative"):
        gw.max_flow(gw.DiGraph([(1, 2, -3)]), 1, 2)
