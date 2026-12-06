from __future__ import annotations

import pytest
from helpers import graphs, to_nx
from hypothesis import given

import graphwise as gw


class TestGraph:
    def test_construction_and_basic_queries(self):
        g = gw.Graph([(1, 2), (2, 3, 5)], nodes=[0])
        assert g.nodes() == [0, 1, 2, 3]
        assert len(g) == 4
        assert 2 in g and 9 not in g
        assert list(g) == [0, 1, 2, 3]
        assert g.has_edge(2, 1) and g.has_edge(1, 2)
        assert not g.has_edge(0, 1) and not g.has_edge(42, 1)
        assert g.weight(3, 2) == 5
        assert sorted(g.neighbors(2)) == [1, 3]
        assert dict(g[2]) == {1: 1, 3: 5}
        assert g.number_of_edges() == 2
        assert g.edges() == [(1, 2, 1), (2, 3, 5)]
        assert repr(g) == "Graph(nodes=4, edges=2)"
        assert not g.is_directed

    def test_add_edge_overwrites_weight(self):
        g = gw.Graph([(1, 2, 3)])
        g.add_edge(2, 1, 7)
        assert g.weight(1, 2) == 7
        assert g.number_of_edges() == 1

    def test_add_node_is_idempotent(self):
        g = gw.Graph([(1, 2)])
        g.add_node(1)
        assert g.has_edge(1, 2)

    def test_self_loop_degree_and_edge_count(self):
        g = gw.Graph([(1, 1), (1, 2)])
        assert g.degree(1) == 3  # loop counts twice
        assert g.number_of_edges() == 2
        assert sorted(g.edges()) == [(1, 1, 1), (1, 2, 1)]
        g.remove_edge(1, 1)
        assert g.degree(1) == 1

    def test_remove_edge_and_node(self):
        g = gw.Graph([(1, 2), (2, 3), (3, 3)])
        g.remove_edge(2, 1)
        assert not g.has_edge(1, 2)
        g.remove_node(3)
        assert 3 not in g and g.edges() == []
        with pytest.raises(gw.EdgeNotFound, match=r"edge \(1, 2\)"):
            g.remove_edge(1, 2)
        with pytest.raises(gw.NodeNotFound):
            g.remove_node(3)

    def test_missing_lookups_raise_library_errors(self):
        g = gw.Graph([(1, 2)])
        with pytest.raises(gw.EdgeNotFound):
            g.weight(1, 3)
        with pytest.raises(gw.NodeNotFound, match="node 9 is not in the graph"):
            g.neighbors(9)
        with pytest.raises(KeyError):  # NodeNotFound is still a KeyError
            g[9]
        with pytest.raises(gw.GraphError):
            g.degree(9)

    def test_error_messages_are_not_repr_quoted(self):
        assert str(gw.NodeNotFound("x")) == "x"
        assert str(gw.EdgeNotFound("y")) == "y"
        assert str(gw.NodeNotFound()) == ""
        assert str(gw.EdgeNotFound()) == ""

    def test_bad_edge_tuple(self):
        with pytest.raises(ValueError, match="edge must be"):
            gw.Graph([(1, 2, 3, 4)])

    def test_adjacency_view_is_read_only(self):
        g = gw.Graph([(1, 2)])
        with pytest.raises(TypeError):
            g[1][3] = 4  # type: ignore[index]

    def test_equality_copy_and_hash(self):
        g = gw.Graph([(1, 2, 3)])
        h = g.copy()
        assert g == h
        h.add_edge(2, 3)
        assert g != h and not g.has_node(3)
        assert g != gw.DiGraph([(1, 2, 3)])
        assert g.__eq__(object()) is NotImplemented
        with pytest.raises(TypeError):
            hash(g)

    def test_subgraph(self):
        g = gw.Graph([(1, 2), (2, 3), (3, 1), (3, 4)])
        sub = g.subgraph([1, 3, 4])
        assert sorted(sub.nodes()) == [1, 3, 4]
        assert sorted(map(sorted, ((u, v) for u, v, _ in sub.edges()))) == [[1, 3], [3, 4]]
        with pytest.raises(gw.NodeNotFound):
            g.subgraph([1, 99])

    def test_arbitrary_hashable_nodes(self):
        g = gw.Graph([((0, 0), "a"), (frozenset({1}), None)])
        assert g.has_edge("a", (0, 0)) and g.has_edge(None, frozenset({1}))


class TestDiGraph:
    def test_direction(self):
        g = gw.DiGraph([(1, 2), (3, 2, 4)])
        assert g.has_edge(1, 2) and not g.has_edge(2, 1)
        assert sorted(g.predecessors(2)) == [1, 3]
        assert list(g.successors(1)) == [2]
        assert (g.in_degree(2), g.out_degree(2), g.degree(2)) == (2, 0, 2)
        assert g.number_of_edges() == 2
        assert g.is_directed
        assert repr(g) == "DiGraph(nodes=3, edges=2)"

    def test_remove_edge_and_node(self):
        g = gw.DiGraph([(1, 2), (2, 3), (3, 1), (2, 2)])
        g.remove_edge(1, 2)
        assert not g.has_edge(1, 2) and 1 not in set(g.predecessors(2))
        g.remove_node(2)
        assert g.edges() == [(3, 1, 1)]
        assert list(g.predecessors(1)) == [3]
        with pytest.raises(gw.EdgeNotFound):
            g.remove_edge(1, 3)
        with pytest.raises(gw.NodeNotFound):
            g.predecessors(2)

    def test_reverse(self):
        g = gw.DiGraph([(1, 2, 5)], nodes=[0])
        r = g.reverse()
        assert r.edges() == [(2, 1, 5)] and 0 in r
        assert g.edges() == [(1, 2, 5)]  # original untouched

    def test_to_undirected_keeps_lighter_of_antiparallel_edges(self):
        g = gw.DiGraph([(1, 2, 5), (2, 1, 3), (2, 3, 9)])
        u = g.to_undirected()
        assert isinstance(u, gw.Graph)
        assert u.weight(1, 2) == 3 and u.weight(3, 2) == 9

    def test_copy_preserves_type(self):
        g = gw.DiGraph([(1, 2)])
        h = g.copy()
        assert isinstance(h, gw.DiGraph) and h == g and h is not g


@given(graphs())
def test_undirected_matches_networkx_structure(g):
    G = to_nx(g)
    assert g.number_of_edges() == G.number_of_edges()
    assert all(g.degree(v) == G.degree(v) for v in g)
    assert g.copy() == g


@given(graphs(directed=True, self_loops=True))
def test_directed_matches_networkx_structure(g):
    G = to_nx(g)
    assert g.number_of_edges() == G.number_of_edges()
    assert all(g.in_degree(v) == G.in_degree(v) for v in g)
    assert all(g.out_degree(v) == G.out_degree(v) for v in g)
    assert g.reverse().reverse() == g
    for v in list(g)[:2]:
        h = g.copy()
        h.remove_node(v)
        H = G.copy()
        H.remove_node(v)
        assert sorted(map(repr, h.edges())) == sorted(
            repr((a, b, d["weight"])) for a, b, d in H.edges(data=True)
        )
