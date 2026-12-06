from __future__ import annotations

import itertools
import math

import networkx as nx
import pytest
from helpers import any_graphs, digraphs, graphs, to_nx
from hypothesis import assume, given
from hypothesis import strategies as st

import graphwise as gw

# Directed graphs whose weights may be negative. They exercise Bellman-Ford,
# Floyd-Warshall and Johnson, including the negative-cycle path.
signed_digraphs = digraphs(weights=st.integers(-4, 15), self_loops=True)


def check_paths(g, source, dist, pred):
    """Every reported path must be a real path whose weight is the reported distance."""
    for t, d in dist.items():
        path = gw.reconstruct_path(pred, source, t)
        assert path[0] == source and path[-1] == t
        assert gw.path_weight(g, path) == d


# ------------------------------------------------------------------ Dijkstra
@given(any_graphs(min_nodes=1, self_loops=True))
def test_dijkstra_matches_networkx(g):
    source = g.nodes()[0]
    dist, pred = gw.dijkstra(g, source)
    assert dist == nx.single_source_dijkstra_path_length(to_nx(g), source)
    check_paths(g, source, dist, pred)


@given(any_graphs(min_nodes=2), st.data())
def test_dijkstra_with_target_settles_target(g, data):
    s, t = data.draw(st.permutations(g.nodes()))[:2]
    dist, pred = gw.dijkstra(g, s, t)
    G = to_nx(g)
    if nx.has_path(G, s, t):
        assert dist[t] == nx.dijkstra_path_length(G, s, t)
        check_paths(g, s, dist, pred)
    else:
        assert t not in dist


def test_dijkstra_rejects_negative_weights():
    with pytest.raises(ValueError, match="non-negative"):
        gw.dijkstra(gw.DiGraph([(1, 2, -1)]), 1)
    with pytest.raises(gw.NodeNotFound):
        gw.dijkstra(gw.DiGraph([(1, 2)]), 3)


def test_dijkstra_original_example():
    g = gw.DiGraph([(1, 2, 5), (2, 3, 2), (1, 4, 9), (1, 5, 3), (5, 6, 2), (6, 4, 2), (3, 4, 3)])
    dist, pred = gw.dijkstra(g, 1)
    assert dist == {1: 0, 2: 5, 3: 7, 4: 7, 5: 3, 6: 5}
    assert gw.reconstruct_path(pred, 1, 4) == [1, 5, 6, 4]


# ------------------------------------------------------------------------ A*
def grid(n, blocked=()):
    g = gw.Graph()
    for x, y in itertools.product(range(n), repeat=2):
        if (x, y) in blocked:
            continue
        g.add_node((x, y))
        for nx_, ny in ((x + 1, y), (x, y + 1)):
            if nx_ < n and ny < n and (nx_, ny) not in blocked:
                g.add_edge((x, y), (nx_, ny))
    return g


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def test_astar_on_grid_with_wall():
    wall = {(2, y) for y in range(5)}
    g = grid(6, blocked=wall)
    length, path = gw.astar(g, (0, 0), (5, 0), manhattan)
    assert length == 15 and len(path) == 16
    assert all(manhattan(a, b) == 1 for a, b in itertools.pairwise(path))


@given(any_graphs(min_nodes=2), st.data())
def test_astar_zero_heuristic_matches_dijkstra(g, data):
    s, t = data.draw(st.permutations(g.nodes()))[:2]
    G = to_nx(g)
    if nx.has_path(G, s, t):
        length, path = gw.astar(g, s, t)
        assert length == nx.dijkstra_path_length(G, s, t) == gw.path_weight(g, path)
    else:
        with pytest.raises(gw.NoPath):
            gw.astar(g, s, t)


def test_astar_admissible_but_inconsistent_heuristic_is_still_optimal():
    # h(a) is low and h(b) is high, so b is popped late. A* must then reopen c
    # once it finds the cheaper route through b, otherwise it returns 1 + 5 = 6.
    g = gw.DiGraph([("s", "a", 1), ("s", "b", 1), ("a", "c", 3), ("b", "c", 1), ("c", "t", 3)])
    h = {"s": 0, "a": 0, "b": 4, "c": 0, "t": 0}
    length, path = gw.astar(g, "s", "t", lambda u, _: h[u])
    assert (length, path) == (5, ["s", "b", "c", "t"])


def test_astar_skips_stale_heap_entries():
    # b goes on the heap at distance 5, then improves to 2 via a. The old entry must be skipped.
    g = gw.DiGraph([("s", "a", 1), ("s", "b", 5), ("a", "b", 1), ("b", "t", 10)])
    assert gw.astar(g, "s", "t") == (12, ["s", "a", "b", "t"])


def test_astar_errors():
    with pytest.raises(ValueError, match="non-negative"):
        gw.astar(gw.DiGraph([(1, 2, -1)]), 1, 2)
    with pytest.raises(gw.NodeNotFound):
        gw.astar(gw.DiGraph([(1, 2)]), 1, 3)


# --------------------------------------------------------------- Bellman-Ford
@given(signed_digraphs.filter(lambda g: len(g) > 0))
def test_bellman_ford_matches_networkx(g):
    G = to_nx(g)
    source = g.nodes()[0]
    if nx.negative_edge_cycle(G) and _cycle_reachable(G, source):
        with pytest.raises(gw.NegativeCycle):
            gw.bellman_ford(g, source)
        return
    dist, pred = gw.bellman_ford(g, source)
    assert dist == nx.single_source_bellman_ford_path_length(G, source)
    check_paths(g, source, dist, pred)


def _cycle_reachable(G, source):
    reach = nx.descendants(G, source) | {source}
    return nx.negative_edge_cycle(G.subgraph(reach).copy())


def test_bellman_ford_undirected_negative_edge_is_a_cycle():
    with pytest.raises(gw.NegativeCycle):
        gw.bellman_ford(gw.Graph([(1, 2, -1)]), 1)


def test_bellman_ford_original_example():
    g = gw.DiGraph([(1, 2, 5), (2, 3, 2), (1, 4, 9), (1, 5, 3), (5, 6, 2), (6, 4, 2), (3, 4, -3)])
    dist, pred = gw.bellman_ford(g, 1)
    assert dist[4] == 4
    assert gw.reconstruct_path(pred, 1, 4) == [1, 2, 3, 4]


# ----------------------------------------------------------------- All-pairs
@given(signed_digraphs)
def test_floyd_warshall_and_johnson_match_networkx(g):
    G = to_nx(g)
    if nx.negative_edge_cycle(G):
        with pytest.raises(gw.NegativeCycle):
            gw.floyd_warshall(g)
        with pytest.raises(gw.NegativeCycle):
            gw.johnson(g)
        return
    expected = {u: dict(d) for u, d in nx.floyd_warshall(G).items()}
    expected = {u: {v: x for v, x in d.items() if x != math.inf} for u, d in expected.items()}
    for algorithm in (gw.floyd_warshall, gw.johnson):
        dist, pred = algorithm(g)
        assert dist == expected, algorithm.__name__
        for s in g:
            check_paths(g, s, dist[s], pred[s])


@given(graphs(weights=st.floats(0.1, 10)))
def test_johnson_float_weights(g):
    dist, _ = gw.johnson(g)
    expected = dict(nx.all_pairs_dijkstra_path_length(to_nx(g)))
    for u in g:
        assert dist[u].keys() == expected[u].keys()
        for v in dist[u]:
            assert dist[u][v] == pytest.approx(expected[u][v])


def test_all_pairs_detect_negative_cycles():
    g = gw.DiGraph([(1, 2, 1), (2, 3, 1), (3, 1, -3)])
    with pytest.raises(gw.NegativeCycle):
        gw.floyd_warshall(g)
    with pytest.raises(gw.NegativeCycle):
        gw.johnson(g)


def test_johnson_regressions_from_original_code():
    # The original code returned 0 here instead of -2.
    dist, _ = gw.johnson(gw.DiGraph([(1, 2, -1), (2, 3, -1), (1, 3, 5)]))
    assert dist[1][3] == -2
    # The original used 0 as its virtual source, so a real node 0 broke it.
    dist, _ = gw.johnson(gw.DiGraph([(0, 1, 2), (1, 2, -1)]))
    assert dist[0] == {0: 0, 1: 2, 2: 1}
    # Zero-weight edges need reweighting too.
    dist, _ = gw.johnson(gw.DiGraph([("a", "b", 0), ("b", "c", -1), ("a", "c", 0)]))
    assert dist["a"]["c"] == -1
    assert gw.johnson(gw.DiGraph()) == ({}, {})


# ---------------------------------------------------------------------- Yen
@given(any_graphs(min_nodes=2, max_nodes=7), st.data(), st.integers(1, 6))
def test_yen_matches_networkx_shortest_simple_paths(g, data, k):
    s, t = data.draw(st.permutations(g.nodes()))[:2]
    G = to_nx(g)
    expected = (
        [
            nx.path_weight(G, p, "weight")
            for p in itertools.islice(nx.shortest_simple_paths(G, s, t, weight="weight"), k)
        ]
        if nx.has_path(G, s, t)
        else []
    )
    result = gw.yen_k_shortest_paths(g, s, t, k)
    assert [length for length, _ in result] == expected
    paths = [tuple(p) for _, p in result]
    assert len(set(paths)) == len(paths)  # all distinct
    for length, path in result:
        assert path[0] == s and path[-1] == t
        assert len(set(path)) == len(path)  # simple, no repeated nodes
        assert gw.path_weight(g, path) == length


def test_yen_wikipedia_example_and_no_mutation():
    edges = [
        ("C", "D", 3),
        ("C", "E", 2),
        ("D", "F", 4),
        ("E", "D", 1),
        ("E", "F", 2),
        ("E", "G", 3),
        ("F", "G", 2),
        ("F", "H", 1),
        ("G", "H", 2),
    ]
    g = gw.DiGraph(edges)
    before = g.copy()
    result = gw.yen_k_shortest_paths(g, "C", "H", 3)
    assert result == [
        (5, ["C", "E", "F", "H"]),
        (7, ["C", "E", "G", "H"]),
        (8, ["C", "D", "F", "H"]),
    ]
    assert g == before


def test_yen_edge_cases():
    g = gw.DiGraph([(1, 2)], nodes=[3])
    assert gw.yen_k_shortest_paths(g, 1, 3, 2) == []
    assert gw.yen_k_shortest_paths(g, 1, 2, 5) == [(1, [1, 2])]
    with pytest.raises(ValueError, match="k must be"):
        gw.yen_k_shortest_paths(g, 1, 2, 0)


# ----------------------------------------------------------- shortest_path()
def test_shortest_path_dispatch():
    g = gw.DiGraph([("a", "b", 1), ("b", "c", 1), ("a", "c", 5)])
    assert gw.shortest_path(g, "a", "c") == (2, ["a", "b", "c"])
    assert gw.shortest_path(g, "a", "c", method="bellman_ford") == (2, ["a", "b", "c"])
    assert gw.shortest_path(g, "a", "c", method="bfs") == (1, ["a", "c"])
    assert gw.shortest_path(g, "a", "c", heuristic=lambda u, t: 0) == (2, ["a", "b", "c"])
    g.add_edge("a", "c", -1)
    assert gw.shortest_path(g, "a", "c") == (-1, ["a", "c"])  # auto picks Bellman-Ford
    with pytest.raises(ValueError, match="unknown method"):
        gw.shortest_path(g, "a", "c", method="teleport")
    with pytest.raises(gw.NoPath):
        gw.shortest_path(g, "c", "a")
    with pytest.raises(gw.NodeNotFound):
        gw.shortest_path(g, "a", "zzz")


@given(any_graphs(min_nodes=2), st.data())
def test_bfs_shortest_path_counts_hops(g, data):
    s, t = data.draw(st.permutations(g.nodes()))[:2]
    G = to_nx(g)
    assume(nx.has_path(G, s, t))
    hops, path = gw.shortest_path(g, s, t, method="bfs")
    assert hops == nx.shortest_path_length(G, s, t) == len(path) - 1


def test_reconstruct_path():
    assert gw.reconstruct_path({}, "x", "x") == ["x"]
    with pytest.raises(gw.NoPath):
        gw.reconstruct_path({}, "x", "y")
