from __future__ import annotations

import networkx as nx
import pytest
from helpers import partition
from hypothesis import given
from hypothesis import strategies as st

from graphwise import DisjointSet


def test_basic_operations():
    ds = DisjointSet("abcd")
    assert len(ds) == 4 and ds.n_sets == 4
    assert ds.union("a", "b") is True
    assert ds.union("b", "a") is False  # already joined: this edge would close a cycle
    assert ds.connected("a", "b") and not ds.connected("a", "c")
    assert ds.set_size("b") == 2
    assert ds.n_sets == 3
    assert partition(ds.groups()) == partition([{"a", "b"}, {"c"}, {"d"}])
    assert "a" in ds and "z" not in ds
    assert sorted(ds) == list("abcd")
    assert repr(ds) == "DisjointSet(elements=4, sets=3)"


def test_make_set_is_idempotent_and_union_adds_missing():
    ds: DisjointSet[int] = DisjointSet()
    ds.make_set(1)
    ds.union(1, 2)
    ds.make_set(1)  # must not split 1 back off
    assert ds.connected(1, 2) and ds.n_sets == 1


def test_find_unknown_raises():
    with pytest.raises(KeyError):
        DisjointSet().find("missing")


def test_union_by_rank_keeps_trees_shallow():
    ds = DisjointSet(range(1024))
    width = 1
    while width < 1024:  # balanced merges give the worst case for rank: log2(n)
        for i in range(0, 1024, 2 * width):
            ds.union(i, i + width)
        width *= 2
    assert max(ds._rank.values()) == 10
    assert ds.set_size(0) == 1024


def test_deep_chain_does_not_hit_recursion_limit():
    ds = DisjointSet(range(50_000))
    # Build a long parent chain by hand, then find from the bottom.
    for i in range(1, 50_000):
        ds._parent[i] = i - 1
    assert ds.find(49_999) == 0
    assert ds._parent[49_999] == 0  # path was compressed


@given(
    st.integers(1, 30).flatmap(
        lambda n: st.tuples(
            st.just(n), st.lists(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)))
        )
    )
)
def test_matches_connected_components(case):
    n, pairs = case
    ds = DisjointSet(range(n))
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for u, v in pairs:
        merged = ds.union(u, v)
        assert merged == (not nx.has_path(G, u, v))
        G.add_edge(u, v)
    assert partition(ds.groups()) == partition(list(nx.connected_components(G)))
    assert ds.n_sets == nx.number_connected_components(G)
    for comp in nx.connected_components(G):
        assert all(ds.set_size(v) == len(comp) for v in comp)
