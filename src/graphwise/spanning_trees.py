"""Minimum spanning trees (and forests) of undirected graphs.

A minimum spanning tree (MST) connects every node using the cheapest possible
set of edges. It has exactly V - 1 edges and no cycles. If the graph is
disconnected, these functions return a minimum spanning *forest*, one tree
per connected component.

Both algorithms here are greedy, and both are correct because of the *cut
property*. Split the nodes into any two groups. The lightest edge crossing
between the groups belongs to some MST.

* **Kruskal**: sort all edges by weight and add each one unless it would
  close a cycle. Union-find answers "would it close a cycle?" in near-constant
  time. Best for sparse graphs, or when the edges already arrive as a list.
* **Prim**: grow one tree from a start node, always adding the cheapest edge
  that leaves the tree. It is structured like Dijkstra, but the heap key is
  the edge weight rather than the path length. Best for dense graphs.

Uses: network and circuit design at minimum cost, single-linkage clustering
(build the MST, then delete the k - 1 heaviest edges), and the
2-approximation for metric TSP.
"""

from __future__ import annotations

import heapq
from collections.abc import Hashable
from itertools import count
from typing import Any

from .graph import Graph
from .union_find import DisjointSet

__all__ = ["kruskal_mst", "prim_mst", "minimum_spanning_tree"]

Edge = tuple[Any, Any, float]


def _require_undirected(graph: Any) -> None:
    if getattr(graph, "is_directed", False):
        raise TypeError(
            "minimum spanning trees are defined for undirected graphs; "
            "call graph.to_undirected() first"
        )


def kruskal_mst(graph: Graph[Any]) -> list[Edge]:
    """Kruskal's algorithm. Returns the MST (or forest) edges as ``(u, v, w)``.

    Time O(E log E), dominated by the sort. The union-find operations are
    effectively O(1) each.

    >>> from graphwise import Graph
    >>> g = Graph([(0, 1, 10), (0, 2, 6), (0, 3, 5), (1, 3, 15), (2, 3, 4)])
    >>> kruskal_mst(g)
    [(2, 3, 4), (0, 3, 5), (0, 1, 10)]

    References: Kruskal, J. B. (1956). On the shortest spanning subtree of a
    graph and the traveling salesman problem. *Proc. AMS* 7.
    """
    _require_undirected(graph)
    ds: DisjointSet[Any] = DisjointSet(graph.nodes())
    tree: list[Edge] = []
    target = len(graph) - 1
    for u, v, w in sorted(graph.edges(), key=lambda e: e[2]):
        if ds.union(u, v):  # False means u and v are already connected: a cycle
            tree.append((u, v, w))
            if len(tree) == target:
                break
    return tree


def prim_mst(graph: Graph[Any], start: Hashable | None = None) -> list[Edge]:
    """Prim's algorithm. Returns the MST (or forest) edges as ``(u, v, w)``.

    Growth begins at ``start`` (default: the first node). When that component
    is finished, Prim's restarts from the next unvisited node, so a
    disconnected graph still gets a full spanning forest.

    Time O(E log V) with a binary heap.

    >>> from graphwise import Graph
    >>> g = Graph([(0, 1, 10), (0, 2, 6), (0, 3, 5), (1, 3, 15), (2, 3, 4)])
    >>> sum(w for _, _, w in prim_mst(g, start=0))
    19

    References: Prim, R. C. (1957). Shortest connection networks and some
    generalizations. *Bell System Technical Journal* 36(6). (Also Jarník, 1930.)
    """
    _require_undirected(graph)
    adj = graph._adj
    if start is not None:
        graph._check_node(start)
    roots = ([start] if start is not None else []) + list(adj)
    visited: set[Any] = set()
    tree: list[Edge] = []
    tie = count()
    for root in roots:
        if root in visited:
            continue
        visited.add(root)
        heap = [(w, next(tie), root, v) for v, w in adj[root].items()]
        heapq.heapify(heap)
        while heap:
            w, _, u, v = heapq.heappop(heap)
            if v in visited:  # both endpoints are already in the tree
                continue
            visited.add(v)
            tree.append((u, v, w))
            for x, wx in adj[v].items():
                if x not in visited:
                    heapq.heappush(heap, (wx, next(tie), v, x))
    return tree


def minimum_spanning_tree(graph: Graph[Any], method: str = "kruskal") -> list[Edge]:
    """Return MST edges using ``method``, either ``"kruskal"`` or ``"prim"``."""
    if method == "kruskal":
        return kruskal_mst(graph)
    if method == "prim":
        return prim_mst(graph)
    raise ValueError(f"unknown method {method!r}; use 'kruskal' or 'prim'")
