"""Maximum flow and minimum cut with Dinic's algorithm.

Treat each edge weight as a *capacity*. The maximum flow is the most that can
be pushed from ``source`` to ``sink`` per unit time. The max-flow/min-cut
theorem says this equals the minimum total capacity of edges whose removal
separates the sink from the source. So one computation answers both "how much
can get through?" and "where is the bottleneck?".

Dinic's algorithm (1970) improves on Ford-Fulkerson in two ways:

1. **Level graph.** A BFS on the *residual graph* labels every node with its
   distance from the source. Only edges that go one level deeper are kept, so
   every augmenting path found is a shortest one.
2. **Blocking flow.** DFS pushes flow along level-graph paths until none is
   left. A per-node edge pointer makes sure no dead edge is tried twice. Then
   the level graph is rebuilt.

Shortest augmenting-path length strictly increases each phase, which bounds
the time at O(V² E) in general and O(E √V) on unit-capacity graphs, as in
bipartite matching.

Uses: bipartite matching and assignment, image segmentation (graph cuts),
project selection, network reliability, supply-chain and transport capacity,
and finding the cheapest set of links that would disconnect a network.

This version uses an explicit stack, so it does not depend on Python's
recursion limit. Nodes can be any hashable value.
"""

from __future__ import annotations

import itertools
from collections import defaultdict, deque
from collections.abc import Hashable
from typing import Any

from .graph import _BaseGraph

__all__ = ["max_flow", "minimum_cut"]

Residual = dict[Any, dict[Any, float]]


def _dinic(graph: _BaseGraph[Any], source: Any, sink: Any) -> tuple[float, Residual]:
    graph._check_node(source)
    graph._check_node(sink)
    if source == sink:
        raise ValueError("source and sink must be different nodes")

    # Residual capacities. Every edge also gets a reverse edge (capacity 0 at
    # first, plus its own capacity if the graph already has that edge).
    cap: Residual = defaultdict(dict)
    for u, nbrs in graph._adj.items():
        cap[u]  # touch, so nodes without edges are present
        for v, c in nbrs.items():
            if c < 0:
                raise ValueError(f"capacity of edge ({u!r}, {v!r}) is negative")
            if u == v:
                continue
            cap[u][v] = cap[u].get(v, 0) + c
            cap[v].setdefault(u, 0)
    order = {u: list(nbrs) for u, nbrs in cap.items()}  # fixed neighbour order

    total: float = 0
    while True:
        # Phase 1: BFS on the residual graph to build the level graph.
        level = {source: 0}
        q = deque([source])
        while q:
            u = q.popleft()
            for v in order[u]:
                if v not in level and cap[u][v] > 0:
                    level[v] = level[u] + 1
                    q.append(v)
        if sink not in level:
            return total, cap

        # Phase 2: push augmenting paths until the flow is blocking.
        ptr = dict.fromkeys(order, 0)
        while True:
            path = [source]
            while path and path[-1] != sink:
                u = path[-1]
                out = order[u]
                while ptr[u] < len(out):
                    v = out[ptr[u]]
                    if cap[u][v] > 0 and level.get(v) == level[u] + 1:
                        path.append(v)
                        break
                    ptr[u] += 1
                else:  # dead end: back up and skip the edge that led here
                    path.pop()
                    if path:
                        ptr[path[-1]] += 1
            if not path:
                break  # blocking flow reached
            bottleneck = min(cap[a][b] for a, b in itertools.pairwise(path))
            for a, b in itertools.pairwise(path):
                cap[a][b] -= bottleneck
                cap[b][a] += bottleneck
            total += bottleneck


def max_flow(
    graph: _BaseGraph[Any], source: Hashable, sink: Hashable
) -> tuple[float, dict[Any, dict[Any, float]]]:
    """Return ``(flow_value, flow)`` for the maximum ``source -> sink`` flow.

    ``flow[u][v]`` is the flow on edge ``(u, v)``, given for every edge in the
    graph. Edge weights are the capacities. In an undirected :class:`Graph`,
    each edge can carry its capacity in either direction.

    >>> from graphwise import DiGraph
    >>> g = DiGraph([("s", "a", 10), ("s", "b", 5), ("a", "b", 15),
    ...              ("a", "t", 5), ("b", "t", 10)])
    >>> max_flow(g, "s", "t")[0]
    15

    References: Dinitz, Y. (1970). Algorithm for solution of a problem of
    maximum flow in a network with power estimation. *Soviet Math. Doklady* 11.
    """
    value, cap = _dinic(graph, source, sink)
    flow: dict[Any, dict[Any, float]] = {}
    for u, nbrs in graph._adj.items():
        flow[u] = {}
        for v, c in nbrs.items():
            flow[u][v] = 0 if u == v else max(0, c - cap[u][v])
    return value, flow


def minimum_cut(
    graph: _BaseGraph[Any], source: Hashable, sink: Hashable
) -> tuple[float, tuple[set[Any], set[Any]]]:
    """Return ``(cut_value, (S, T))``, a minimum ``source``/``sink`` cut.

    ``S`` is the set of nodes still reachable from ``source`` in the residual
    graph once the flow is maximal, and ``T`` is the rest. The edges from
    ``S`` to ``T`` are saturated, and their total capacity equals the max flow.

    >>> from graphwise import DiGraph
    >>> g = DiGraph([("s", "a", 3), ("a", "t", 1), ("s", "t", 2)])
    >>> value, (S, T) = minimum_cut(g, "s", "t")
    >>> value, sorted(S), sorted(T)
    (3, ['a', 's'], ['t'])
    """
    value, cap = _dinic(graph, source, sink)
    reach = {source}
    stack = [source]
    while stack:
        u = stack.pop()
        for v, c in cap[u].items():
            if c > 0 and v not in reach:
                reach.add(v)
                stack.append(v)
    return value, (reach, set(graph) - reach)
