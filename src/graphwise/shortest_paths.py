"""Shortest paths: single-source, point-to-point, all-pairs and k-shortest.

Choosing an algorithm
---------------------
=====================  ==========================  ==================  ==================
Algorithm              Problem                     Negative weights?   Time
=====================  ==========================  ==================  ==================
BFS                    single source, unweighted   n/a                 O(V + E)
Dijkstra               single source               no                  O((V + E) log V)
A*                     one pair, with a heuristic  no                  ≤ Dijkstra
Bellman-Ford           single source               yes, finds cycles   O(VE)
Floyd-Warshall         all pairs, dense graphs     yes, finds cycles   O(V³)
Johnson                all pairs, sparse graphs    yes, finds cycles   O(VE + V² log V)
Yen                    k shortest simple paths     no                  O(kV · Dijkstra)
=====================  ==========================  ==================  ==================

Conventions
-----------
Single-source functions return ``(dist, pred)``. ``dist[v]`` is the
shortest distance from the source to ``v``, and ``pred[v]`` is the node
before ``v`` on that path. Unreachable nodes appear in neither dict. Turn
``pred`` into a path with :func:`reconstruct_path`. All-pairs functions
return the same thing as dicts of dicts, keyed by source first.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Collection, Hashable
from itertools import count, pairwise
from typing import Any

from .exceptions import NegativeCycle, NoPath
from .graph import _BaseGraph

__all__ = [
    "dijkstra",
    "astar",
    "bellman_ford",
    "floyd_warshall",
    "johnson",
    "yen_k_shortest_paths",
    "shortest_path",
    "reconstruct_path",
    "path_weight",
]

Dist = dict[Any, float]
Pred = dict[Any, Any]
WeightFn = Callable[[Any, Any, float], float]


def reconstruct_path(pred: Pred, source: Hashable, target: Hashable) -> list[Any]:
    """Follow predecessor links from ``target`` back to ``source``.

    Raises :class:`NoPath` if ``target`` was not reached.

    >>> reconstruct_path({"b": "a", "c": "b"}, "a", "c")
    ['a', 'b', 'c']
    """
    if target == source:
        return [source]
    if target not in pred:
        raise NoPath(f"no path from {source!r} to {target!r}")
    path = [target]
    while path[-1] != source:
        path.append(pred[path[-1]])
    path.reverse()
    return path


def path_weight(graph: _BaseGraph[Any], path: list[Any]) -> float:
    """Return the total weight of ``path``, a list of nodes."""
    return sum(graph.weight(u, v) for u, v in pairwise(path))


# --------------------------------------------------------------------------
# Dijkstra
# --------------------------------------------------------------------------
def _dijkstra(
    adj: dict[Any, dict[Any, float]],
    source: Any,
    target: Any = None,
    *,
    weight: WeightFn | None = None,
    blocked_nodes: Collection[Any] = (),
    blocked_edges: Collection[tuple[Any, Any]] = (),
) -> tuple[Dist, Pred]:
    """The Dijkstra engine that Johnson and Yen reuse with their own options."""
    dist: Dist = {}
    pred: Pred = {}
    best: dict[Any, float] = {source: 0}
    tie = count()  # tie-breaker, so nodes never need to be comparable
    heap: list[tuple[float, int, Any]] = [(0, next(tie), source)]
    while heap:
        d, _, u = heapq.heappop(heap)
        if u in dist:  # stale entry: u was already settled more cheaply
            continue
        dist[u] = d
        if u == target:
            break
        for v, w in adj[u].items():
            if v in dist or v in blocked_nodes or (u, v) in blocked_edges:
                continue
            if weight is not None:
                w = weight(u, v, w)
            if w < 0:
                raise ValueError(
                    f"Dijkstra requires non-negative weights; edge ({u!r}, {v!r}) "
                    f"has weight {w}. Use bellman_ford or johnson instead."
                )
            nd = d + w
            if v not in best or nd < best[v]:
                best[v] = nd
                pred[v] = u
                heapq.heappush(heap, (nd, next(tie), v))
    # Keep only settled nodes. With an early exit, pred may hold tentative entries.
    return dist, {v: p for v, p in pred.items() if v in dist}


def dijkstra(
    graph: _BaseGraph[Any], source: Hashable, target: Hashable | None = None
) -> tuple[Dist, Pred]:
    """Single-source shortest paths for non-negative weights.

    Dijkstra's algorithm is greedy. It keeps a min-heap of tentative
    distances and repeatedly *settles* the closest unsettled node. That
    node's distance is then final, because with non-negative weights any
    other route to it would have to be at least as long. Each settled node
    *relaxes* its outgoing edges.

    If ``target`` is given, the search stops as soon as the target is settled.

    Time O((V + E) log V) with a binary heap, space O(V).

    >>> from graphwise import DiGraph
    >>> g = DiGraph([(1, 2, 5), (2, 3, 2), (1, 4, 9), (1, 5, 3), (5, 6, 2), (6, 4, 2)])
    >>> dist, pred = dijkstra(g, 1)
    >>> dist[4], reconstruct_path(pred, 1, 4)
    (7, [1, 5, 6, 4])

    References: Dijkstra, E. W. (1959). A note on two problems in connexion
    with graphs. *Numerische Mathematik* 1.
    """
    graph._check_node(source)
    return _dijkstra(graph._adj, source, target)


# --------------------------------------------------------------------------
# A*
# --------------------------------------------------------------------------
def astar(
    graph: _BaseGraph[Any],
    source: Hashable,
    target: Hashable,
    heuristic: Callable[[Any, Any], float] | None = None,
) -> tuple[float, list[Any]]:
    """Point-to-point shortest path guided by a heuristic. Returns ``(length, path)``.

    A* is Dijkstra with the priority queue ordered by ``g(v) + h(v)``.
    ``g(v)`` is the known distance from ``source`` to ``v``, and ``h(v)``
    estimates the remaining distance from ``v`` to ``target``. The result is
    optimal if ``h`` is *admissible*, meaning it never overestimates. Typical
    choices are straight-line distance on a map, or Manhattan distance on a
    grid. With ``h = 0`` (the default), A* is exactly Dijkstra.

    This version reopens a node when it finds a cheaper route, so it stays
    correct for admissible heuristics that are not *consistent*.

    Raises :class:`NoPath` if ``target`` is unreachable.

    >>> from graphwise import Graph
    >>> grid = Graph([((x, y), (x + 1, y)) for x in range(3) for y in range(4)]
    ...            + [((x, y), (x, y + 1)) for x in range(4) for y in range(3)])
    >>> manhattan = lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1])
    >>> astar(grid, (0, 0), (3, 3), manhattan)[0]
    6

    References: Hart, Nilsson & Raphael (1968). A formal basis for the
    heuristic determination of minimum cost paths. *IEEE Trans. SSC* 4(2).
    """
    graph._check_node(source)
    graph._check_node(target)
    h = heuristic or (lambda _u, _t: 0)
    adj = graph._adj
    g_score: dict[Any, float] = {source: 0}
    pred: Pred = {}
    tie = count()
    heap: list[tuple[float, int, float, Any]] = [(h(source, target), next(tie), 0, source)]
    while heap:
        _, _, g, u = heapq.heappop(heap)
        if u == target:
            return g, reconstruct_path(pred, source, target)
        if g > g_score[u]:  # stale entry
            continue
        for v, w in adj[u].items():
            if w < 0:
                raise ValueError(f"A* requires non-negative weights; edge ({u!r}, {v!r})")
            ng = g + w
            if v not in g_score or ng < g_score[v]:
                g_score[v] = ng
                pred[v] = u
                heapq.heappush(heap, (ng + h(v, target), next(tie), ng, v))
    raise NoPath(f"no path from {source!r} to {target!r}")


# --------------------------------------------------------------------------
# Bellman-Ford
# --------------------------------------------------------------------------
def _bellman_ford(adj: dict[Any, dict[Any, float]], dist: Dist) -> tuple[Dist, Pred]:
    """Relax every edge until nothing changes, starting from ``dist``.

    Starting with ``dist = {v: 0 for every v}`` is the same as adding a virtual
    source with a zero-weight edge to every node, which is the trick Johnson's
    algorithm uses. Doing it this way means no extra node is added to the
    graph, so it cannot clash with a real node's label.
    """
    pred: Pred = {}
    # With no negative cycle the values settle within len(adj) - 1 passes, so
    # a pass that still changes something after that means a cycle. (One spare
    # pass covers the all-zero start, which acts like an extra virtual source.)
    for _ in range(len(adj) + 1):
        changed = False
        for u, nbrs in adj.items():
            du = dist.get(u)
            if du is None:
                continue
            for v, w in nbrs.items():
                if v not in dist or du + w < dist[v]:
                    dist[v] = du + w
                    pred[v] = u
                    changed = True
        if not changed:
            return dist, pred
    raise NegativeCycle("graph contains a negative-weight cycle")


def bellman_ford(graph: _BaseGraph[Any], source: Hashable) -> tuple[Dist, Pred]:
    """Single-source shortest paths that allow negative edge weights.

    A shortest path without cycles has at most V - 1 edges, so relaxing every
    edge V - 1 times is enough. If an edge can still be relaxed after that, a
    negative cycle is reachable and "shortest" is undefined, so this raises
    :class:`NegativeCycle`. This version stops early once a pass changes
    nothing.

    In an undirected graph a negative edge is itself a negative cycle
    (``u -> v -> u``).

    Time O(VE), space O(V).

    >>> from graphwise import DiGraph
    >>> g = DiGraph([(1, 2, 5), (2, 3, 2), (1, 4, 9), (3, 4, -3)])
    >>> dist, pred = bellman_ford(g, 1)
    >>> dist[4], reconstruct_path(pred, 1, 4)
    (4, [1, 2, 3, 4])

    References: Bellman, R. (1958). On a routing problem. *Quarterly of Applied
    Mathematics* 16. Arbitrage detection in currency markets is a classic use:
    with weights ``-log(rate)``, a negative cycle is a profitable loop.
    """
    graph._check_node(source)
    return _bellman_ford(graph._adj, {source: 0})


# --------------------------------------------------------------------------
# All-pairs
# --------------------------------------------------------------------------
def floyd_warshall(graph: _BaseGraph[Any]) -> tuple[dict[Any, Dist], dict[Any, Pred]]:
    """All-pairs shortest paths by dynamic programming over intermediate nodes.

    After processing node ``k``, ``dist[i][j]`` is the shortest ``i -> j`` path
    whose intermediate nodes all come from the first ``k`` nodes. Only three
    nested loops, which makes it hard to beat on small, dense graphs. Raises
    :class:`NegativeCycle` if a negative cycle exists.

    Time O(V³), space O(V²).

    >>> from graphwise import DiGraph
    >>> dist, pred = floyd_warshall(DiGraph([("a", "b", 1), ("b", "c", -2), ("a", "c", 4)]))
    >>> dist["a"]["c"]
    -1

    References: Floyd, R. W. (1962). Algorithm 97: Shortest Path. *CACM* 5(6).
    """
    nodes = list(graph._adj)
    inf = float("inf")
    dist = {u: dict.fromkeys(nodes, inf) for u in nodes}
    pred: dict[Any, Pred] = {u: {} for u in nodes}
    for u in nodes:
        dist[u][u] = 0
        for v, w in graph._adj[u].items():
            if w < dist[u][v]:
                dist[u][v] = w
                pred[u][v] = u
    for k in nodes:
        dk = dist[k]
        for i in nodes:
            di = dist[i]
            dik = di[k]
            if dik == inf:
                continue
            for j in nodes:
                nd = dik + dk[j]
                if nd < di[j]:
                    di[j] = nd
                    pred[i][j] = pred[k][j]
    for u in nodes:
        if dist[u][u] < 0:
            raise NegativeCycle("graph contains a negative-weight cycle")
    finite = {u: {v: d for v, d in dist[u].items() if d != inf} for u in nodes}
    return finite, pred


def johnson(graph: _BaseGraph[Any]) -> tuple[dict[Any, Dist], dict[Any, Pred]]:
    """All-pairs shortest paths for sparse graphs that may have negative weights.

    1. Run Bellman-Ford from a virtual source joined to every node by a
       zero-weight edge. This gives a *potential* ``h(v)`` for every node, and
       raises :class:`NegativeCycle` if a negative cycle exists.
    2. Reweight every edge as ``w'(u, v) = w(u, v) + h(u) - h(v)``. The
       triangle inequality makes every ``w'`` non-negative. Every ``s -> t``
       path changes by the same constant ``h(s) - h(t)``, so the shortest
       paths themselves stay the same.
    3. Run Dijkstra from every node on the reweighted graph, then undo the
       shift: ``d(s, t) = d'(s, t) - h(s) + h(t)``.

    Time O(VE + V(V + E) log V). On sparse graphs that is far better than
    Floyd-Warshall's O(V³).

    >>> from graphwise import DiGraph
    >>> dist, pred = johnson(DiGraph([(1, 2, -1), (2, 3, -1), (1, 3, 5)]))
    >>> dist[1][3], reconstruct_path(pred[1], 1, 3)
    (-2, [1, 2, 3])

    References: Johnson, D. B. (1977). Efficient algorithms for shortest paths
    in sparse networks. *JACM* 24(1).
    """
    adj = graph._adj
    h, _ = _bellman_ford(adj, dict.fromkeys(adj, 0))

    def reweight(u: Any, v: Any, w: float) -> float:
        # Mathematically >= 0. Clamp float round-off such as -1e-17.
        return max(0, w + h[u] - h[v])

    all_dist: dict[Any, Dist] = {}
    all_pred: dict[Any, Pred] = {}
    for s in adj:
        d, p = _dijkstra(adj, s, weight=reweight)
        all_dist[s] = {t: dt - h[s] + h[t] for t, dt in d.items()}
        all_pred[s] = p
    return all_dist, all_pred


# --------------------------------------------------------------------------
# Yen's k shortest simple paths
# --------------------------------------------------------------------------
def yen_k_shortest_paths(
    graph: _BaseGraph[Any], source: Hashable, target: Hashable, k: int
) -> list[tuple[float, list[Any]]]:
    """The ``k`` shortest loopless paths from ``source`` to ``target``.

    Returns up to ``k`` pairs of ``(length, path)``, shortest first (fewer
    if fewer simple paths exist).

    Yen's algorithm builds on the previous path found. For each node of
    that path, taken as the *spur node*, it:

    * fixes the *root path*, which is the prefix up to the spur node;
    * blocks the next edge of every accepted path that shares that root, so
      the search must branch off somewhere new;
    * blocks the nodes of the root path, so the new path stays simple;
    * runs Dijkstra from the spur node to the target, and joins the result to
      the root to make a candidate.

    The cheapest candidate becomes the next path. The input graph is never
    modified. Applications include route alternatives, network redundancy
    planning, and ranking candidate explanations in a knowledge graph.

    Time O(k · V · (V + E) log V).

    >>> from graphwise import DiGraph
    >>> g = DiGraph([("C", "D", 3), ("C", "E", 2), ("D", "F", 4), ("E", "D", 1),
    ...              ("E", "F", 2), ("E", "G", 3), ("F", "G", 2), ("F", "H", 1),
    ...              ("G", "H", 2)])
    >>> [length for length, _ in yen_k_shortest_paths(g, "C", "H", 3)]
    [5, 7, 8]

    References: Yen, J. Y. (1971). Finding the k shortest loopless paths in a
    network. *Management Science* 17(11).
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    graph._check_node(source)
    graph._check_node(target)
    adj = graph._adj
    directed = graph.is_directed

    dist, pred = _dijkstra(adj, source, target)
    if target not in dist:
        return []
    accepted: list[tuple[float, list[Any]]] = [
        (dist[target], reconstruct_path(pred, source, target))
    ]
    seen_paths = {tuple(accepted[0][1])}
    candidates: list[tuple[float, int, list[Any]]] = []
    tie = count()

    while len(accepted) < k:
        prev_path = accepted[-1][1]
        for i in range(len(prev_path) - 1):
            spur = prev_path[i]
            root = prev_path[: i + 1]
            blocked_edges: set[tuple[Any, Any]] = set()
            for _, p in accepted:
                if p[: i + 1] == root and len(p) > i + 1:
                    blocked_edges.add((p[i], p[i + 1]))
                    if not directed:
                        blocked_edges.add((p[i + 1], p[i]))
            blocked_nodes = set(root[:-1])
            sd, sp = _dijkstra(
                adj, spur, target, blocked_nodes=blocked_nodes, blocked_edges=blocked_edges
            )
            if target not in sd:
                continue
            path = root[:-1] + reconstruct_path(sp, spur, target)
            key = tuple(path)
            if key not in seen_paths:
                seen_paths.add(key)
                length = path_weight(graph, root) + sd[target]
                heapq.heappush(candidates, (length, next(tie), path))
        if not candidates:
            break
        length, _, path = heapq.heappop(candidates)
        accepted.append((length, path))
    return accepted


# --------------------------------------------------------------------------
# Convenience front door
# --------------------------------------------------------------------------
def shortest_path(
    graph: _BaseGraph[Any],
    source: Hashable,
    target: Hashable,
    *,
    method: str = "auto",
    heuristic: Callable[[Any, Any], float] | None = None,
) -> tuple[float, list[Any]]:
    """Return ``(length, path)`` for the shortest ``source -> target`` path.

    ``method`` is one of:

    * ``"auto"`` (default): A* if a heuristic is given, Bellman-Ford if the
      graph has a negative weight, Dijkstra otherwise.
    * ``"dijkstra"``, ``"bellman_ford"``, ``"astar"``.
    * ``"bfs"``: fewest edges, ignoring weights. The length is the hop count.

    Raises :class:`NoPath` if ``target`` is unreachable.

    >>> from graphwise import Graph
    >>> shortest_path(Graph([("a", "b", 1), ("b", "c", 1), ("a", "c", 5)]), "a", "c")
    (2, ['a', 'b', 'c'])
    """
    graph._check_node(source)
    graph._check_node(target)
    if method == "auto":
        if heuristic is not None:
            method = "astar"
        elif any(w < 0 for _, _, w in graph.edges()):
            method = "bellman_ford"
        else:
            method = "dijkstra"

    if method == "astar":
        return astar(graph, source, target, heuristic)
    if method == "dijkstra":
        dist, pred = dijkstra(graph, source, target)
    elif method == "bellman_ford":
        dist, pred = bellman_ford(graph, source)
    elif method == "bfs":
        dist, pred = _bfs_paths(graph, source)
    else:
        raise ValueError(f"unknown method {method!r}")
    path = reconstruct_path(pred, source, target)
    return dist[target], path


def _bfs_paths(graph: _BaseGraph[Any], source: Any) -> tuple[Dist, Pred]:
    dist: Dist = {source: 0}
    pred: Pred = {}
    frontier = [source]
    while frontier:
        nxt = []
        for u in frontier:
            for v in graph._adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    pred[v] = u
                    nxt.append(v)
        frontier = nxt
    return dist, pred
