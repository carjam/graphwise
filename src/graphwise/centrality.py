"""Centrality: which nodes matter most?

Each measure has its own idea of "important":

=====================  ===============================================  ==================
Measure                A node is central if it ...                      Time
=====================  ===============================================  ==================
Degree                 has many direct connections                      O(V + E)
Closeness              is near every other node on average              O(V · SSSP)
Harmonic               is near many nodes (works when disconnected)     O(V · SSSP)
Betweenness (Brandes)  lies on many shortest paths between others       O(VE + V² log V)
PageRank               is pointed to by other important nodes           O(iters · E)
=====================  ===============================================  ==================

Distance-based measures use edge weights as *distances* (higher means
farther) when ``weighted=True``, and hop counts otherwise. For directed
graphs, closeness and harmonic centrality measure distances *from* each node,
which is outward reach. To measure how reachable a node is *from* the rest of
the graph, pass ``graph.reverse()``. (networkx uses that inward convention.)
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Hashable, Mapping
from itertools import count
from typing import Any

from .exceptions import GraphError
from .graph import _BaseGraph
from .shortest_paths import _bfs_paths, _dijkstra

__all__ = [
    "degree_centrality",
    "in_degree_centrality",
    "out_degree_centrality",
    "closeness_centrality",
    "harmonic_centrality",
    "betweenness_centrality",
    "pagerank",
]


def _scale(graph: _BaseGraph[Any]) -> float:
    return 1 / (len(graph) - 1) if len(graph) > 1 else 1


def _degree_based(graph: _BaseGraph[Any], degree: Any) -> dict[Any, float]:
    if len(graph) <= 1:  # convention shared with networkx: a lone node is fully central
        return dict.fromkeys(graph, 1.0)
    s = _scale(graph)
    return {v: degree(v) * s for v in graph}


def degree_centrality(graph: _BaseGraph[Any]) -> dict[Any, float]:
    """Degree divided by ``n - 1``, the largest degree possible.

    For a :class:`DiGraph` the degree is in-degree plus out-degree, so values
    can be as high as 2.

    >>> from graphwise import Graph
    >>> degree_centrality(Graph([("hub", "a"), ("hub", "b"), ("hub", "c")]))["hub"]
    1.0
    """
    return _degree_based(graph, graph.degree)  # type: ignore[attr-defined]


def in_degree_centrality(graph: _BaseGraph[Any]) -> dict[Any, float]:
    """In-degree divided by ``n - 1``. (DiGraph only.)"""
    if not graph.is_directed:
        raise TypeError("in_degree_centrality requires a DiGraph")
    return _degree_based(graph, graph.in_degree)  # type: ignore[attr-defined]


def out_degree_centrality(graph: _BaseGraph[Any]) -> dict[Any, float]:
    """Out-degree divided by ``n - 1``. (DiGraph only.)"""
    if not graph.is_directed:
        raise TypeError("out_degree_centrality requires a DiGraph")
    return _degree_based(graph, graph.out_degree)  # type: ignore[attr-defined]


def _distances(graph: _BaseGraph[Any], source: Any, weighted: bool) -> dict[Any, float]:
    if weighted:
        return _dijkstra(graph._adj, source)[0]
    return _bfs_paths(graph, source)[0]


def closeness_centrality(
    graph: _BaseGraph[Any], *, weighted: bool = True, wf_improved: bool = True
) -> dict[Any, float]:
    """Closeness: ``(r - 1) / Σ d(u, v)`` over the ``r`` nodes ``u`` can reach.

    The reciprocal of the average distance from ``u`` to the nodes it can
    reach. With ``wf_improved=True`` (Wasserman & Faust) the score is also
    multiplied by ``(r - 1) / (n - 1)``, so a node that reaches only a small
    corner of a disconnected graph is not over-rated.

    >>> from graphwise import Graph
    >>> c = closeness_centrality(Graph([(1, 2), (2, 3), (3, 4)]))
    >>> round(c[2], 3), round(c[1], 3)
    (0.75, 0.5)

    References: Freeman, L. C. (1979). Centrality in social networks:
    conceptual clarification. *Social Networks* 1(3).
    """
    n = len(graph)
    out = {}
    for u in graph:
        dist = _distances(graph, u, weighted)
        total = sum(dist.values())
        score = 0.0
        if total > 0 and n > 1:
            reach = len(dist) - 1
            score = reach / total
            if wf_improved:
                score *= reach / (n - 1)
        out[u] = score
    return out


def harmonic_centrality(
    graph: _BaseGraph[Any], *, weighted: bool = True, normalized: bool = False
) -> dict[Any, float]:
    """Harmonic centrality: ``Σ 1 / d(u, v)`` over every ``v ≠ u``.

    An unreachable node adds ``1/∞ = 0``, so unlike closeness this stays
    well-defined on disconnected graphs. With ``normalized=True`` the sum is
    divided by ``n - 1``, which puts it in [0, 1] for unit weights. Pairs at
    distance 0 (joined by zero-weight edges) are skipped.

    >>> from graphwise import Graph
    >>> harmonic_centrality(Graph([(1, 2), (2, 3)]))[2]
    2.0

    References: Marchiori & Latora (2000). Harmony in the small-world.
    *Physica A* 285.
    """
    out = {}
    for u in graph:
        dist = _distances(graph, u, weighted)
        score = sum(1 / d for d in dist.values() if d != 0)
        out[u] = score * _scale(graph) if normalized else score
    return out


def _brandes_sssp(
    adj: dict[Any, dict[Any, float]], s: Any, weighted: bool
) -> tuple[list[Any], dict[Any, list[Any]], dict[Any, float]]:
    """Return ``(S, P, sigma)``.

    ``S`` is the nodes in order of non-decreasing distance from ``s``, ``P``
    maps each node to its predecessors on shortest paths, and ``sigma`` counts
    the shortest paths to each node.
    """
    order: list[Any] = []
    preds: dict[Any, list[Any]] = {v: [] for v in adj}
    sigma: dict[Any, float] = dict.fromkeys(adj, 0.0)
    sigma[s] = 1.0
    dist: dict[Any, float] = {}
    if not weighted:
        dist[s] = 0
        q = deque([s])
        while q:
            v = q.popleft()
            order.append(v)
            for w in adj[v]:
                if w not in dist:
                    dist[w] = dist[v] + 1
                    q.append(w)
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    preds[w].append(v)
        return order, preds, sigma

    seen = {s: 0.0}
    tie = count()
    heap: list[tuple[float, int, Any, Any]] = [(0.0, next(tie), None, s)]
    while heap:
        d, _, pred, v = heapq.heappop(heap)
        if v in dist:
            continue
        if pred is not None:
            sigma[v] += sigma[pred]
        order.append(v)
        dist[v] = d
        for w, wt in adj[v].items():
            vw = d + wt
            if w not in dist and (w not in seen or vw < seen[w]):
                seen[w] = vw
                heapq.heappush(heap, (vw, next(tie), v, w))
                sigma[w] = 0.0
                preds[w] = [v]
            elif w not in dist and vw == seen[w]:  # another shortest path, same length
                sigma[w] += sigma[v]
                preds[w].append(v)
    return order, preds, sigma


def betweenness_centrality(
    graph: _BaseGraph[Any], *, normalized: bool = True, weighted: bool = True
) -> dict[Any, float]:
    """Brandes' algorithm. The share of shortest paths that pass through each node.

    ``BC(v) = Σ σ_st(v) / σ_st`` over all pairs ``s ≠ v ≠ t``. ``σ_st`` is the
    number of shortest ``s -> t`` paths, and ``σ_st(v)`` is how many of them
    pass through ``v``.

    Brandes' insight is that this can be computed without listing any pairs.
    After one shortest-path search from ``s``, a single backward sweep in order
    of decreasing distance builds up each node's *dependency*
    ``δ_s(v) = Σ_{w : v ∈ P(w)} (σ_sv / σ_sw) · (1 + δ_s(w))``.

    ``normalized=True`` divides by ``(n - 1)(n - 2)``, the number of ordered
    pairs. Undirected graphs count each pair once. The results match networkx.

    Time O(VE) unweighted, O(VE + V² log V) weighted.

    >>> from graphwise import Graph
    >>> betweenness_centrality(Graph([(1, 2), (2, 3)]), normalized=False)
    {1: 0.0, 2: 1.0, 3: 0.0}

    References: Brandes, U. (2001). A faster algorithm for betweenness
    centrality. *J. Mathematical Sociology* 25(2).
    """
    adj = graph._adj
    bc: dict[Any, float] = dict.fromkeys(adj, 0.0)
    for s in adj:
        order, preds, sigma = _brandes_sssp(adj, s, weighted)
        delta = dict.fromkeys(order, 0.0)
        while order:
            w = order.pop()
            coeff = (1 + delta[w]) / sigma[w]
            for v in preds[w]:
                delta[v] += sigma[v] * coeff
            if w != s:
                bc[w] += delta[w]
    n = len(adj)
    if normalized:
        scale = 1 / ((n - 1) * (n - 2)) if n > 2 else None
    else:
        scale = None if graph.is_directed else 0.5
    if scale is not None:
        bc = {v: c * scale for v, c in bc.items()}
    return bc


def pagerank(
    graph: _BaseGraph[Any],
    alpha: float = 0.85,
    *,
    personalization: Mapping[Hashable, float] | None = None,
    weighted: bool = True,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> dict[Any, float]:
    """PageRank by power iteration. Returns a dict of scores that sums to 1.

    Picture a random surfer. With probability ``alpha`` they follow an
    outgoing edge, chosen in proportion to its weight. Otherwise they
    *teleport* to a node drawn from ``personalization`` (uniform by default).
    A surfer at a node with no out-links (a dangling node) always teleports.
    PageRank is the stationary distribution of this Markov chain.

    Setting ``personalization`` gives *personalized PageRank*, which ranks
    nodes by how close they are to a seed set. It is widely used for
    recommendations and for spreading fraud or risk scores through a network.

    Raises :class:`GraphError` if the iteration does not converge within
    ``max_iter`` steps.

    >>> from graphwise import DiGraph
    >>> pr = pagerank(DiGraph([("a", "b"), ("b", "c"), ("c", "a"), ("d", "c")]))
    >>> max(pr, key=pr.get)
    'c'

    References: Page, Brin, Motwani & Winograd (1999). The PageRank citation
    ranking: bringing order to the web. Stanford InfoLab.
    """
    adj = graph._adj
    n = len(adj)
    if n == 0:
        return {}
    if personalization is None:
        p = dict.fromkeys(adj, 1.0 / n)
    else:
        unknown = set(personalization) - set(adj)
        if unknown:
            raise GraphError(f"personalization has nodes not in the graph: {unknown}")
        total = float(sum(personalization.values()))
        if total <= 0:
            raise ValueError("personalization values must sum to a positive number")
        p = {v: personalization.get(v, 0) / total for v in adj}

    # Row-normalise the out-edges, so each row is a probability distribution.
    out_w = {u: (sum(nbrs.values()) if weighted else len(nbrs)) for u, nbrs in adj.items()}
    dangling = [u for u, w in out_w.items() if w == 0]

    x = dict.fromkeys(adj, 1.0 / n)
    for _ in range(max_iter):
        last = x
        x = dict.fromkeys(adj, 0.0)
        dangle_sum = alpha * sum(last[u] for u in dangling)
        for u, nbrs in adj.items():
            if out_w[u] == 0:
                continue
            share = alpha * last[u] / out_w[u]
            for v, w in nbrs.items():
                x[v] += share * (w if weighted else 1)
        for v in x:
            x[v] += (dangle_sum + (1.0 - alpha)) * p[v]
        if sum(abs(x[v] - last[v]) for v in x) < n * tol:
            return x
    raise GraphError(f"pagerank failed to converge in {max_iter} iterations")
