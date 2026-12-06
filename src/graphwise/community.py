"""Community structure: clustering coefficients, modularity, label propagation, Louvain.

Real networks are rarely uniform. They have dense pockets, such as friend
groups, fraud rings, functional modules in protein networks, or desks that
trade with each other, joined by sparser links. This module measures that
structure and finds it.

* **Clustering coefficient**: how close a node's neighbours are to forming a
  clique ("are my friends friends with each other?").
* **Modularity**: how much denser the edges inside communities are than a
  random graph with the same degrees would give.
* **Label propagation**: near-linear-time community detection, in which every
  node repeatedly adopts the label most common among its neighbours. The
  semi-supervised variant spreads a few known labels to the rest of the graph.
* **Louvain**: greedy, multi-level modularity optimisation. It is the standard
  first choice for community detection on large graphs.

Community detection here ignores edge direction. Pass a :class:`DiGraph` and
it is treated as undirected.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping
from typing import Any

from .graph import Graph, _BaseGraph, _undirected_adj

__all__ = [
    "clustering",
    "average_clustering",
    "approximate_average_clustering",
    "modularity",
    "label_propagation",
    "propagate_labels",
    "louvain",
]

Adj = dict[Any, dict[Any, float]]


def _rng(seed: int | random.Random | None) -> random.Random:
    return seed if isinstance(seed, random.Random) else random.Random(seed)


# --------------------------------------------------------------------------
# Clustering coefficients
# --------------------------------------------------------------------------
def clustering(graph: Graph[Any], *, weighted: bool = False) -> dict[Any, float]:
    """Local clustering coefficient of every node in an undirected graph.

    ``C(u) = 2 · T(u) / (deg(u) · (deg(u) - 1))``. ``T(u)`` is the number of
    triangles through ``u``, which is the fraction of the possible links among
    ``u``'s neighbours that actually exist. Self-loops are ignored.

    With ``weighted=True`` each triangle counts as the geometric mean of its
    three edge weights, after dividing by the largest weight in the graph
    (Onnela et al. 2005). This matches networkx.

    >>> from graphwise import Graph
    >>> clustering(Graph([(1, 2), (2, 3), (3, 1), (3, 4)]))
    {1: 1.0, 2: 1.0, 3: 0.3333333333333333, 4: 0.0}

    References: Watts, D. J. & Strogatz, S. H. (1998). Collective dynamics of
    'small-world' networks. *Nature* 393.
    """
    if graph.is_directed:
        raise TypeError("clustering requires an undirected Graph; use graph.to_undirected()")
    adj = graph._adj
    max_w = max((w for nbrs in adj.values() for w in nbrs.values()), default=1) or 1
    out = {}
    for i, nbrs in adj.items():
        i_nbrs = set(nbrs) - {i}
        d = len(i_nbrs)
        if d < 2:
            out[i] = 0.0
            continue
        total = 0.0
        seen: set[Any] = set()
        for j in i_nbrs:
            seen.add(j)
            for k in i_nbrs & (set(adj[j]) - seen):  # each triangle once per i
                if weighted:
                    total += (adj[i][j] * adj[j][k] * adj[k][i] / max_w**3) ** (1 / 3)
                else:
                    total += 1
        out[i] = 2 * total / (d * (d - 1))
    return out


def average_clustering(graph: Graph[Any], *, weighted: bool = False) -> float:
    """Mean of :func:`clustering` over all nodes, with zeros included."""
    if len(graph) == 0:
        raise ValueError("average clustering is undefined for the empty graph")
    c = clustering(graph, weighted=weighted)
    return sum(c.values()) / len(c)


def approximate_average_clustering(
    graph: Graph[Any], trials: int = 1000, *, seed: int | random.Random | None = None
) -> float:
    """Estimate :func:`average_clustering` by random sampling, in O(trials) time.

    Each trial picks a random node and two of its neighbours, and checks
    whether those two are linked. The fraction of closed triangles is an
    unbiased estimate of the average clustering. The standard error is at most
    ``0.5 / sqrt(trials)``, whatever the graph size, which makes this the way
    to go on graphs too large for the exact method.

    References: Schank, T. & Wagner, D. (2005). Approximating clustering
    coefficient and transitivity. *JGAA* 9(2).
    """
    if graph.is_directed:
        raise TypeError("clustering requires an undirected Graph; use graph.to_undirected()")
    if len(graph) == 0:
        raise ValueError("average clustering is undefined for the empty graph")
    rng = _rng(seed)
    adj = graph._adj
    nodes = list(adj)
    closed = 0
    for _ in range(trials):
        u = rng.choice(nodes)
        nbrs = [v for v in adj[u] if v != u]
        if len(nbrs) < 2:
            continue
        a, b = rng.sample(nbrs, 2)
        if b in adj[a]:
            closed += 1
    return closed / trials


# --------------------------------------------------------------------------
# Modularity
# --------------------------------------------------------------------------
def _check_partition(nodes: Iterable[Any], communities: Iterable[Iterable[Any]]) -> list[set[Any]]:
    comms = [set(c) for c in communities]
    seen: set[Any] = set()
    for c in comms:
        if seen & c:
            raise ValueError("communities overlap; they must form a partition")
        seen |= c
    if seen != set(nodes):
        raise ValueError("communities must cover every node exactly once")
    return comms


def modularity(
    graph: _BaseGraph[Any],
    communities: Iterable[Iterable[Hashable]],
    *,
    resolution: float = 1.0,
    weighted: bool = True,
) -> float:
    """Newman-Girvan modularity of a partition of the nodes.

    Undirected: ``Q = Σ_c [ L_c / m - γ (d_c / 2m)² ]``. ``L_c`` is the weight
    inside community ``c``, ``d_c`` is the total degree of its nodes, and
    ``m`` is the total edge weight. Directed graphs use the out-degree times
    in-degree form (Leicht & Newman, 2008). ``Q`` is at most 1. Values above
    about 0.3 usually mean real community structure. A larger ``resolution``
    (γ) favours smaller communities.

    >>> from graphwise import Graph
    >>> g = Graph([(1, 2), (2, 3), (3, 1), (4, 5), (5, 6), (6, 4), (3, 4)])
    >>> round(modularity(g, [{1, 2, 3}, {4, 5, 6}]), 4)
    0.3571

    References: Newman, M. E. J. & Girvan, M. (2004). Finding and evaluating
    community structure in networks. *Phys. Rev. E* 69.
    """
    comms = _check_partition(graph, communities)
    adj = graph._adj

    def wt(w: float) -> float:
        return w if weighted else 1

    out_deg: dict[Any, float] = defaultdict(float)
    in_deg: dict[Any, float] = defaultdict(float)
    for u, v, w in graph.edges():
        out_deg[u] += wt(w)
        in_deg[v] += wt(w)
        if not graph.is_directed:  # an undirected edge adds to both endpoints' degree
            out_deg[v] += wt(w)
            in_deg[u] += wt(w)
    deg_sum = sum(out_deg.values())
    if deg_sum == 0:
        raise ValueError("modularity is undefined for a graph with no edge weight")
    if graph.is_directed:
        m = deg_sum
        norm = 1 / m**2
    else:
        m = deg_sum / 2
        norm = 1 / deg_sum**2

    q = 0.0
    for c in comms:
        internal = 0.0
        for u in c:
            for v, w in adj[u].items():
                if v in c:
                    internal += wt(w)
        if not graph.is_directed:
            loops = sum(wt(adj[u][u]) for u in c if u in adj[u])
            internal = (internal + loops) / 2  # each edge was seen from both ends
        out_sum = sum(out_deg[u] for u in c)
        in_sum = sum(in_deg[u] for u in c) if graph.is_directed else out_sum
        q += internal / m - resolution * out_sum * in_sum * norm
    return q


# --------------------------------------------------------------------------
# Label propagation
# --------------------------------------------------------------------------
def _label_votes(
    adj: Adj, node: Any, labels: Mapping[Any, Any], weighted: bool
) -> dict[Any, float]:
    votes: dict[Any, float] = defaultdict(float)
    for v, w in adj[node].items():
        if v != node and labels.get(v) is not None:
            votes[labels[v]] += w if weighted else 1
    return votes


def _propagate(
    adj: Adj,
    labels: dict[Any, Any],
    frozen: set[Any],
    weighted: bool,
    rng: random.Random,
    max_iter: int,
) -> dict[Any, Any]:
    nodes = [v for v in adj if v not in frozen]
    for _ in range(max_iter):
        rng.shuffle(nodes)
        changed = False
        for v in nodes:
            votes = _label_votes(adj, v, labels, weighted)
            if not votes:
                continue
            top = max(votes.values())
            best = [lbl for lbl, c in votes.items() if c == top]
            if labels[v] not in best:  # keep the current label on a tie, so it converges
                labels[v] = rng.choice(best)
                changed = True
        if not changed:
            break
    return labels


def label_propagation(
    graph: _BaseGraph[Any],
    *,
    weighted: bool = False,
    seed: int | random.Random | None = None,
    max_iter: int = 100,
) -> list[set[Any]]:
    """Asynchronous label propagation community detection (Raghavan et al., 2007).

    Every node starts with its own label. In a random order, each node takes
    the label most common among its neighbours (weighted by edge weight if
    ``weighted=True``), with ties broken at random. The process stops when
    every node already holds one of its neighbourhood's top labels. Each pass
    costs O(E), and only a few passes are usually needed.

    The result depends on the random order, so pass ``seed`` for
    reproducibility.

    >>> from graphwise import Graph
    >>> g = Graph([(1, 2), (2, 3), (3, 1), (4, 5), (5, 6), (6, 4)])
    >>> sorted(sorted(c) for c in label_propagation(g, seed=1))
    [[1, 2, 3], [4, 5, 6]]

    References: Raghavan, Albert & Kumara (2007). Near linear time algorithm to
    detect community structures in large-scale networks. *Phys. Rev. E* 76.
    """
    adj = _undirected_adj(graph)
    labels = {v: i for i, v in enumerate(adj)}
    labels = _propagate(adj, labels, set(), weighted, _rng(seed), max_iter)
    groups: dict[Any, set[Any]] = defaultdict(set)
    for v, lbl in labels.items():
        groups[lbl].add(v)
    return list(groups.values())


def propagate_labels(
    graph: _BaseGraph[Any],
    seed_labels: Mapping[Hashable, Hashable],
    *,
    weighted: bool = False,
    seed: int | random.Random | None = None,
    max_iter: int = 100,
) -> dict[Any, Any]:
    """Semi-supervised label propagation: spread a few known labels to the rest.

    Nodes listed in ``seed_labels`` keep their label throughout. The other
    nodes start unlabelled and take the majority label among their labelled
    neighbours. A node that no seed can reach ends up labelled ``None``.

    Typical uses: classify accounts from a handful of confirmed fraud cases,
    tag documents from a few hand-labelled examples, or assign sectors in a
    supply-chain graph.

    >>> from graphwise import Graph
    >>> g = Graph([("a", "b"), ("b", "c"), ("x", "y"), ("y", "z"), ("c", "x")])
    >>> propagate_labels(g, {"a": "red", "z": "blue"}, seed=0)["b"]
    'red'
    """
    adj = _undirected_adj(graph)
    for v in seed_labels:
        graph._check_node(v)
    labels: dict[Any, Any] = {v: seed_labels.get(v) for v in adj}
    return _propagate(adj, labels, set(seed_labels), weighted, _rng(seed), max_iter)


# --------------------------------------------------------------------------
# Louvain
# --------------------------------------------------------------------------
def _louvain_one_level(
    adj: Adj, resolution: float, rng: random.Random
) -> tuple[dict[Any, Any], bool]:
    """Local moving phase: move single nodes while modularity strictly improves."""
    # Weighted degree. A self-loop counts twice, as usual for undirected graphs.
    k = {u: sum(nbrs.values()) + nbrs.get(u, 0) for u, nbrs in adj.items()}
    m2 = sum(k.values())
    com = {u: u for u in adj}
    tot = dict(k)  # total degree of each community
    order = list(adj)
    rng.shuffle(order)
    improved = False
    moved = True
    while moved:
        moved = False
        for u in order:
            c_old = com[u]
            links: dict[Any, float] = defaultdict(float)
            for v, w in adj[u].items():
                if v != u:
                    links[com[v]] += w
            tot[c_old] -= k[u]  # take u out of its community
            # The gain from joining c is proportional to k_{u,in}(c) - γ·Σtot(c)·k_u / 2m.
            best_c = c_old
            best_gain = links.get(c_old, 0.0) - resolution * tot[c_old] * k[u] / m2
            for c, w_in in links.items():
                gain = w_in - resolution * tot[c] * k[u] / m2
                if gain > best_gain + 1e-12:
                    best_c, best_gain = c, gain
            tot[best_c] += k[u]
            if best_c != c_old:
                com[u] = best_c
                moved = improved = True
    return com, improved


def _aggregate(adj: Adj, com: dict[Any, Any]) -> Adj:
    """Turn each community into a single node. Internal weight becomes a self-loop."""
    new: dict[Any, dict[Any, float]] = defaultdict(lambda: defaultdict(float))
    for u, nbrs in adj.items():
        cu = com[u]
        new[cu]  # touch, so isolated communities stay in the graph
        for v, w in nbrs.items():
            cv = com[v]
            if u == v:
                new[cu][cu] += w
            elif cu == cv:
                new[cu][cu] += w / 2  # the internal edge is seen from both u and v
            else:
                new[cu][cv] += w
    return {u: dict(nbrs) for u, nbrs in new.items()}


def louvain(
    graph: _BaseGraph[Any],
    *,
    resolution: float = 1.0,
    weighted: bool = True,
    seed: int | random.Random | None = None,
) -> list[set[Any]]:
    """Louvain community detection by greedy, multi-level modularity optimisation.

    Two phases repeat until modularity stops improving:

    1. **Local moving.** Visit the nodes in random order. Move each node into
       the neighbouring community that raises modularity most, and keep going
       until no single move helps. The change in modularity from a move
       depends only on the node's links to the target community and that
       community's total degree, so each pass costs O(E).
    2. **Aggregation.** Merge each community into one "super-node". Edges
       between communities become weighted edges, and edges inside a
       community become a self-loop. Then run phase 1 again on the smaller
       graph.

    In practice it takes about O(E log V) time, and it scales to graphs with
    millions of edges. The result depends on the visit order, so pass
    ``seed`` for reproducibility. Communities come back largest first.

    >>> from graphwise import Graph
    >>> g = Graph([(1, 2), (2, 3), (3, 1), (4, 5), (5, 6), (6, 4), (3, 4)])
    >>> sorted(sorted(c) for c in louvain(g, seed=0))
    [[1, 2, 3], [4, 5, 6]]

    References: Blondel, Guillaume, Lambiotte & Lefebvre (2008). Fast unfolding
    of communities in large networks. *J. Stat. Mech.* P10008.
    """
    rng = _rng(seed)
    adj = _undirected_adj(graph)
    if not weighted:
        adj = {u: dict.fromkeys(nbrs, 1.0) for u, nbrs in adj.items()}
    members: dict[Any, set[Any]] = {u: {u} for u in adj}
    if not any(w for nbrs in adj.values() for w in nbrs.values()):  # no edge weight at all
        return list(members.values())
    while True:
        com, improved = _louvain_one_level(adj, resolution, rng)
        if not improved:
            break
        merged: dict[Any, set[Any]] = defaultdict(set)
        for u, c in com.items():
            merged[c] |= members[u]
        members = dict(merged)
        adj = _aggregate(adj, com)
    return sorted(members.values(), key=len, reverse=True)
