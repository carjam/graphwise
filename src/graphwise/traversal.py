"""Graph traversal: breadth-first search, depth-first search and random walks.

These are the primitives most other graph algorithms are built from. BFS
visits nodes in order of hop distance, so it finds shortest paths in
unweighted graphs. DFS goes as deep as it can before backtracking, which is
what cycle detection, topological sorting and Tarjan's algorithms rely on.
"""

from __future__ import annotations

import random
from collections.abc import Hashable, Iterator
from typing import Any

from .graph import _BaseGraph

__all__ = ["bfs", "bfs_layers", "dfs", "random_walk"]


def bfs(graph: _BaseGraph[Any], source: Hashable) -> Iterator[Any]:
    """Yield the nodes reachable from ``source`` in breadth-first order.

    Time O(V + E), space O(V).

    >>> from graphwise import Graph
    >>> list(bfs(Graph([(1, 2), (1, 3), (2, 4)]), 1))
    [1, 2, 3, 4]
    """
    for layer in bfs_layers(graph, source):
        yield from layer


def bfs_layers(graph: _BaseGraph[Any], source: Hashable) -> Iterator[list[Any]]:
    """Yield lists of nodes grouped by hop distance from ``source``.

    Layer ``k`` holds every node whose shortest unweighted path from
    ``source`` has ``k`` edges. Time O(V + E).

    >>> from graphwise import Graph
    >>> list(bfs_layers(Graph([(1, 2), (1, 3), (2, 4)]), 1))
    [[1], [2, 3], [4]]
    """
    graph._check_node(source)
    adj = graph._adj
    seen = {source}
    layer = [source]
    while layer:
        yield layer
        nxt = []
        for u in layer:
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    nxt.append(v)
        layer = nxt


def dfs(graph: _BaseGraph[Any], source: Hashable) -> Iterator[Any]:
    """Yield the nodes reachable from ``source`` in depth-first preorder.

    The order matches the textbook recursive DFS, but the implementation uses
    an explicit stack, so long paths cannot hit Python's recursion limit.
    Time O(V + E).

    >>> from graphwise import Graph
    >>> list(dfs(Graph([(1, 2), (1, 3), (2, 4)]), 1))
    [1, 2, 4, 3]
    """
    graph._check_node(source)
    adj = graph._adj
    seen = {source}
    yield source
    # A stack of neighbour iterators: each entry is one paused recursive call.
    stack: list[Iterator[Any]] = [iter(adj[source])]
    while stack:
        for v in stack[-1]:
            if v not in seen:
                seen.add(v)
                yield v
                stack.append(iter(adj[v]))
                break
        else:
            stack.pop()


def random_walk(
    graph: _BaseGraph[Any],
    start: Hashable,
    steps: int,
    *,
    weighted: bool = False,
    seed: int | random.Random | None = None,
) -> list[Any]:
    """Take a random walk of up to ``steps`` steps from ``start``.

    Each step moves to a neighbour chosen uniformly at random, or with
    probability proportional to edge weight when ``weighted=True``. The walk
    ends early at a node with no outgoing edges. It returns the visited nodes,
    ``start`` included, so a full walk has ``steps + 1`` entries.

    Random walks underlie PageRank, node2vec/DeepWalk embeddings, Monte Carlo
    estimates of hitting times, and sampling from very large graphs.

    >>> from graphwise import DiGraph
    >>> random_walk(DiGraph([(1, 2), (2, 3)]), 1, steps=5, seed=0)
    [1, 2, 3]
    """
    if steps < 0:
        raise ValueError("steps must be non-negative")
    graph._check_node(start)
    rng = seed if isinstance(seed, random.Random) else random.Random(seed)
    adj = graph._adj
    walk = [start]
    node = start
    for _ in range(steps):
        nbrs = adj[node]
        if not nbrs:
            break
        if weighted:
            weights = list(nbrs.values())
            if any(w < 0 for w in weights):
                raise ValueError("weighted random walk requires non-negative weights")
            if sum(weights) == 0:
                break
            node = rng.choices(list(nbrs), weights=weights)[0]
        else:
            node = rng.choice(list(nbrs))
        walk.append(node)
    return walk
