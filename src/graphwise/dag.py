"""Directed acyclic graphs: topological sorting and cycle detection.

A topological order lists the nodes so that every edge ``u -> v`` has ``u``
before ``v``. Such an order exists exactly when the graph has no directed
cycle. Build systems, package managers, spreadsheet recalculation, task
schedulers and data pipelines all depend on it.

Two classic algorithms:

* **Kahn (1962)**, BFS-based. Repeatedly remove a node with no incoming edges
  ("peeling the onion"). It also returns the order level by level, which is
  useful for running independent tasks in parallel.
* **Tarjan (1976)**, DFS-based. List nodes in reverse order of DFS finish
  time. A back edge to a node still on the DFS stack means a cycle.

Both run in O(V + E) time.
"""

from __future__ import annotations

from typing import Any

from .exceptions import NotADAG
from .graph import DiGraph

__all__ = [
    "topological_sort",
    "topological_sort_kahn",
    "topological_sort_dfs",
    "topological_generations",
    "is_dag",
    "find_cycle",
]


def _require_directed(graph: Any, name: str) -> None:
    if not getattr(graph, "is_directed", False):
        raise TypeError(f"{name} requires a DiGraph")


def topological_sort_kahn(graph: DiGraph[Any]) -> list[Any]:
    """Topologically sort ``graph`` with Kahn's algorithm (BFS).

    Ties go to the earliest-inserted node. Raises :class:`NotADAG` if the graph
    has a cycle.

    >>> from graphwise import DiGraph
    >>> topological_sort_kahn(DiGraph([("shirt", "tie"), ("tie", "jacket"),
    ...                                ("pants", "shoes"), ("pants", "jacket")]))
    ['shirt', 'pants', 'tie', 'shoes', 'jacket']
    """
    return [n for gen in topological_generations(graph) for n in gen]


def topological_generations(graph: DiGraph[Any]) -> list[list[Any]]:
    """Group the nodes into layers that can be processed in parallel.

    Layer 0 holds the nodes with no prerequisites. Every node in layer ``k``
    depends only on nodes in earlier layers. The number of layers is the
    length of the longest path plus one: the critical path of a schedule.

    >>> from graphwise import DiGraph
    >>> topological_generations(DiGraph([(1, 3), (2, 3), (3, 4)]))
    [[1, 2], [3], [4]]
    """
    _require_directed(graph, "topological sort")
    in_degree = {v: len(preds) for v, preds in graph._pred.items()}
    layer = [v for v, d in in_degree.items() if d == 0]
    out = []
    emitted = 0
    while layer:
        out.append(layer)
        emitted += len(layer)
        nxt = []
        for u in layer:
            for v in graph._adj[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    nxt.append(v)
        layer = nxt
    if emitted != len(graph):
        raise NotADAG("graph contains a cycle; no topological order exists")
    return out


def topological_sort_dfs(graph: DiGraph[Any]) -> list[Any]:
    """Topologically sort ``graph`` by reverse DFS post-order (Tarjan).

    Uses three colours: white is unvisited, grey is on the current DFS path,
    and black is finished. Reaching a grey node means a cycle. The DFS keeps
    an explicit stack, so deep graphs cannot overflow the recursion limit.
    Raises :class:`NotADAG` if the graph has a cycle.

    >>> from graphwise import DiGraph
    >>> topological_sort_dfs(DiGraph([(5, 2), (5, 0), (4, 0), (4, 1), (2, 3), (3, 1)]))
    [4, 5, 0, 2, 3, 1]
    """
    order = _dfs_postorder_or_cycle(graph)
    if isinstance(order, tuple):
        raise NotADAG(f"graph contains a cycle: {list(order)}")
    order.reverse()
    return order


def _dfs_postorder_or_cycle(graph: DiGraph[Any]) -> list[Any] | tuple[Any, ...]:
    """Return the DFS post-order as a list, or the first cycle found as a tuple."""
    _require_directed(graph, "topological sort")
    adj = graph._adj
    GREY, BLACK = 1, 2
    colour: dict[Any, int] = {}
    post: list[Any] = []
    for root in adj:
        if root in colour:
            continue
        colour[root] = GREY
        path = [root]
        stack = [iter(adj[root])]
        while stack:
            for v in stack[-1]:
                c = colour.get(v)
                if c is None:
                    colour[v] = GREY
                    path.append(v)
                    stack.append(iter(adj[v]))
                    break
                if c == GREY:  # back edge: a cycle
                    return (*tuple(path[path.index(v) :]), v)
            else:
                u = path.pop()
                stack.pop()
                colour[u] = BLACK
                post.append(u)
    return post


def topological_sort(graph: DiGraph[Any], method: str = "kahn") -> list[Any]:
    """Topologically sort ``graph`` using ``method``, either ``"kahn"`` or ``"dfs"``."""
    if method == "kahn":
        return topological_sort_kahn(graph)
    if method == "dfs":
        return topological_sort_dfs(graph)
    raise ValueError(f"unknown method {method!r}; use 'kahn' or 'dfs'")


def is_dag(graph: DiGraph[Any]) -> bool:
    """Return True if ``graph`` is directed and has no cycle."""
    if not getattr(graph, "is_directed", False):
        return False
    return not isinstance(_dfs_postorder_or_cycle(graph), tuple)


def find_cycle(graph: DiGraph[Any]) -> list[Any] | None:
    """Return one directed cycle as ``[v0, v1, ..., v0]``, or None if acyclic.

    >>> from graphwise import DiGraph
    >>> find_cycle(DiGraph([("a", "b"), ("b", "c"), ("c", "a")]))
    ['a', 'b', 'c', 'a']
    """
    result = _dfs_postorder_or_cycle(graph)
    return list(result) if isinstance(result, tuple) else None
