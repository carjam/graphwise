"""Connectivity: components, strongly connected components, bridges, cut vertices.

* **Connected components** answer "which nodes can reach each other?" in an
  undirected graph.
* **Strongly connected components (SCCs)** answer the same question for a
  directed graph, where reaching ``v`` from ``u`` and ``u`` from ``v`` must
  both hold. Shrinking each SCC to a single node always leaves a DAG (the
  *condensation*).
* **Bridges** are edges, and **articulation points** (cut vertices) are
  nodes, whose removal disconnects the graph. They are the single points of
  failure in a network.

Tarjan's algorithms find SCCs, bridges and articulation points in a single
O(V + E) DFS. Each node is given ``disc[v]``, its DFS discovery time, and
``low[v]``, the smallest discovery time reachable from ``v``'s DFS subtree
using at most one back edge.

* For a tree edge ``u -> v``: if ``low[v] > disc[u]``, nothing below ``v`` can
  get back above ``u`` except through this edge, so ``(u, v)`` is a bridge.
* If ``low[v] >= disc[u]`` and ``u`` is not the root, then ``u`` is an
  articulation point. The root is one when it has two or more DFS children.
* In the SCC version, a node with ``low[v] == disc[v]`` is the root of a
  component, which is popped off the stack.

Every DFS here keeps an explicit stack, so graphs with long paths (over about
1000 nodes) do not hit Python's recursion limit.

References
----------
* Tarjan, R. E. (1972). Depth-first search and linear graph algorithms.
  *SIAM J. Computing* 1(2).
* Hopcroft, J. & Tarjan, R. E. (1973). Algorithm 447: efficient algorithms for
  graph manipulation. *CACM* 16(6).
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from .graph import DiGraph, Graph, _BaseGraph, _undirected_adj

__all__ = [
    "connected_components",
    "is_connected",
    "strongly_connected_components",
    "condensation",
    "bridges",
    "articulation_points",
]


def connected_components(graph: _BaseGraph[Any]) -> list[set[Any]]:
    """Return the connected components as a list of sets.

    For a :class:`DiGraph`, edge direction is ignored, which gives the
    *weakly* connected components. Time O(V + E).

    >>> from graphwise import Graph
    >>> connected_components(Graph([(1, 2), (3, 4)], nodes=[5]))
    [{5}, {1, 2}, {3, 4}]
    """
    adj = _undirected_adj(graph)
    seen: set[Any] = set()
    components = []
    for root in adj:
        if root in seen:
            continue
        seen.add(root)
        comp = {root}
        frontier = [root]
        while frontier:
            u = frontier.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    comp.add(v)
                    frontier.append(v)
        components.append(comp)
    return components


def is_connected(graph: _BaseGraph[Any]) -> bool:
    """Return True if the graph has exactly one (weakly) connected component."""
    if len(graph) == 0:
        raise ValueError("connectivity is undefined for the empty graph")
    return len(connected_components(graph)) == 1


def strongly_connected_components(graph: DiGraph[Any]) -> list[set[Any]]:
    """Tarjan's algorithm. Returns the SCCs in reverse topological order.

    Each SCC comes out only after every SCC it can reach, so the *last*
    component is a source in the condensation DAG.

    Time O(V + E).

    >>> from graphwise import DiGraph
    >>> g = DiGraph([(0, 1), (1, 2), (2, 0), (1, 3), (3, 4), (4, 5), (5, 3)])
    >>> strongly_connected_components(g)
    [{3, 4, 5}, {0, 1, 2}]
    """
    if not graph.is_directed:
        raise TypeError("strongly connected components require a DiGraph")
    adj = graph._adj
    disc: dict[Any, int] = {}
    low: dict[Any, int] = {}
    stack: list[Any] = []
    on_stack: set[Any] = set()
    result: list[set[Any]] = []
    clock = 0
    for root in adj:
        if root in disc:
            continue
        disc[root] = low[root] = clock
        clock += 1
        stack.append(root)
        on_stack.add(root)
        work: list[tuple[Any, Iterator[Any]]] = [(root, iter(adj[root]))]
        while work:
            v, it = work[-1]
            for w in it:
                if w not in disc:  # tree edge: descend
                    disc[w] = low[w] = clock
                    clock += 1
                    stack.append(w)
                    on_stack.add(w)
                    work.append((w, iter(adj[w])))
                    break
                if w in on_stack:  # back or cross edge within the current SCC
                    low[v] = min(low[v], disc[w])
            else:  # v is finished
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[v])
                if low[v] == disc[v]:  # v is the root of an SCC
                    comp = set()
                    while True:
                        w = stack.pop()
                        on_stack.discard(w)
                        comp.add(w)
                        if w == v:
                            break
                    result.append(comp)
    return result


def condensation(graph: DiGraph[Any]) -> tuple[DiGraph[int], dict[Any, int]]:
    """Collapse each SCC to a single node. The result is always a DAG.

    Returns ``(dag, membership)``. ``dag`` has nodes ``0..k-1``, numbered in
    the order :func:`strongly_connected_components` returns the SCCs, and
    ``membership`` maps each original node to its SCC's number. Every DAG
    algorithm, such as topological sort or longest path, can then run on the
    condensation.

    >>> from graphwise import DiGraph
    >>> dag, member = condensation(DiGraph([(1, 2), (2, 1), (2, 3)]))
    >>> dag.edges(), member[1] == member[2] != member[3]
    ([(1, 0, 1)], True)
    """
    sccs = strongly_connected_components(graph)
    member = {v: i for i, comp in enumerate(sccs) for v in comp}
    dag: DiGraph[int] = DiGraph(nodes=range(len(sccs)))
    for u, v, _ in graph.edges():
        cu, cv = member[u], member[v]
        if cu != cv:
            dag.add_edge(cu, cv)
    return dag, member


_NO_PARENT = object()


def _lowpoint_dfs(graph: Graph[Any]) -> tuple[list[tuple[Any, Any]], set[Any]]:
    """One iterative Hopcroft-Tarjan DFS that finds both bridges and cut vertices."""
    if graph.is_directed:
        raise TypeError(
            "bridges and articulation points are defined for undirected graphs; "
            "call graph.to_undirected() first"
        )
    adj = graph._adj
    disc: dict[Any, int] = {}
    low: dict[Any, int] = {}
    found_bridges: list[tuple[Any, Any]] = []
    cut_vertices: set[Any] = set()
    clock = 0
    for root in adj:
        if root in disc:
            continue
        disc[root] = low[root] = clock
        clock += 1
        root_children = 0
        work: list[tuple[Any, Any, Iterator[Any]]] = [(root, _NO_PARENT, iter(adj[root]))]
        while work:
            u, parent, it = work[-1]
            for v in it:
                if v in (u, parent):  # skip self-loops and the tree edge back up
                    continue
                if v in disc:  # back edge
                    low[u] = min(low[u], disc[v])
                else:
                    disc[v] = low[v] = clock
                    clock += 1
                    work.append((v, u, iter(adj[v])))
                    break
            else:  # u is finished: report to its parent
                work.pop()
                if parent is _NO_PARENT:
                    continue
                low[parent] = min(low[parent], low[u])
                if low[u] > disc[parent]:
                    found_bridges.append((parent, u))
                if parent == root:
                    root_children += 1
                elif low[u] >= disc[parent]:
                    cut_vertices.add(parent)
        if root_children > 1:
            cut_vertices.add(root)
    return found_bridges, cut_vertices


def bridges(graph: Graph[Any]) -> list[tuple[Any, Any]]:
    """Return every bridge: an edge whose removal adds a connected component.

    Time O(V + E).

    >>> from graphwise import Graph
    >>> bridges(Graph([(0, 1), (1, 2), (2, 0), (1, 3), (3, 4), (4, 5), (5, 3)]))
    [(1, 3)]
    """
    return _lowpoint_dfs(graph)[0]


def articulation_points(graph: Graph[Any]) -> set[Any]:
    """Return every articulation point: a node whose removal adds a component.

    Time O(V + E).

    >>> from graphwise import Graph
    >>> sorted(articulation_points(Graph([(0, 1), (1, 2), (2, 0), (1, 3), (3, 4)])))
    [1, 3]
    """
    return _lowpoint_dfs(graph)[1]
