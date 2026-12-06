"""Weighted graph data structures.

Two classes share one adjacency-map representation:

* :class:`Graph`: undirected, so ``u - v`` and ``v - u`` are the same edge.
* :class:`DiGraph`: directed, so ``u -> v`` and ``v -> u`` are distinct edges.

Both store a dict of dicts, ``{u: {v: weight}}``. Membership tests, edge lookups
and inserts are O(1) on average, and iterating a node's neighbours is
O(degree). The graphs are *simple*: adding an edge that already exists
overwrites its weight rather than creating a parallel edge. Nodes can be any
hashable value.

Example
-------
>>> from graphwise import DiGraph
>>> g = DiGraph([("a", "b", 2), ("b", "c", 3)])
>>> g.weight("a", "b")
2
>>> sorted(g.successors("b"))
['c']
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Mapping
from types import MappingProxyType
from typing import Any, Generic, TypeVar

from .exceptions import EdgeNotFound, NodeNotFound

__all__ = ["Graph", "DiGraph", "Node", "EdgeSpec"]

Node = TypeVar("Node", bound=Hashable)
EdgeSpec = tuple[Any, Any] | tuple[Any, Any, float]
"""An edge given as ``(u, v)`` (weight 1) or ``(u, v, weight)``."""

_G = TypeVar("_G", bound="_BaseGraph[Any]")


class _BaseGraph(Generic[Node]):
    """Behaviour shared by :class:`Graph` and :class:`DiGraph`."""

    is_directed: bool = False

    def __init__(
        self,
        edges: Iterable[EdgeSpec] | None = None,
        *,
        nodes: Iterable[Node] | None = None,
    ) -> None:
        self._adj: dict[Node, dict[Node, float]] = {}
        if nodes is not None:
            self.add_nodes_from(nodes)
        if edges is not None:
            self.add_edges_from(edges)

    # ----------------------------------------------------------------- nodes
    def add_node(self, node: Node) -> None:
        """Add ``node``. Adding a node that already exists does nothing."""
        if node not in self._adj:
            self._adj[node] = {}

    def add_nodes_from(self, nodes: Iterable[Node]) -> None:
        """Add every node in ``nodes``."""
        for node in nodes:
            self.add_node(node)

    def has_node(self, node: Node) -> bool:
        """Return True if ``node`` is in the graph."""
        return node in self._adj

    def nodes(self) -> list[Node]:
        """Return the nodes, in insertion order."""
        return list(self._adj)

    def _check_node(self, node: Node) -> None:
        if node not in self._adj:
            raise NodeNotFound(f"node {node!r} is not in the graph")

    # ----------------------------------------------------------------- edges
    def add_edges_from(self, edges: Iterable[EdgeSpec]) -> None:
        """Add edges given as ``(u, v)`` or ``(u, v, weight)`` tuples."""
        for edge in edges:
            if len(edge) == 2:
                self.add_edge(edge[0], edge[1])
            elif len(edge) == 3:
                self.add_edge(edge[0], edge[1], edge[2])
            else:
                raise ValueError(f"edge must be (u, v) or (u, v, weight), got {edge!r}")

    def add_edge(self, u: Node, v: Node, weight: float = 1) -> None:  # pragma: no cover
        raise NotImplementedError

    def has_edge(self, u: Node, v: Node) -> bool:
        """Return True if the edge ``u -> v`` (or ``u - v``) exists."""
        return u in self._adj and v in self._adj[u]

    def weight(self, u: Node, v: Node) -> float:
        """Return the weight of edge ``(u, v)``. Raises :class:`EdgeNotFound`."""
        try:
            return self._adj[u][v]
        except KeyError:
            raise EdgeNotFound(f"edge ({u!r}, {v!r}) is not in the graph") from None

    def neighbors(self, node: Node) -> Iterator[Node]:
        """Iterate over the nodes adjacent to ``node`` (successors, if directed)."""
        self._check_node(node)
        return iter(self._adj[node])

    def __getitem__(self, node: Node) -> Mapping[Node, float]:
        """Read-only ``{neighbor: weight}`` view of ``node``'s outgoing edges."""
        self._check_node(node)
        return MappingProxyType(self._adj[node])

    # ------------------------------------------------------------ dunder/misc
    def __len__(self) -> int:
        return len(self._adj)

    def __iter__(self) -> Iterator[Node]:
        return iter(self._adj)

    def __contains__(self, node: object) -> bool:
        return node in self._adj

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self._adj == other._adj

    __hash__ = None  # type: ignore[assignment]  # mutable, so unhashable

    def __repr__(self) -> str:
        return f"{type(self).__name__}(nodes={len(self)}, edges={self.number_of_edges()})"

    def number_of_edges(self) -> int:  # pragma: no cover
        raise NotImplementedError

    def edges(self) -> list[tuple[Node, Node, float]]:  # pragma: no cover
        raise NotImplementedError

    def copy(self: _G) -> _G:
        """Return an independent copy of the graph."""
        new = type(self)()
        new.add_nodes_from(self._adj)
        new.add_edges_from(self.edges())
        return new

    def subgraph(self: _G, nodes: Iterable[Node]) -> _G:
        """Return a new graph with ``nodes`` and the edges between them."""
        keep = set(nodes)
        for n in keep:
            self._check_node(n)
        new = type(self)()
        new.add_nodes_from(n for n in self._adj if n in keep)
        new.add_edges_from(e for e in self.edges() if e[0] in keep and e[1] in keep)
        return new


class Graph(_BaseGraph[Node]):
    """An undirected, weighted, simple graph.

    >>> g = Graph([(1, 2), (2, 3, 5)])
    >>> g.has_edge(3, 2)
    True
    >>> g.degree(2)
    2
    """

    is_directed = False

    def add_edge(self, u: Node, v: Node, weight: float = 1) -> None:
        """Add the undirected edge ``u - v``. Missing endpoints are created."""
        self.add_node(u)
        self.add_node(v)
        self._adj[u][v] = weight
        self._adj[v][u] = weight

    def remove_edge(self, u: Node, v: Node) -> None:
        """Remove edge ``u - v``. Raises :class:`EdgeNotFound`."""
        if not self.has_edge(u, v):
            raise EdgeNotFound(f"edge ({u!r}, {v!r}) is not in the graph")
        del self._adj[u][v]
        self._adj[v].pop(u, None)  # already gone when u == v

    def remove_node(self, node: Node) -> None:
        """Remove ``node`` and every edge touching it."""
        self._check_node(node)
        for nbr in self._adj[node]:
            if nbr != node:
                del self._adj[nbr][node]
        del self._adj[node]

    def degree(self, node: Node) -> int:
        """Number of edges at ``node``. A self-loop counts twice."""
        self._check_node(node)
        nbrs = self._adj[node]
        return len(nbrs) + (1 if node in nbrs else 0)

    def number_of_edges(self) -> int:
        """Number of edges. Each undirected edge is counted once."""
        loops = sum(1 for n, nbrs in self._adj.items() if n in nbrs)
        return (sum(len(nbrs) for nbrs in self._adj.values()) + loops) // 2

    def edges(self) -> list[tuple[Node, Node, float]]:
        """Return every edge once, as ``(u, v, weight)``."""
        seen: set[Node] = set()
        out = []
        for u, nbrs in self._adj.items():
            for v, w in nbrs.items():
                if v not in seen:
                    out.append((u, v, w))
            seen.add(u)
        return out


class DiGraph(_BaseGraph[Node]):
    """A directed, weighted, simple graph.

    >>> g = DiGraph([(1, 2), (3, 2)])
    >>> g.in_degree(2), g.out_degree(2)
    (2, 0)
    >>> sorted(g.predecessors(2))
    [1, 3]
    """

    is_directed = True

    def __init__(
        self,
        edges: Iterable[EdgeSpec] | None = None,
        *,
        nodes: Iterable[Node] | None = None,
    ) -> None:
        self._pred: dict[Node, dict[Node, float]] = {}
        super().__init__(edges, nodes=nodes)

    def add_node(self, node: Node) -> None:
        if node not in self._adj:
            self._adj[node] = {}
            self._pred[node] = {}

    def add_edge(self, u: Node, v: Node, weight: float = 1) -> None:
        """Add the directed edge ``u -> v``. Missing endpoints are created."""
        self.add_node(u)
        self.add_node(v)
        self._adj[u][v] = weight
        self._pred[v][u] = weight

    def remove_edge(self, u: Node, v: Node) -> None:
        """Remove edge ``u -> v``. Raises :class:`EdgeNotFound`."""
        if not self.has_edge(u, v):
            raise EdgeNotFound(f"edge ({u!r}, {v!r}) is not in the graph")
        del self._adj[u][v]
        del self._pred[v][u]

    def remove_node(self, node: Node) -> None:
        """Remove ``node`` and every edge into or out of it."""
        self._check_node(node)
        for succ in self._adj[node]:
            del self._pred[succ][node]  # this also clears a self-loop from _pred[node]
        for pred in self._pred[node]:
            del self._adj[pred][node]
        del self._adj[node]
        del self._pred[node]

    def successors(self, node: Node) -> Iterator[Node]:
        """Iterate over the nodes ``v`` with an edge ``node -> v``."""
        return self.neighbors(node)

    def predecessors(self, node: Node) -> Iterator[Node]:
        """Iterate over the nodes ``u`` with an edge ``u -> node``."""
        self._check_node(node)
        return iter(self._pred[node])

    def in_degree(self, node: Node) -> int:
        """Number of edges into ``node``."""
        self._check_node(node)
        return len(self._pred[node])

    def out_degree(self, node: Node) -> int:
        """Number of edges out of ``node``."""
        self._check_node(node)
        return len(self._adj[node])

    def degree(self, node: Node) -> int:
        """In-degree plus out-degree."""
        return self.in_degree(node) + self.out_degree(node)

    def number_of_edges(self) -> int:
        return sum(len(nbrs) for nbrs in self._adj.values())

    def edges(self) -> list[tuple[Node, Node, float]]:
        """Return every edge as ``(u, v, weight)``."""
        return [(u, v, w) for u, nbrs in self._adj.items() for v, w in nbrs.items()]

    def reverse(self) -> DiGraph[Node]:
        """Return a new graph with every edge reversed."""
        new: DiGraph[Node] = DiGraph(nodes=self._adj)
        new.add_edges_from((v, u, w) for u, v, w in self.edges())
        return new

    def to_undirected(self) -> Graph[Node]:
        """Return an undirected copy.

        When both ``u -> v`` and ``v -> u`` exist, the undirected edge keeps the
        smaller of the two weights.
        """
        new: Graph[Node] = Graph(nodes=self._adj)
        for u, v, w in self.edges():
            if new.has_edge(u, v):
                w = min(w, new.weight(u, v))
            new.add_edge(u, v, w)
        return new


def _undirected_adj(graph: _BaseGraph[Any]) -> dict[Any, dict[Any, float]]:
    """Adjacency of ``graph`` with edge direction ignored (internal helper)."""
    if not graph.is_directed:
        return graph._adj
    return graph.to_undirected()._adj  # type: ignore[attr-defined, no-any-return]
