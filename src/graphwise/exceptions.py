"""Exceptions raised by graphwise."""

from __future__ import annotations

__all__ = [
    "GraphError",
    "NodeNotFound",
    "EdgeNotFound",
    "NoPath",
    "NotADAG",
    "NegativeCycle",
    "NotEulerian",
]


class GraphError(Exception):
    """Base class for every error raised by graphwise."""


class NodeNotFound(GraphError, KeyError):
    """A node passed to a method or algorithm is not in the graph."""

    def __str__(self) -> str:  # KeyError would otherwise repr() the message
        return str(self.args[0]) if self.args else ""


class EdgeNotFound(GraphError, KeyError):
    """An edge passed to a method or algorithm is not in the graph."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class NoPath(GraphError):
    """No path exists between the requested nodes."""


class NotADAG(GraphError):
    """The algorithm needs a directed acyclic graph, but the graph has a cycle."""


class NegativeCycle(GraphError):
    """A negative-weight cycle makes shortest paths undefined."""


class NotEulerian(GraphError):
    """The graph has no Eulerian circuit (or path) as requested."""
