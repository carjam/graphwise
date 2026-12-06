"""Union-find (disjoint-set forest) for tracking connectivity as it changes.

Every element points to a parent, and each set is a tree whose root is the
set's representative. Two optimizations keep the trees almost flat:

* **Union by rank**: the shorter tree is attached under the taller one.
* **Path compression**: ``find`` re-points every node on the path it walks
  straight at the root.

Together they give an amortized cost of O(α(n)) per operation. α is the
inverse Ackermann function, which is below 5 for any input that fits in the
universe, so each operation is constant time in practice.

Uses: Kruskal's MST, cycle detection, connected components on a stream of
edges, percolation, image segmentation, and account or entity merging.

References
----------
* Tarjan, R. E. (1975). Efficiency of a good but not linear set union algorithm.
  *JACM* 22(2).
* https://en.wikipedia.org/wiki/Disjoint-set_data_structure
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator
from typing import Generic, TypeVar

__all__ = ["DisjointSet"]

T = TypeVar("T", bound=Hashable)


class DisjointSet(Generic[T]):
    """A collection of disjoint sets that supports *union* and *find*.

    >>> ds = DisjointSet(["a", "b", "c"])
    >>> ds.union("a", "b")
    True
    >>> ds.connected("a", "b"), ds.connected("a", "c")
    (True, False)
    >>> ds.n_sets
    2
    """

    def __init__(self, elements: Iterable[T] = ()) -> None:
        self._parent: dict[T, T] = {}
        self._rank: dict[T, int] = {}
        self._size: dict[T, int] = {}
        self._n_sets = 0
        for x in elements:
            self.make_set(x)

    def make_set(self, x: T) -> None:
        """Add ``x`` as a new singleton set. An existing element is left alone."""
        if x not in self._parent:
            self._parent[x] = x
            self._rank[x] = 0
            self._size[x] = 1
            self._n_sets += 1

    def find(self, x: T) -> T:
        """Return the representative (root) of the set holding ``x``.

        Raises ``KeyError`` if ``x`` was never added. This version is iterative,
        so very deep trees cannot overflow the recursion limit.
        """
        parent = self._parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:  # path compression
            parent[x], x = root, parent[x]
        return root

    def union(self, x: T, y: T) -> bool:
        """Merge the sets holding ``x`` and ``y``. Missing elements are added.

        Returns True if two sets were merged, or False if ``x`` and ``y`` were
        already in the same set. For edges arriving in an undirected graph,
        False means the new edge closes a cycle.
        """
        self.make_set(x)
        self.make_set(y)
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        if self._rank[rx] < self._rank[ry]:
            rx, ry = ry, rx
        self._parent[ry] = rx  # attach the shorter tree under the taller one
        self._size[rx] += self._size[ry]
        if self._rank[rx] == self._rank[ry]:
            self._rank[rx] += 1
        self._n_sets -= 1
        return True

    def connected(self, x: T, y: T) -> bool:
        """Return True if ``x`` and ``y`` are in the same set."""
        return self.find(x) == self.find(y)

    def set_size(self, x: T) -> int:
        """Return the number of elements in the set holding ``x``."""
        return self._size[self.find(x)]

    @property
    def n_sets(self) -> int:
        """The number of disjoint sets."""
        return self._n_sets

    def groups(self) -> list[set[T]]:
        """Return the sets, each as a Python ``set``."""
        out: dict[T, set[T]] = {}
        for x in self._parent:
            out.setdefault(self.find(x), set()).add(x)
        return list(out.values())

    def __contains__(self, x: object) -> bool:
        return x in self._parent

    def __len__(self) -> int:
        return len(self._parent)

    def __iter__(self) -> Iterator[T]:
        return iter(self._parent)

    def __repr__(self) -> str:
        return f"DisjointSet(elements={len(self)}, sets={self._n_sets})"
