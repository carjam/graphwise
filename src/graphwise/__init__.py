"""graphwise: canonical graph algorithms in readable, tested, dependency-free Python.

Every algorithm is a plain function that takes a :class:`Graph` or
:class:`DiGraph` as its first argument::

    >>> import graphwise as gw
    >>> g = gw.DiGraph([("a", "b", 4), ("a", "c", 1), ("c", "b", 2)])
    >>> gw.shortest_path(g, "a", "b")
    (3, ['a', 'c', 'b'])

Each submodule groups one family of algorithms, and its docstring explains
the ideas behind them: ``graphwise.shortest_paths``, ``graphwise.centrality``,
``graphwise.community``, ``graphwise.connectivity``, ``graphwise.dag``,
``graphwise.eulerian``, ``graphwise.flow``, ``graphwise.spanning_trees``,
``graphwise.traversal`` and ``graphwise.union_find``.
"""

from .centrality import (
    betweenness_centrality,
    closeness_centrality,
    degree_centrality,
    harmonic_centrality,
    in_degree_centrality,
    out_degree_centrality,
    pagerank,
)
from .community import (
    approximate_average_clustering,
    average_clustering,
    clustering,
    label_propagation,
    louvain,
    modularity,
    propagate_labels,
)
from .connectivity import (
    articulation_points,
    bridges,
    condensation,
    connected_components,
    is_connected,
    strongly_connected_components,
)
from .dag import (
    find_cycle,
    is_dag,
    topological_generations,
    topological_sort,
    topological_sort_dfs,
    topological_sort_kahn,
)
from .eulerian import eulerian_circuit, eulerian_path, has_eulerian_circuit, has_eulerian_path
from .exceptions import (
    EdgeNotFound,
    GraphError,
    NegativeCycle,
    NodeNotFound,
    NoPath,
    NotADAG,
    NotEulerian,
)
from .flow import max_flow, minimum_cut
from .graph import DiGraph, Graph
from .shortest_paths import (
    astar,
    bellman_ford,
    dijkstra,
    floyd_warshall,
    johnson,
    path_weight,
    reconstruct_path,
    shortest_path,
    yen_k_shortest_paths,
)
from .spanning_trees import kruskal_mst, minimum_spanning_tree, prim_mst
from .traversal import bfs, bfs_layers, dfs, random_walk
from .union_find import DisjointSet

__version__ = "0.1.1"

__all__ = [
    # data structures
    "Graph",
    "DiGraph",
    "DisjointSet",
    # traversal
    "bfs",
    "bfs_layers",
    "dfs",
    "random_walk",
    # DAGs
    "topological_sort",
    "topological_sort_kahn",
    "topological_sort_dfs",
    "topological_generations",
    "is_dag",
    "find_cycle",
    # shortest paths
    "dijkstra",
    "astar",
    "bellman_ford",
    "floyd_warshall",
    "johnson",
    "yen_k_shortest_paths",
    "shortest_path",
    "reconstruct_path",
    "path_weight",
    # spanning trees
    "kruskal_mst",
    "prim_mst",
    "minimum_spanning_tree",
    # connectivity
    "connected_components",
    "is_connected",
    "strongly_connected_components",
    "condensation",
    "bridges",
    "articulation_points",
    # Eulerian
    "eulerian_circuit",
    "eulerian_path",
    "has_eulerian_circuit",
    "has_eulerian_path",
    # centrality
    "degree_centrality",
    "in_degree_centrality",
    "out_degree_centrality",
    "closeness_centrality",
    "harmonic_centrality",
    "betweenness_centrality",
    "pagerank",
    # community
    "clustering",
    "average_clustering",
    "approximate_average_clustering",
    "modularity",
    "label_propagation",
    "propagate_labels",
    "louvain",
    # flow
    "max_flow",
    "minimum_cut",
    # exceptions
    "GraphError",
    "NodeNotFound",
    "EdgeNotFound",
    "NoPath",
    "NotADAG",
    "NegativeCycle",
    "NotEulerian",
]
