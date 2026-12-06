# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.1] - 2026-12-06

### Changed
- README: the install line is now `pip install graphwise`, and PyPI badges are
  added. Version 0.1.0's PyPI page still showed the pre-release install
  instructions.

## [0.1.0] - 2026-12-06

The first packaged release. It replaces the original research scripts
(`DirectedGraph.py`, `UndirectedGraph.py`, `unionFind.py`) with the
importable `graphwise` package.

### Changed
- Relicensed from GPL-3.0 to MIT, so the library can be used in any project.

### Added
- `Graph` and `DiGraph`: weighted adjacency-map graphs with any hashable node type.
- Traversal: `bfs`, `bfs_layers`, `dfs`, `random_walk`.
- DAGs: `topological_sort` (Kahn and DFS), `topological_generations`, `is_dag`, `find_cycle`.
- Shortest paths: `dijkstra`, `astar`, `bellman_ford`, `floyd_warshall`, `johnson`,
  `yen_k_shortest_paths`, `shortest_path`.
- Spanning trees: `kruskal_mst`, `prim_mst`.
- Connectivity: `connected_components`, `strongly_connected_components` (Tarjan),
  `condensation`, `bridges`, `articulation_points`.
- Eulerian circuits and paths (Hierholzer).
- Centrality: degree, closeness, harmonic, betweenness (Brandes), PageRank (including personalized).
- Community: clustering coefficients, modularity, label propagation (plain and
  semi-supervised), Louvain.
- Flow: `max_flow` and `minimum_cut` (Dinic).
- A test suite that checks every algorithm against networkx on randomly
  generated graphs with Hypothesis. It enforces 100% branch coverage.

### Fixed (compared with the original scripts)
- Johnson APSP returned wrong distances, collided with a real node labelled `0`,
  skipped reweighting zero-weight edges, and returned after its first loop iteration.
- Tarjan SCC used DFS depth instead of discovery time, and got about 7% of
  random graphs wrong.
- Yen's k-shortest paths tried to delete every edge in the graph (while iterating over it), not just the
  edges at the root-path nodes, so it missed valid paths.
- Prim's MST (undirected) could overwrite a vertex's parent after the vertex
  had joined the tree.
- Kruskal raised `IndexError` on disconnected graphs.
- Bridges and articulation points only searched the component that contains node `0`.
- Dinic and the Tarjan algorithms only accepted integer nodes `0..n-1`.
- Louvain was a stub, and PageRank depended on networkx and raised `NameError` on bad input.
- Recursive DFS hit Python's recursion limit on graphs with long paths.
