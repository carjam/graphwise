# graphwise

**Canonical graph algorithms in readable, tested, dependency-free Python, for studying them and for using them.**

[![CI](https://github.com/carjam/graphwise/actions/workflows/ci.yml/badge.svg)](https://github.com/carjam/graphwise/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/carjam/graphwise/blob/main/LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Dependencies: none](https://img.shields.io/badge/dependencies-none-brightgreen.svg)

Dependency resolution, routing, fraud rings, arbitrage, network resilience,
recommendations: a surprising number of problems become easy once you see them
as a graph. graphwise collects about 40 of the classic algorithms behind those
problems in one small, typed package that you can both **read** and **use**.

- **To study:** each algorithm is a short, commented function. Its docstring
  covers the core idea, why it works, its time complexity, and the original
  paper. Each module opens with a guide to its family of algorithms (for
  example, "which shortest-path algorithm should I use?").
- **To use:** one `pip install`, no dependencies, any hashable value as a node,
  clear exceptions (`NegativeCycle`, `NotADAG`, `NoPath`, …), and inputs that
  are never modified. Graphs with long paths are fine too: every DFS keeps its
  own stack, so Python's recursion limit never applies.
- **Correct:** every algorithm is checked against [networkx](https://networkx.org)
  on thousands of randomly generated graphs, with 100% branch coverage enforced
  in CI. [How it's tested](#how-correctness-is-verified).

## Install

Requires Python 3.10 or newer.

```bash
pip install git+https://github.com/carjam/graphwise.git
```

> [!NOTE]
> The package is not on PyPI yet. Once it is, the command will be `pip install graphwise`.

## Quick start

```python
import graphwise as gw

roads = gw.Graph([
    ("home", "cafe", 4), ("home", "park", 1), ("park", "cafe", 2),
    ("cafe", "office", 5), ("park", "office", 9),
])

gw.shortest_path(roads, "home", "office")
# (8, ['home', 'park', 'cafe', 'office'])

gw.yen_k_shortest_paths(roads, "home", "office", k=3)    # ranked alternatives
# [(8, ['home', 'park', 'cafe', 'office']), (9, ['home', 'cafe', 'office']), (10, ['home', 'park', 'office'])]

gw.kruskal_mst(roads)                                    # cheapest way to connect everything
# [('home', 'park', 1), ('cafe', 'park', 2), ('cafe', 'office', 5)]

pipeline = gw.DiGraph([("fetch", "clean"), ("clean", "train"), ("clean", "report"), ("train", "report")])
gw.topological_generations(pipeline)                     # run order, grouped into parallel stages
# [['fetch'], ['clean'], ['train'], ['report']]
```

Every algorithm is a plain function that takes the graph as its first argument.
Edge weights default to `1`.

## Apply it: worked examples

Each script in [`examples/`](https://github.com/carjam/graphwise/tree/main/examples)
runs as-is (`python examples/<name>.py`), and the test suite runs all of them.

| Problem | Graph view | Algorithms |
|---|---|---|
| [Package build order](https://github.com/carjam/graphwise/blob/main/examples/dependency_resolution.py) | packages → "must come before" edges | topological sort, generations, cycle finding |
| [Currency arbitrage](https://github.com/carjam/graphwise/blob/main/examples/currency_arbitrage.py) | currencies, with `-log(rate)` weights | Bellman-Ford negative-cycle detection |
| [Fraud ring detection](https://github.com/carjam/graphwise/blob/main/examples/fraud_rings.py) | accounts and payments | Louvain, personalized PageRank, label propagation |
| [Network resilience](https://github.com/carjam/graphwise/blob/main/examples/network_resilience.py) | sites and link capacities | articulation points, bridges, min cut / max flow |
| [Route planning](https://github.com/carjam/graphwise/blob/main/examples/route_planning.py) | a grid map | A* with a Manhattan heuristic, Yen's alternatives |

Output of `python examples/network_resilience.py`:

```text
Single points of failure (sites): ['chi', 'den', 'la']
Single points of failure (links): [('la', 'phx'), ('chi', 'den')]

Max NYC -> SF throughput: 40 Gbps
Bottleneck separates ['chi', 'dc', 'nyc'] from ['den', 'la', 'phx', 'sf']
Links to upgrade: [('chi', 'den', 40)]
```

## Study it: the algorithms

The table lists each algorithm's complexity, for V nodes and E edges. Each
module's docstring explains the ideas behind its family of algorithms.
`help(gw.johnson)` and similar calls give you the details of any single one.

| Family | Function | Time | Notes |
|---|---|---|---|
| **Traversal** | `bfs`, `bfs_layers`, `dfs` | O(V + E) | the building blocks for everything else |
| | `random_walk` | O(steps) | uniform or weight-proportional, seedable |
| **DAGs** | `topological_sort` (Kahn / DFS) | O(V + E) | `topological_generations` gives parallel stages |
| | `is_dag`, `find_cycle` | O(V + E) | `find_cycle` returns the actual cycle |
| **Shortest paths** | `dijkstra` | O((V + E) log V) | non-negative weights |
| | `astar` | ≤ Dijkstra | any admissible heuristic, consistent or not |
| | `bellman_ford` | O(VE) | negative weights; raises `NegativeCycle` |
| | `floyd_warshall` | O(V³) | all pairs, dense graphs |
| | `johnson` | O(VE + V² log V) | all pairs, sparse graphs, negative weights |
| | `yen_k_shortest_paths` | O(kV · Dijkstra) | k best loopless paths |
| **Spanning trees** | `kruskal_mst`, `prim_mst` | O(E log V) | spanning *forest* if the graph is disconnected |
| **Connectivity** | `connected_components` | O(V + E) | weak components for a `DiGraph` |
| | `strongly_connected_components` | O(V + E) | Tarjan; `condensation` gives the DAG of SCCs |
| | `bridges`, `articulation_points` | O(V + E) | single points of failure |
| **Eulerian** | `eulerian_circuit`, `eulerian_path` | O(E) | Hierholzer, directed or undirected |
| **Centrality** | `degree_centrality` (+ in/out) | O(V + E) | |
| | `closeness_centrality`, `harmonic_centrality` | O(V · SSSP) | harmonic works on disconnected graphs |
| | `betweenness_centrality` | O(VE + V² log V) | Brandes; weighted or unweighted |
| | `pagerank` | O(iterations · E) | supports personalization (seeded PageRank) |
| **Community** | `clustering`, `average_clustering` | O(V · d²) | weighted (Onnela) or unweighted |
| | `approximate_average_clustering` | O(trials) | sampling estimate, for huge graphs |
| | `modularity` | O(V + E) | directed and undirected, with a resolution parameter |
| | `louvain` | ~O(E log V) | multi-level modularity optimisation |
| | `label_propagation`, `propagate_labels` | O(E) per pass | unsupervised / semi-supervised |
| **Flow** | `max_flow`, `minimum_cut` | O(V²E) | Dinic; any node labels, antiparallel edges allowed |
| **Union-find** | `DisjointSet` | O(α(n)) amortized | union by rank plus path compression |

All of these are importable from the top level (`gw.dijkstra`, `gw.louvain`,
and so on), and each lives in a module named for its family, such as
`graphwise.shortest_paths`.

## Conventions

- **Graphs.** `Graph` is undirected and `DiGraph` is directed. Both are
  weighted, simple graphs stored as `{u: {v: weight}}`. Build one from
  `(u, v)` or `(u, v, weight)` tuples. `g[u]` gives a read-only view of
  `{neighbor: weight}`.
- **Single-source results** are `(dist, pred)` dicts. Unreachable nodes are
  left out of both. Use `gw.reconstruct_path(pred, source, target)` to turn
  `pred` into a path. **All-pairs results** are the same, as dicts of dicts.
- **Communities** come back as a `list[set]`.
- **Errors.** Every exception derives from `gw.GraphError`. `NodeNotFound` and
  `EdgeNotFound` are also `KeyError`s.
- **Randomized algorithms** (`louvain`, `label_propagation`, `random_walk`,
  approximate clustering) take a `seed=` for reproducible results.

## How correctness is verified

These algorithms began as research notes. When they were first tested, several
turned out to be wrong in quiet ways: Johnson returned bad distances, Tarjan's
SCC failed on about 7% of random graphs, and Yen's algorithm skipped valid
paths. The [CHANGELOG](https://github.com/carjam/graphwise/blob/main/CHANGELOG.md)
lists them all. That experience shaped how the package is tested now:

1. **Differential testing.** [Hypothesis](https://hypothesis.readthedocs.io)
   generates random graphs: directed and undirected, with integer or string
   labels, self-loops, negative weights, and disconnected pieces. graphwise's
   output is compared with networkx's on each one.
2. **Invariant checks**, taken from the definitions, so a bug that both
   libraries share would still be caught. Every topological order respects
   every edge. Every Eulerian circuit uses each edge exactly once. Every flow
   satisfies capacity and conservation. Every reported path really has the
   reported length.
3. **Regression tests** for each bug found in the original code, and for edge
   cases like 20,000-node paths.
4. **100% line and branch coverage**, `mypy --strict`, and `ruff`, all enforced
   in CI on Python 3.10–3.14. The doctests in every docstring run too, so the
   documentation can't drift from the code.

networkx is only a test dependency. graphwise itself depends on nothing.

## graphwise or networkx?

Use **networkx** if you need its breadth (hundreds of algorithms, graph
generators, file formats, drawing) or its maturity. Use **graphwise** if you
want to understand how the algorithms work, want something small enough to
read in an afternoon (around 1,300 statements), or need no dependencies at all.
Moving between them is straightforward, because where both libraries implement
a measure, graphwise's results match networkx's. Closeness and harmonic
centrality are the one exception: graphwise measures outward distance, so pass
`g.reverse()` to get networkx's inward numbers.

## Development

```bash
git clone https://github.com/carjam/graphwise.git
cd graphwise
python -m pip install -e ".[dev]"

python -m pytest --cov          # tests, doctests and examples; fails below 100% coverage
ruff check src tests examples
mypy
```

Set `HYPOTHESIS_PROFILE=ci` for a more thorough randomized run (400 graphs per
property), or `quick` for a fast one. Issues and pull requests are welcome. A
new algorithm needs a docstring that explains the idea and gives its
complexity and reference, plus a test that checks it against networkx or a
definition.

## License

[MIT](https://github.com/carjam/graphwise/blob/main/LICENSE): free to use, modify and ship in commercial or open-source projects.
