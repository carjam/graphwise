# Graph Structures and Connectivity Algorithms

A lightweight Python implementation of core graph primitives and connectivity algorithms, including directed graphs, undirected graphs, and union-find (disjoint set) for dynamic connectivity tracking.

This repository focuses on building clean, minimal graph abstractions that support reasoning about structure, connectivity, and component formation in complex systems.

---

## Core Components

### Directed Graph
Implements a directed adjacency-list graph structure supporting:

- Node and edge management
- Directed adjacency relationships
- Traversal-friendly structure for algorithmic extensions

Designed to represent directional dependencies in structured systems.

---

### Undirected Graph
Implements an undirected adjacency-list graph structure supporting:

- Symmetric edge relationships
- Bidirectional connectivity modeling
- Simple interface for graph construction and traversal

Useful for modeling mutual relationships and undirected networks.

---

### Union-Find (Disjoint Set)
Implements a disjoint-set data structure with:

- Path compression
- Union operations
- Efficient connected-component tracking

Used to maintain dynamic connectivity and detect component merges efficiently.

---

## Key Concepts

### Graph Abstraction
Graphs are used as a general representation of relationships between entities, where structure matters as much as values.

### Connectivity
Union-Find enables efficient tracking of whether nodes belong to the same connected component over time.

### Component Formation
Together, graph structures and union-find provide two complementary views:
- Explicit traversal (DFS/BFS-ready graphs)
- Implicit connectivity (disjoint set tracking)

---

## Design Philosophy

This repository prioritizes:

- Minimal, readable implementations
- Clear separation of graph types
- Foundational data structures over framework complexity
- Educational clarity with production-relevant patterns

---

## Why this matters

Graph-based structures appear in many real-world systems:

- Dependency resolution in distributed systems
- Credit and financial relationship networks
- Resource allocation and grouping problems
- Recommendation systems and similarity graphs
- Systemic risk and connectivity modeling

Union-Find in particular is widely used for:
- Dynamic clustering
- Cycle detection
- Network connectivity analysis
- Minimum spanning tree algorithms

---

## Relationship to broader systems

These primitives form the foundation for higher-level systems involving:

- Optimization-based allocation models
- Decision systems over structured relationships
- Risk propagation and dependency modeling
- Graph-based inference and clustering pipelines

---

## Tech Stack

- Python
- Pure data structures (no external dependencies)
- Algorithm-first design

---

## Summary

This repository implements the core building blocks for reasoning about structured relationships and connectivity in graph-based systems.
