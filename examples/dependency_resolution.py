"""Build order and parallel stages for a set of packages with dependencies.

Topological sorting is what pip, npm, make, Airflow and Bazel all do before
they build anything. Graph: an edge ``a -> b`` means "a must be built before b".
"""

import graphwise as gw

deps = gw.DiGraph(
    [
        ("libc", "openssl"),
        ("libc", "zlib"),
        ("zlib", "openssl"),
        ("openssl", "curl"),
        ("zlib", "curl"),
        ("curl", "git"),
        ("libc", "python"),
        ("openssl", "python"),
        ("python", "app"),
        ("git", "app"),
    ]
)

print("Build order:", " -> ".join(gw.topological_sort(deps)))

print("\nParallel build stages (each stage only needs earlier ones):")
for i, stage in enumerate(gw.topological_generations(deps)):
    print(f"  stage {i}: {', '.join(stage)}")

# A careless change creates a circular dependency. Report exactly where it is.
deps.add_edge("app", "zlib")
print("\nAfter adding app -> zlib, is it still a DAG?", gw.is_dag(deps))
print("Cycle:", " -> ".join(gw.find_cycle(deps) or []))
