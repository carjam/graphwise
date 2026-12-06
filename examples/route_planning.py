"""Plan a route on a grid map with A*, then list alternative routes with Yen's algorithm."""

import graphwise as gw

MAP = """
S...#.....
.##.#.###.
.#..#...#.
.#.###.##.
.#........
.####.###.
......#..G
"""
rows = MAP.strip().splitlines()
cells = {(r, c): ch for r, line in enumerate(rows) for c, ch in enumerate(line)}
start = next(p for p, ch in cells.items() if ch == "S")
goal = next(p for p, ch in cells.items() if ch == "G")

grid = gw.Graph()
for (r, c), ch in cells.items():
    if ch == "#":
        continue
    grid.add_node((r, c))
    for nbr in ((r + 1, c), (r, c + 1)):
        if cells.get(nbr, "#") != "#":
            grid.add_edge((r, c), nbr)


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


length, path = gw.astar(grid, start, goal, heuristic=manhattan)
print(f"Shortest route: {length} steps")
on_path = set(path)
for r, line in enumerate(rows):
    print(
        "  " + "".join("*" if (r, c) in on_path and ch == "." else ch for c, ch in enumerate(line))
    )

print("\nAlternatives (Yen's k-shortest simple paths):")
for i, (cost, _) in enumerate(gw.yen_k_shortest_paths(grid, start, goal, k=4), 1):
    print(f"  route {i}: {cost} steps")
