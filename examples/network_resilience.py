"""Find single points of failure and bottlenecks in an infrastructure network.

* Articulation points are sites whose outage splits the network in two.
* Bridges are links whose failure splits it.
* The minimum cut is the cheapest set of links whose loss separates two
  sites. Its capacity equals the maximum flow between them.
"""

import graphwise as gw

# Data-centre network. Edge weight = link capacity in Gbps.
net = gw.Graph(
    [
        ("nyc", "chi", 100),
        ("nyc", "dc", 100),
        ("dc", "chi", 40),
        ("chi", "den", 40),
        ("den", "sf", 40),
        ("den", "la", 10),
        ("sf", "la", 100),
        ("la", "phx", 10),
    ]
)

print("Single points of failure (sites):", sorted(gw.articulation_points(net)))
print("Single points of failure (links):", gw.bridges(net))

flow, (east, west) = gw.minimum_cut(net, "nyc", "sf")
print(f"\nMax NYC -> SF throughput: {flow} Gbps")
print("Bottleneck separates", sorted(east), "from", sorted(west))
cut = [(u, v, c) for u, v, c in net.edges() if (u in east) != (v in east)]
print("Links to upgrade:", cut)
