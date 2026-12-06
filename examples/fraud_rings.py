"""Find suspicious account clusters in a payment network.

Three complementary tools:

1. Louvain finds tightly knit communities without needing any labels.
2. Personalized PageRank, seeded at confirmed fraud accounts, ranks every
   other account by how strongly it is connected to them.
3. Semi-supervised label propagation spreads the "fraud" and "legit" labels
   to the unlabeled accounts.
"""

import graphwise as gw

payments = gw.Graph(
    [
        # a ring of accounts that pay each other in a loop
        ("mule1", "mule2", 9),
        ("mule2", "mule3", 8),
        ("mule3", "mule1", 9),
        ("mule1", "mule4", 7),
        ("mule4", "mule2", 8),
        ("mule4", "mule3", 7),
        # a normal neighbourhood: shops and their customers
        ("alice", "grocer", 2),
        ("bob", "grocer", 1),
        ("carol", "grocer", 2),
        ("alice", "cafe", 1),
        ("bob", "cafe", 1),
        ("carol", "bob", 1),
        ("dave", "cafe", 1),
        ("dave", "grocer", 1),
        # a single weak link between the two worlds
        ("mule4", "dave", 1),
    ]
)

print("Communities (Louvain):")
for community in gw.louvain(payments, seed=42):
    print("  ", sorted(community))

known_fraud = {"mule1": 1.0}
risk = gw.pagerank(payments, personalization=known_fraud)
print("\nRisk ranking (personalized PageRank from mule1):")
for account, score in sorted(risk.items(), key=lambda kv: -kv[1])[:6]:
    print(f"   {account:<7} {score:.3f}")

labels = gw.propagate_labels(payments, {"mule1": "fraud", "alice": "legit"}, seed=0)
flagged = sorted(a for a, lbl in labels.items() if lbl == "fraud")
print("\nLabel propagation flags:", flagged)
