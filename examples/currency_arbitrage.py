"""Detect currency arbitrage with Bellman-Ford.

Trading 1 unit of A for B at rate r(A, B), then on around a loop, is
profitable when the product of the rates is above 1. Take logs:
``Π r > 1  <=>  Σ -log r < 0``. With edge weights ``-log(rate)``, an arbitrage
loop is exactly a negative-weight cycle, which Bellman-Ford detects.
"""

import math

import graphwise as gw

rates = {
    ("USD", "EUR"): 0.92,
    ("EUR", "USD"): 1.09,
    ("EUR", "JPY"): 163.0,
    ("JPY", "USD"): 0.0067,
    ("USD", "GBP"): 0.79,
    ("GBP", "USD"): 1.26,
}

market = gw.DiGraph((a, b, -math.log(r)) for (a, b), r in rates.items())

try:
    gw.bellman_ford(market, "USD")
    print("No arbitrage: the market is consistent.")
except gw.NegativeCycle:
    print("Arbitrage opportunity detected!")

# Check the loop by hand: USD -> EUR -> JPY -> USD
gain = rates["USD", "EUR"] * rates["EUR", "JPY"] * rates["JPY", "USD"]
print(f"USD -> EUR -> JPY -> USD turns $1.00 into ${gain:.4f}")
