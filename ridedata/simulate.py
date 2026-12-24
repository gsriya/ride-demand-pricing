"""Synthetic hourly ride requests for 12 London zones over 12 weeks.

The ground truth is known, so the analysis can be checked against it:
  - demand has daily and weekly cycles, rain and event spikes, and Poisson noise
  - riders react to price: requests scale with price_multiplier ** ELASTICITY
  - price multipliers vary a little at random (small price tests), which is what
    makes the elasticity measurable
"""
import numpy as np
import pandas as pd

ZONES = {  # zone: (base requests per hour, night-life weight)
    "Soho": (60, 1.6), "Shoreditch": (45, 1.5), "Camden": (35, 1.3), "Brixton": (30, 1.3),
    "King's Cross": (50, 0.9), "Canary Wharf": (55, 0.5), "Westminster": (40, 0.7),
    "Heathrow": (70, 0.6), "Stratford": (30, 0.8), "Greenwich": (20, 0.8),
    "Hammersmith": (25, 0.9), "Wimbledon": (15, 0.7),
}
ELASTICITY = -0.6
WEEKS = 12


def hourly_shape(hour, weekend, night):
    commute = 0.0 if weekend else np.exp(-((hour - 8.5) ** 2) / 3) + 0.9 * np.exp(-((hour - 18) ** 2) / 4)
    day = 0.6 * np.exp(-((hour - 14) ** 2) / 18)
    late = night * (1.2 if weekend else 0.5) * np.exp(-((((hour - 23) + 12) % 24 - 12) ** 2) / 6)
    return 0.15 + commute + day + late


def simulate(seed=0):
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2026-09-07", periods=WEEKS * 7 * 24, freq="h")
    rain_days = set(rng.choice(WEEKS * 7, size=WEEKS * 2, replace=False))
    rows = []
    for zone, (base, night) in ZONES.items():
        event_hours = set(rng.choice(len(hours), size=6, replace=False))
        for i, ts in enumerate(hours):
            day = i // 24
            weekend = ts.dayofweek >= 5
            rain = day in rain_days
            mult = float(rng.choice([0.9, 1.0, 1.0, 1.1, 1.2]))
            lam = base * hourly_shape(ts.hour, weekend, night) * (1.25 if rain else 1.0)
            if i in event_hours or (i - 1) in event_hours:
                lam *= 2.5
            lam *= mult ** ELASTICITY
            drivers = max(0, int(rng.normal(base * 0.55, base * 0.1)))
            rows.append((ts, zone, ts.hour, ts.dayofweek, int(rain), mult, rng.poisson(lam), drivers))
    return pd.DataFrame(rows, columns=["ts", "zone", "hour", "dow", "rain", "price_mult", "requests", "drivers"])


def promo_experiment(n=8000, seed=1, base_rate=0.30, uplift=0.02, avg_fare=14.0, discount=3.0):
    """Riders randomised 50/50; treatment gets £3 off. Returns per-rider rows."""
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 2, n)
    p = base_rate + uplift * group
    booked = rng.random(n) < p
    revenue = np.where(booked, avg_fare - discount * group, 0.0)
    return pd.DataFrame({"group": np.where(group == 1, "promo", "control"), "booked": booked.astype(int), "revenue": revenue})
