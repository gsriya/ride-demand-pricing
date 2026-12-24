"""Run the full analysis, save results and charts to docs/."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ridedata.analysis import elasticity, forecast, promo_test, supply_gaps
from ridedata.simulate import ELASTICITY, promo_experiment, simulate


def main():
    df = simulate()
    fc, test = forecast(df)
    el = elasticity(df)
    pr = promo_test(promo_experiment())
    gaps = supply_gaps(test)
    out = {"forecast": fc, "elasticity": {**el, "true_value": ELASTICITY}, "promo_experiment": pr,
           "top_driver_shortfalls": gaps.to_dict(orient="records")}
    json.dump(out, open("docs/results.json", "w"), indent=2)
    print(json.dumps(out, indent=2))

    z = test[test.zone == "Soho"].head(24 * 7)
    plt.figure(figsize=(10, 3.5))
    plt.plot(z.ts, z.requests, label="actual", lw=1)
    plt.plot(z.ts, z.lag_168, label="last week (baseline)", lw=1, alpha=0.7)
    plt.plot(z.ts, z.pred, label="model", lw=1.5)
    plt.title("Soho ride requests per hour, first test week")
    plt.legend(); plt.tight_layout(); plt.savefig("docs/forecast_soho.png", dpi=120)


if __name__ == "__main__":
    main()
