# ride-demand-pricing

Data science for a London ride-hailing marketplace: forecast ride requests by zone and hour,
measure how riders react to price, test a promo code properly, and find where drivers are short.

Built by Sriya Gurrawar for the Zipo Graduate Intern (Data Science) role.

**Honest scope:** the data is synthetic (12 London zones, 12 weeks of hourly requests), because
real trip data isn't public. The upside is that the true answers are known, so every method can be
checked against them. On real data the numbers would be different; the workflow is the point.

## Results (`python run.py`)

**1. Demand forecast** (last 2 weeks held out, 4,032 zone-hours)

| | WAPE | MAE (requests/hour) |
|---|---|---|
| Baseline: same hour last week | 26.0% | 7.04 |
| Gradient boosting (hour, day, zone, rain, price, lags) | **17.9%** | **4.84** |

The model cuts the forecast error by about a third.

**2. Price elasticity** (log-log regression within zone x hour x weekend x rain cells)

Estimated **-0.61** (95% CI -0.64 to -0.57); the true value built into the data is -0.60.
So a 10% higher price means roughly 6% fewer requests. This only works because prices varied a
little at random; without that variation, price and demand are confounded (busy times are pricier).

**3. Promo code experiment** (8,000 riders, randomised 50/50, £3 off)

| | Control | Promo |
|---|---|---|
| Booking rate | 29.5% | 31.7% |
| Fare spend per rider | £4.13 | £3.49 |

Bookings rose by 2.25 points (95% CI 0.24 to 4.27, p = 0.029), so the promo works. But fare spend
per rider fell by about 15% (p < 0.001): the extra bookings do not pay for the discount on the
bookings that would have happened anyway. Whether it is worth it depends on whether new riders
keep riding, which needs a follow-up cohort analysis, not just this test.

**4. Driver supply gaps** (forecast demand vs drivers usually online, 2 trips per driver-hour)

Biggest shortfall: **Soho at 11pm**, about 9 drivers short. Next: King's Cross 6pm, Shoreditch 11pm,
Stratford 6pm, Greenwich 5pm. These are where driver incentives or messaging would matter most.

## Run

```
pip install -r requirements.txt
python run.py      # writes docs/results.json and a forecast chart
pytest -q          # 3 tests
```

## Layout

```
ridedata/simulate.py   synthetic demand (daily/weekly cycles, rain, events, price response) and promo test
ridedata/analysis.py   forecast vs baseline, elasticity, promo test (z-test, CI, revenue t-test), supply gaps
run.py                 runs everything -> docs/results.json, docs/forecast_soho.png
tests/                 model beats baseline; elasticity CI covers the truth; a no-effect test is not significant
```
