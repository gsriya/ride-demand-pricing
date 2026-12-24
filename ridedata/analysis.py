"""Forecasting, price elasticity, promo experiment and driver-supply gaps."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor


def add_features(df):
    df = df.sort_values(["zone", "ts"]).copy()
    g = df.groupby("zone")["requests"]
    df["lag_168"] = g.shift(168)  # same hour last week
    df["lag_24"] = g.shift(24)    # same hour yesterday
    df["zone_code"] = df["zone"].astype("category").cat.codes
    return df.dropna()


def forecast(df, test_weeks=2):
    """Seasonal-naive baseline (same hour last week) vs gradient boosting, on the last weeks."""
    d = add_features(df)
    cut = d["ts"].max() - pd.Timedelta(weeks=test_weeks)
    train, test = d[d.ts <= cut], d[d.ts > cut]
    feats = ["hour", "dow", "rain", "price_mult", "zone_code", "lag_168", "lag_24"]
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
    model.fit(train[feats], train["requests"])
    pred = np.clip(model.predict(test[feats]), 0, None)
    wape = lambda y, p: float(np.abs(y - p).sum() / y.sum())
    return {
        "test_hours": int(len(test)),
        "baseline_wape": round(wape(test["requests"], test["lag_168"]), 3),
        "model_wape": round(wape(test["requests"], pred), 3),
        "baseline_mae": round(float(np.abs(test["requests"] - test["lag_168"]).mean()), 2),
        "model_mae": round(float(np.abs(test["requests"] - pred).mean()), 2),
    }, test.assign(pred=pred)


def elasticity(df):
    """log(requests) ~ log(price_mult) + zone x hour x weekend fixed effects."""
    d = df[df.requests > 0].copy()
    d["weekend"] = (d.dow >= 5).astype(int)
    cell = d.zone + "_" + d.hour.astype(str) + "_" + d.weekend.astype(str) + "_" + d.rain.astype(str)
    y = np.log(d.requests) - np.log(d.requests).groupby(cell).transform("mean")
    x = np.log(d.price_mult) - np.log(d.price_mult).groupby(cell).transform("mean")
    beta = float((x * y).sum() / (x * x).sum())
    resid = y - beta * x
    se = float(np.sqrt((resid ** 2).sum() / (len(d) - cell.nunique() - 1) / (x * x).sum()))
    return {"estimate": round(beta, 3), "ci95": [round(beta - 1.96 * se, 3), round(beta + 1.96 * se, 3)]}


def promo_test(exp, discount=3.0):
    c, t = exp[exp.group == "control"], exp[exp.group == "promo"]
    p1, p2 = c.booked.mean(), t.booked.mean()
    pooled = exp.booked.mean()
    se = np.sqrt(pooled * (1 - pooled) * (1 / len(c) + 1 / len(t)))
    z = (p2 - p1) / se
    se_diff = np.sqrt(p1 * (1 - p1) / len(c) + p2 * (1 - p2) / len(t))
    rev = stats.ttest_ind(t.revenue, c.revenue, equal_var=False)
    return {
        "riders": int(len(exp)),
        "booking_rate_control": round(p1, 4), "booking_rate_promo": round(p2, 4),
        "uplift_pp": round((p2 - p1) * 100, 2),
        "uplift_ci95_pp": [round((p2 - p1 - 1.96 * se_diff) * 100, 2), round((p2 - p1 + 1.96 * se_diff) * 100, 2)],
        "p_value": round(float(2 * stats.norm.sf(abs(z))), 4),
        "revenue_per_rider_control": round(c.revenue.mean(), 3), "revenue_per_rider_promo": round(t.revenue.mean(), 3),
        "revenue_p_value": round(float(rev.pvalue), 4),
    }


def supply_gaps(test, trips_per_driver_hour=2.0, top=5):
    """Zone-hours where forecast demand needs more drivers than are usually online."""
    g = test.groupby(["zone", "hour"]).agg(demand=("pred", "mean"), drivers=("drivers", "mean")).reset_index()
    g["drivers_needed"] = g.demand / trips_per_driver_hour
    g["shortfall"] = (g.drivers_needed - g.drivers).round(1)
    return g.sort_values("shortfall", ascending=False).head(top)[["zone", "hour", "drivers", "drivers_needed", "shortfall"]].round(1)
