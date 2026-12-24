from ridedata.analysis import elasticity, forecast, promo_test
from ridedata.simulate import ELASTICITY, promo_experiment, simulate

df = simulate()


def test_model_beats_last_week_baseline():
    fc, _ = forecast(df)
    assert fc["model_wape"] < fc["baseline_wape"]


def test_elasticity_recovers_true_value():
    el = elasticity(df)
    assert el["ci95"][0] <= ELASTICITY <= el["ci95"][1]


def test_no_effect_experiment_is_not_significant():
    out = promo_test(promo_experiment(uplift=0.0, seed=3))
    assert out["p_value"] > 0.05
