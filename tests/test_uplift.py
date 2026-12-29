import numpy as np
import pytest

from uplift import evaluate, policy, samples
from uplift.models import MODELS, XLearner


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(0)
    train = samples.campaign(8000, rng)
    holdout = samples.campaign(8000, rng)
    X, truth = samples.customers(10000, rng)
    return train, holdout, X, truth


def test_features_never_contain_the_truth(world):
    train, _, X, truth = world
    assert X.shape[1] == len(samples.FEATURES)
    for column in X.T:
        for hidden in (truth.p0, truth.p1, truth.uplift):
            assert not np.allclose(column, hidden)
    assert train.X.shape[1] == len(samples.FEATURES)


def test_world_has_the_hard_parts(world):
    _, _, X, truth = world
    facts = samples.describe(X, truth)
    assert 0.02 < facts["mean_uplift"] < 0.06
    assert facts["share_offer_backfires"] > 0.05
    assert 0.2 < facts["corr_risk_uplift"] < 0.7


def test_campaign_is_randomized(world):
    train = world[0]
    assert abs(train.treated.mean() - 0.2) < 0.02
    assert set(np.unique(train.churned)) == {0, 1}


def test_holdout_estimate_is_unbiased_for_contacting_everybody():
    rng = np.random.default_rng(1)
    estimates = []
    truths = []
    for _ in range(5):
        c = samples.campaign(20000, rng)
        estimates.append(policy.holdout_profit(np.ones(len(c.X), bool), c))
        truths.append(policy.true_profit(np.ones(len(c.X), bool), c.X, c.truth))
    assert abs(np.mean(estimates) - np.mean(truths)) < 0.25 * abs(np.mean(truths))


def test_top_share_and_positive():
    score = np.array([3.0, -1.0, 2.0, 0.5])
    assert policy.top_share(score, 0.5).tolist() == [True, False, True, False]
    assert policy.positive(score).tolist() == [True, False, True, True]


@pytest.mark.parametrize("model_class", MODELS)
def test_models_fit_and_predict(world, model_class):
    train, _, X, _ = world
    scores = model_class().fit(train).predict(X[:500])
    assert scores.p0.shape == (500,)
    assert np.all((scores.p0 >= 0) & (scores.p0 <= 1))
    if model_class.name != "risk":
        assert scores.uplift.shape == (500,)


def test_x_learner_beats_contacting_everybody(world):
    train, _, X, truth = world
    gain = policy.expected_gain(XLearner().fit(train).predict(X), X)
    assert policy.true_profit(policy.positive(gain), X, truth) > policy.true_profit(
        np.ones(len(X), bool), X, truth)


def test_one_run_records_every_policy():
    r = evaluate.one_run(seed=3, n_train=4000)
    for key in ("nobody", "everybody", "oracle_positive", "risk/top20", "x_learner/positive"):
        assert key in r["true"]
    assert r["picked_by_holdout"] in r["holdout"]
    assert r["true"]["oracle_positive"] >= r["true"]["x_learner/positive"]


def test_shifted_worlds_change_what_they_claim():
    from uplift.shift import SCENARIOS

    base = samples.describe(*samples.customers(30000, np.random.default_rng(5)))
    mix = samples.describe(*samples.customers(30000, np.random.default_rng(5), SCENARIOS["mix"]))
    weak = samples.describe(*samples.customers(30000, np.random.default_rng(5), SCENARIOS["weaker_offer"]))
    assert mix["churn_without_offer"] > base["churn_without_offer"]
    assert weak["mean_uplift"] < 0.6 * base["mean_uplift"]
    assert abs(weak["churn_without_offer"] - base["churn_without_offer"]) < 0.01
