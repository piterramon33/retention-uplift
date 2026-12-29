"""Ways to score customers from one randomized campaign.

Every model sees only features, who was contacted and who churned. Each returns
estimated churn without the offer (`p0`), with it (`p1`), and the uplift
`p0 - p1` (churn prevented). The risk model has no `p1`: it only ranks by risk,
which is what most retention programs do.

Settings are fixed for every model and were never tuned against the true effects.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .samples import Campaign

_PARAMS = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
               l2_regularization=1.0, random_state=0)


def _classifier():
    return HistGradientBoostingClassifier(**_PARAMS)


def _regressor():
    return HistGradientBoostingRegressor(**_PARAMS)


@dataclass
class Scores:
    p0: np.ndarray
    p1: np.ndarray | None = None

    @property
    def uplift(self) -> np.ndarray | None:
        return None if self.p1 is None else self.p0 - self.p1


class RiskModel:
    """Churn risk without the offer, learned from the customers who were not contacted."""

    name = "risk"

    def fit(self, c: Campaign) -> "RiskModel":
        control = c.treated == 0
        self.m0 = _classifier().fit(c.X[control], c.churned[control])
        return self

    def predict(self, X: np.ndarray) -> Scores:
        return Scores(self.m0.predict_proba(X)[:, 1])


class SLearner:
    """One model with 'contacted' as an extra feature; uplift is the difference when it is flipped."""

    name = "s_learner"

    def fit(self, c: Campaign) -> "SLearner":
        self.m = _classifier().fit(np.column_stack([c.X, c.treated]), c.churned)
        return self

    def predict(self, X: np.ndarray) -> Scores:
        ones, zeros = np.ones(len(X)), np.zeros(len(X))
        p0 = self.m.predict_proba(np.column_stack([X, zeros]))[:, 1]
        p1 = self.m.predict_proba(np.column_stack([X, ones]))[:, 1]
        return Scores(p0, p1)


class TLearner:
    """Two separate models, one per group."""

    name = "t_learner"

    def fit(self, c: Campaign) -> "TLearner":
        t = c.treated == 1
        self.m0 = _classifier().fit(c.X[~t], c.churned[~t])
        self.m1 = _classifier().fit(c.X[t], c.churned[t])
        return self

    def predict(self, X: np.ndarray) -> Scores:
        return Scores(self.m0.predict_proba(X)[:, 1], self.m1.predict_proba(X)[:, 1])


class XLearner:
    """Künzel et al. (2019): impute each customer's effect with the other group's model, then
    smooth it. Built for unbalanced campaigns, where the small treated group makes a T-learner noisy."""

    name = "x_learner"

    def fit(self, c: Campaign) -> "XLearner":
        t = c.treated == 1
        self.m0 = _classifier().fit(c.X[~t], c.churned[~t])
        m1 = _classifier().fit(c.X[t], c.churned[t])
        # churn prevented, as seen from each group
        d_treated = self.m0.predict_proba(c.X[t])[:, 1] - c.churned[t]
        d_control = c.churned[~t] - m1.predict_proba(c.X[~t])[:, 1]
        self.tau1 = _regressor().fit(c.X[t], d_treated)
        self.tau0 = _regressor().fit(c.X[~t], d_control)
        self.e = c.treat_share  # known, because the campaign was randomized
        return self

    def predict(self, X: np.ndarray) -> Scores:
        p0 = self.m0.predict_proba(X)[:, 1]
        tau = self.e * self.tau0.predict(X) + (1 - self.e) * self.tau1.predict(X)
        return Scores(p0, np.clip(p0 - tau, 0.0, 1.0))


MODELS = [RiskModel, SLearner, TLearner, XLearner]
