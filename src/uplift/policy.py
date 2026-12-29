"""Turn scores into a contact list, and value that list two ways.

- `true_profit` uses the known effects. Only a simulation has it; it is used for
  the final report and never to choose anything.
- `holdout_profit` is what a company can actually compute: the profit of a policy
  estimated on a randomized holdout campaign by inverse propensity weighting.
  Model choice uses only this.

Profit is per 1,000 customers, compared with contacting nobody.
"""

from __future__ import annotations

import numpy as np

from .models import Scores
from .samples import CONTACT_COST, Campaign, Truth, customer_value, discount_cost, true_gain

PER = 1000


def expected_gain(scores: Scores, X: np.ndarray) -> np.ndarray:
    """Predicted profit from contacting each customer.

    Uplift models: value saved minus the discount paid to everyone who stays.
    The risk model cannot say what the offer changes, so it ranks by value at risk.
    """
    if scores.uplift is None:
        return scores.p0 * customer_value(X)
    return scores.uplift * customer_value(X) - (1 - scores.p1) * discount_cost(X) - CONTACT_COST


def top_share(score: np.ndarray, share: float) -> np.ndarray:
    """Contact the highest-scoring `share` of customers (a fixed budget)."""
    k = int(round(share * len(score)))
    mask = np.zeros(len(score), dtype=bool)
    if k:
        mask[np.argsort(-score, kind="stable")[:k]] = True
    return mask


def positive(score: np.ndarray) -> np.ndarray:
    """Contact everyone whose predicted profit is above zero (no fixed budget)."""
    return score > 0


def true_profit(mask: np.ndarray, X: np.ndarray, truth: Truth) -> float:
    return float(true_gain(X, truth)[mask].sum() / len(mask) * PER)


def holdout_profit(mask: np.ndarray, c: Campaign) -> float:
    """Inverse-propensity estimate of a policy's profit on a randomized holdout."""
    stayed = 1 - c.churned
    value = customer_value(c.X)
    realized_if_treated = stayed * (value - discount_cost(c.X)) - CONTACT_COST
    realized_if_not = stayed * value
    e = c.treat_share
    t = c.treated
    per_customer = mask * (t / e * realized_if_treated - (1 - t) / (1 - e) * realized_if_not)
    return float(per_customer.mean() * PER)
