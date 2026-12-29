"""Synthetic subscription customers whose true reaction to an offer is known.

Each customer has two churn probabilities: `p0` without the offer and `p1` with it.
Real data never shows both, which is why uplift is hard. Here both are kept, in a
`Truth` object separate from the features, so policies can be scored on what the
offer really did.

The world is built so that churn risk and the offer's effect are related but not
the same thing:
- unhappy month-to-month customers with support tickets are persuadable;
- customers whose usage is collapsing leave anyway (lost causes);
- long-tenure two-year customers are pushed to leave by the contact itself,
  because it reminds them to shop around (sleeping dogs);
- loyal low-risk customers stay anyway (sure things).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURES = [
    "tenure_months", "monthly_spend", "support_tickets", "usage_trend",
    "month_to_month", "two_year", "autopay", "noise_1", "noise_2",
]
COL = {name: i for i, name in enumerate(FEATURES)}

MARGIN = 0.35  # share of spend that is profit
MONTHS_OF_VALUE = 12  # a retained customer is worth a year of margin
DISCOUNT_MONTHS = 0.5  # the offer: half a month free, paid by everyone who stays
CONTACT_COST = 1.0


@dataclass(frozen=True)
class World:
    """How customers are drawn and how the offer works. Defaults are the training world."""

    contract_mix: tuple[float, float, float] = (0.5, 0.3, 0.2)  # month-to-month, one-year, two-year
    ticket_rate: float = 0.8
    effect_scale: float = 1.0  # multiplies the offer's helpful effect
    backfire: float = 0.9  # logit added for sleeping dogs when contacted


@dataclass
class Truth:
    """What the offer really does to each customer. Never passed to a model."""

    p0: np.ndarray  # churn probability without the offer
    p1: np.ndarray  # churn probability with the offer

    @property
    def uplift(self) -> np.ndarray:
        """Churn prevented by the offer (negative: the offer causes churn)."""
        return self.p0 - self.p1


@dataclass
class Campaign:
    """A randomized campaign: who was contacted and who churned. This is all a company sees."""

    X: np.ndarray
    treated: np.ndarray  # 1 = got the offer
    churned: np.ndarray  # 1 = left
    treat_share: float
    truth: Truth = field(repr=False, default=None)  # kept only for evaluation


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def customers(n: int, rng: np.random.Generator, world: World = World()) -> tuple[np.ndarray, Truth]:
    """Draw `n` customers: their features and, separately, their true churn probabilities."""
    contract = rng.choice(3, size=n, p=world.contract_mix)
    m2m = (contract == 0).astype(float)
    two_year = (contract == 2).astype(float)
    tenure = np.clip(1 + rng.exponential(18, size=n) + 14 * two_year, 1, 72).round()
    spend = np.round(np.exp(rng.normal(np.log(45), 0.45, size=n)), 2)
    tickets = rng.poisson(world.ticket_rate * (1 + 0.8 * m2m)).astype(float)
    usage = rng.normal(0, 1, size=n)
    autopay = (rng.random(n) < 0.6 - 0.2 * m2m).astype(float)
    X = np.column_stack([tenure, spend, tickets, usage, m2m, two_year, autopay,
                         rng.normal(size=n), rng.normal(size=n)])

    base = (-2.4 + 1.1 * m2m - 0.6 * two_year + 0.35 * tickets - 0.025 * tenure
            - 0.7 * usage + 0.4 * (1 - autopay))
    helps = (1.0 * m2m * _sigmoid(1.5 * (tickets - 1)) + 0.5 * (spend < 40)) * (usage > -0.7)
    sleeping_dog = two_year * (tenure > 24)
    effect = -world.effect_scale * helps + world.backfire * sleeping_dog
    return X, Truth(p0=_sigmoid(base), p1=_sigmoid(base + effect))


def campaign(n: int, rng: np.random.Generator, treat_share: float = 0.2, world: World = World()) -> Campaign:
    """A randomized campaign over `n` new customers, with outcomes drawn from the truth."""
    X, truth = customers(n, rng, world)
    treated = (rng.random(n) < treat_share).astype(int)
    p = np.where(treated == 1, truth.p1, truth.p0)
    churned = (rng.random(n) < p).astype(int)
    return Campaign(X, treated, churned, treat_share, truth)


# ---------------------------------------------------------------- money

def customer_value(X: np.ndarray) -> np.ndarray:
    """Margin kept if the customer stays."""
    return MONTHS_OF_VALUE * MARGIN * X[:, COL["monthly_spend"]]


def discount_cost(X: np.ndarray) -> np.ndarray:
    """What the offer costs for one customer who stays (whether or not the offer made them stay)."""
    return DISCOUNT_MONTHS * X[:, COL["monthly_spend"]]


def true_gain(X: np.ndarray, truth: Truth) -> np.ndarray:
    """Expected profit from offering to each customer, compared with not offering."""
    return truth.uplift * customer_value(X) - (1 - truth.p1) * discount_cost(X) - CONTACT_COST


def describe(X: np.ndarray, truth: Truth) -> dict:
    """Facts about a population that decide how hard targeting is."""
    u = truth.uplift
    gain = true_gain(X, truth)
    return {
        "customers": len(u),
        "churn_without_offer": float(truth.p0.mean()),
        "churn_with_offer": float(truth.p1.mean()),
        "mean_uplift": float(u.mean()),
        "share_offer_backfires": float(np.mean(u < -0.005)),
        "share_profitable_to_contact": float(np.mean(gain > 0)),
        "corr_risk_uplift": float(np.corrcoef(truth.p0, u)[0, 1]),
    }
