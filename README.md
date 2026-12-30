# retention-uplift

[![CI](https://github.com/piterramon33/retention-uplift/actions/workflows/ci.yml/badge.svg)](https://github.com/piterramon33/retention-uplift/actions/workflows/ci.yml)

Most retention programs send the offer to the customers most likely to leave.
That sounds right, and it leaves most of the money on the table, or loses it
once big spenders are put first. Some of those customers leave anyway. Some
would have stayed anyway, and still collect the discount. And some are pushed
out by the contact itself, because it reminds them to shop around.

This project scores customers by the **change the offer makes**, using uplift
models, and measures every way of choosing against the true effect of the offer.
That is only possible because the data is simulated and both outcomes of every
customer are known.

| who gets the offer (20,000-customer training campaign) | profit per 1,000 customers | share of best possible |
|---|---|---|
| everybody | −14,704 | − |
| the 20% with the most value at risk (churn risk × customer value) | **−654** | − |
| nobody | 0 | 0% |
| the 20% most likely to leave, ranked by the *true* churn probability | 436 ± 16 | 19% |
| uplift, X-learner, "contact if expected profit > 0" | 1,208 | 53% |
| uplift, S-learner, "contact if expected profit > 0" | **1,876** | **82%** |
| best possible (knowing the true effects) | 2,294 | 100% |

Ranking by value at risk, the common version that favors big spenders, is worse
than doing nothing. Ranking by churn probability alone makes a little money, but
even with a perfect churn model it reaches only 19% of what is possible. That
row uses the true probabilities from the simulation, not a fitted model, so it
is the best case for risk targeting. A better churn model would not rescue
value at risk either: ranked by the *true* probability times customer value, it
still loses 553 per 1,000. Both rows were computed after the freeze, on the
same 10 test sets as the rest of the table
([scripts/risk_baseline.py](scripts/risk_baseline.py),
[reports/risk_baseline.md](reports/risk_baseline.md)).

## The simulated world

These customers are synthetic, so for each one both churn probabilities are
known: without the offer (`p0`) and with it (`p1`). They are kept in a `Truth`
object that no model ever sees, and a test checks that no feature column equals
them. Four kinds of customer are built in:

- **persuadable**: unhappy month-to-month customers with support tickets, and
  low spenders;
- **lost causes**: customers whose usage is collapsing, who leave either way;
- **sure things**: loyal low-risk customers;
- **sleeping dogs**: long-tenure two-year customers, whom the contact pushes to
  leave.

Facts about the world, from 200,000 customers:
- churn is 18.9% without the offer;
- the offer prevents 4.0 points on average;
- it backfires for 11% of customers;
- only 16% are worth contacting once the cost is counted;
- churn risk and the offer's true effect have a correlation of 0.44, so related
  but far from the same thing.

**Money.** A retained customer is worth a year of margin (35% of monthly spend
× 12). The offer is half a month free, and it is paid by **everyone who stays
after being contacted**, including those who would have stayed anyway. Each
contact also costs 1. That cost is why choosing who to contact matters.

**The data a company would have** is one randomized campaign in which 20% of
customers got the offer. The split is unbalanced on purpose, since that is
where the X-learner is supposed to help.

## What was compared

| method | what it does |
|---|---|
| risk | churn model on the customers who were not contacted; ranks by value at risk |
| S-learner | one model with "contacted" as a feature; uplift = prediction with it off minus with it on |
| T-learner | one model per group |
| X-learner | Künzel et al. (2019): imputes each customer's effect from the other group's model, then smooths it; built for unbalanced campaigns |

All four use the same gradient boosting settings, fixed before any result and
never tuned against the true effects. There are two ways to turn scores into a
contact list:
- **top20**: a fixed budget, contacting the top 20%;
- **positive**: contact everyone whose predicted profit, saved value minus the
  discount paid to all who stay, is above zero.

### What a company can use to choose

A company never sees the true effects. It can run a second randomized campaign
(a **holdout**) and estimate each policy's profit from it by inverse propensity
weighting. **Model choice here uses only that holdout.** The true effects are
used for the final scores alone.

### The freeze

Models, policies and the evaluation were committed in `9332b7a` before any
result against the true effects was seen. The shifted populations were written
after that, in `124e111`, and before the main results came in. Nothing was
tuned after that. One thing was changed before the freeze, on purpose: the
simulated world itself. Its first version made risk and uplift almost the same
thing (correlation 0.72), which would have decided the comparison in advance.

## Results

10 seeds per row. Each seed has a new training campaign, a new 20,000-customer
holdout and 50,000 new customers to score. `±` is the 95% margin over seeds.
Full tables are in [`reports/results.md`](reports/results.md).

### Profit by training size (rule: contact if expected profit > 0)

| training campaign | S-learner | T-learner | X-learner | value at risk (top 20%) |
|---|---|---|---|---|
| 5,000 customers | **52%** (1,186 ± 124) | −15% (−347 ± 163) | 10% (221 ± 158) | −30% |
| 20,000 | **82%** (1,876 ± 48) | 38% (871 ± 101) | 53% (1,208 ± 80) | −28% |
| 80,000 | **90%** (2,046 ± 24) | 77% (1,750 ± 56) | **90%** (2,039 ± 40) | −27% |

The table gives the share of the best possible profit, with profit per 1,000
customers in brackets. Three things stand out:

1. **Value-at-risk targeting loses money at every size.** Its top 20% is full
   of lost causes and sleeping dogs. More data does not fix it, because it
   answers the wrong question. Plain risk ranking does better, but stays far
   below uplift even with perfect churn probabilities, as the first table shows.
2. **The simplest uplift model wins with little data.** The X-learner is the
   textbook choice for an unbalanced campaign, but it only catches up with
   80,000 customers. At 5,000 the T-learner loses money.
3. **The reason is exaggeration.** Below, by decile of predicted uplift at
   20,000 customers, are predicted against true effects. The T-learner and
   X-learner spread their predictions too wide: their top decile predicts 25
   and 22 points where the truth is 17. That makes them contact 20-23% of
   customers when only 16% are worth it. The S-learner shrinks the effect toward
   zero, so it contacts 13% and keeps most of the profit.

| decile of prediction | S-learner predicted / true | T-learner predicted / true | X-learner predicted / true |
|---|---|---|---|
| 1 (lowest) | −0.5 / −0.5 | −12.3 / −0.0 | −8.9 / −1.0 |
| 5 | +0.9 / +0.9 | +2.8 / +0.9 | +2.9 / +1.2 |
| 8 | +4.4 / +6.1 | +9.5 / +5.8 | +8.6 / +5.7 |
| 10 (highest) | +17.2 / +20.2 | +25.5 / +16.6 | +21.9 / +17.5 |

Points of churn prevented, from one seed.

### Can the holdout tell the methods apart?

Partly. A 20,000-customer holdout reliably separates the big things: uplift
models make money, risk targeting and contacting everybody lose it. Its
estimate for "everybody" is unbiased: −14,637 estimated against −14,704 true.

It cannot reliably rank the uplift models against each other. Its margin of
error, about ±400-900 per 1,000, is larger than the gaps between them. Picking
the policy with the best holdout estimate found the truly best one in only
**30-40% of seeds**. Because the leaders are close, trusting the holdout's pick
cost only **69-159 per 1,000** against the truly best choice.

### When the world moves

The models were trained on the original campaign and then scored in two new
worlds, with 10 seeds each. Each world was checked two ways: against the
original holdout, which is what a team would show if it re-used last quarter's
test, and against a small new 10,000-customer holdout.

**The customer mix changes.** There are more month-to-month customers and more
tickets, but each kind of customer reacts as before.

| policy | true profit per 1,000 | old holdout says | new holdout says |
|---|---|---|---|
| best possible | 5,484 | | |
| X-learner, positive | **4,053** ± 214 (74%) | 2,007 ± 566 | 3,450 ± 1,384 |
| T-learner, positive | 3,599 ± 232 | 1,805 ± 819 | 2,334 ± 1,887 |
| value at risk, top 20% | 1,249 ± 64 | −229 ± 698 | 1,738 ± 1,236 |

The models carry over, because they learned how each kind of customer reacts.
The old holdout understates the profit, since it measures the old population.

**The offer works half as well**, for example because a competitor now matches
it. Nothing in the old campaign can show this.

| policy | true profit per 1,000 | old holdout says | new holdout says |
|---|---|---|---|
| best possible | 491 | | |
| X-learner, positive | **−511** ± 112 | **+2,007** ± 566 | +169 ± 1,155 |
| T-learner, positive | −980 ± 151 | +1,805 ± 819 | −821 ± 858 |
| value at risk, top 20% | −2,282 ± 57 | −229 ± 698 | −2,371 ± 1,710 |

This is the dangerous case. Every model now loses money. The old holdout still
reports about **+2,000**, so a team re-using last quarter's test would report a
profit while losing one. A small new randomized holdout points the right way,
near zero or below. **Keep a fresh randomized holdout in every campaign.**

The S-learner is not in this part. The models to include (risk, T, X) were
chosen when this part was written, before the main results showed the S-learner
winning. Adding it afterwards would have meant choosing the study by its
results.

## Use

```bash
pip install -e ".[dev]"
uplift plan          # simulate a campaign, fit the X-learner, compare with risk targeting
uplift evaluate      # the full comparison, slow (about 1-2 hours on a modest laptop)
uplift shift         # the frozen models in the two shifted worlds
```

```
$ uplift plan
Contact 9,640 of 50,000 customers (19%).
Holdout estimate: 425 per 1,000 customers vs contacting nobody.
True profit (known only in simulation): 1,240 per 1,000.
Contacting the same number by churn risk instead: 323 per 1,000.
Overlap with the highest-risk list: 55%.
```

The gap between the holdout estimate (425) and the true profit (1,240) on a
single seed is the holdout noise described above. The risk line here ranks by
the X-learner's own churn estimate alone. The `risk` method in the tables
ranks by value at risk, which favors big spenders and does worse.

From Python:

```python
import numpy as np
from uplift import policy, samples
from uplift.models import SLearner

rng = np.random.default_rng(0)
campaign = samples.campaign(20_000, rng)        # your randomized campaign: X, treated, churned
model = SLearner().fit(campaign)
X_new, _ = samples.customers(10_000, rng)       # customers to decide on
contact = policy.positive(policy.expected_gain(model.predict(X_new), X_new))
```

With real data, build a `samples.Campaign(X, treated, churned, treat_share)` from
your own randomized test, and replace `customer_value` and `discount_cost` with
your own economics.

## Layout

| file | what it does |
|---|---|
| `src/uplift/samples.py` | the simulated customers, their true reaction, and the money |
| `src/uplift/models.py` | risk, S-, T- and X-learner |
| `src/uplift/policy.py` | contact lists, true profit, holdout estimate |
| `src/uplift/evaluate.py` | many seeds and training sizes; each run is saved as it finishes |
| `src/uplift/shift.py` | the two shifted worlds |

## Limits

- The world is simulated. Real customers have effects that are harder to learn,
  and the ranking of methods may differ, so the measured part to trust is the
  method: freeze, choose with a holdout, check against what is known.
- One model setting for all methods. A tuned X-learner, for example with stronger
  smoothing of the imputed effects, may close the gap at small sizes. Tuning it
  against the true effects would have broken the evaluation, and tuning it on
  the holdout was not tried.
- Profit uses expected values. A single real campaign adds outcome noise on top.
- The offer is one discount. Choosing among several offers per customer is a
  different problem.
