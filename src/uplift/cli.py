"""Command line.

  uplift plan                     simulate a campaign, fit the X-learner, show who to contact
  uplift evaluate                 the full comparison (slow), written to reports/
  uplift shift                    the frozen models after the customers or the offer change
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import evaluate, policy, samples
from .models import XLearner


def cmd_plan(args) -> int:
    rng = np.random.default_rng(args.seed)
    train = samples.campaign(args.train, rng)
    holdout = samples.campaign(args.holdout, rng)
    model = XLearner().fit(train)
    X, truth = samples.customers(args.customers, rng)
    gain = policy.expected_gain(model.predict(X), X)
    mask = policy.positive(gain)
    hold_mask = policy.positive(policy.expected_gain(model.predict(holdout.X), holdout.X))
    risk_rank = policy.top_share(model.predict(X).p0, mask.mean())
    print(f"Contact {mask.sum():,} of {len(X):,} customers ({100 * mask.mean():.0f}%).")
    print(f"Holdout estimate: {policy.holdout_profit(hold_mask, holdout):,.0f} per 1,000 customers vs contacting nobody.")
    print(f"True profit (known only in simulation): {policy.true_profit(mask, X, truth):,.0f} per 1,000.")
    print(f"Contacting the same number by churn risk instead: {policy.true_profit(risk_rank, X, truth):,.0f} per 1,000.")
    print(f"Overlap with the highest-risk list: {100 * (mask & risk_rank).sum() / max(mask.sum(), 1):.0f}%.")
    return 0


def cmd_evaluate(args) -> int:
    out = Path(args.reports)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seeds))
    sizes = [int(s) for s in args.sizes.split(",")]
    results = evaluate.run_many(out / "runs.jsonl", seeds, sizes)
    text = evaluate.summarize(results)
    (out / "results.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def cmd_shift(args) -> int:
    from . import shift

    out = Path(args.reports)
    out.mkdir(parents=True, exist_ok=True)
    results = shift.run(out / "shift_runs.jsonl", list(range(args.seeds)))
    text = shift.summarize(results)
    (out / "shift.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="uplift", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="simulate a campaign and plan who to contact")
    p.add_argument("--train", type=int, default=20_000)
    p.add_argument("--holdout", type=int, default=20_000)
    p.add_argument("--customers", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("evaluate", help="compare every model and policy over many seeds")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--sizes", default="5000,20000,80000")
    p.add_argument("--reports", default="reports")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("shift", help="score the frozen models after the customers or the offer change")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--reports", default="reports")
    p.set_defaults(func=cmd_shift)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
