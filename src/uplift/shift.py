"""What happens when the world moves after the campaign the models learned from.

Written after commit 9332b7a froze the models and policies.

Two kinds of change, kept apart because they fail in different ways:
- `mix`: the customer base changes (more month-to-month, more tickets), but each
  kind of customer reacts to the offer as before. A model can carry over.
- `weaker_offer`: the offer itself works half as well (say a competitor now
  matches it). Nothing in the old campaign can show this.

For each, three numbers per policy:
- the true profit in the new world;
- what the old holdout claims, which is what a team would report if it
  re-used last quarter's test;
- what a small new randomized holdout from the new world estimates.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import evaluate, policy, samples
from .models import RiskModel, TLearner, XLearner

SCENARIOS = {
    "mix": samples.World(contract_mix=(0.7, 0.2, 0.1), ticket_rate=1.2),
    "weaker_offer": samples.World(effect_scale=0.5),
}
NEW_HOLDOUT = 10_000


def shifted_run(seed: int, scenario: str, n_train: int = 20_000) -> dict:
    new_world = SCENARIOS[scenario]
    rng = np.random.default_rng(10_000 + seed)
    train = samples.campaign(n_train, rng)
    old_holdout = samples.campaign(evaluate.HOLDOUT_SIZE, rng)
    new_holdout = samples.campaign(NEW_HOLDOUT, rng, world=new_world)
    X, truth = samples.customers(evaluate.TEST_SIZE, rng, new_world)
    gain = samples.true_gain(X, truth)

    out = {"seed": seed, "scenario": scenario, "world": samples.describe(X, truth), "rows": {}}
    out["rows"]["everybody"] = {"true": policy.true_profit(np.ones(len(X), bool), X, truth)}
    out["rows"]["oracle_positive"] = {"true": policy.true_profit(gain > 0, X, truth)}
    for model_class in (RiskModel, TLearner, XLearner):
        model = model_class().fit(train)
        rule = (lambda g: policy.top_share(g, evaluate.BUDGET)) if model.name == "risk" else policy.positive
        key = f"{model.name}/{'top20' if model.name == 'risk' else 'positive'}"

        def mask_for(features):
            return rule(policy.expected_gain(model.predict(features), features))

        out["rows"][key] = {
            "true": policy.true_profit(mask_for(X), X, truth),
            "old_holdout": policy.holdout_profit(mask_for(old_holdout.X), old_holdout),
            "new_holdout": policy.holdout_profit(mask_for(new_holdout.X), new_holdout),
        }
    return out


def run(path: str | Path, seeds: list[int]) -> list[dict]:
    path = Path(path)
    results = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    done = {(r["scenario"], r["seed"]) for r in results}
    for scenario in SCENARIOS:
        for seed in seeds:
            if (scenario, seed) in done:
                continue
            r = shifted_run(seed, scenario)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(r) + "\n")
            results.append(r)
            print(f"{scenario} seed={seed} done", flush=True)
    return results


def summarize(results: list[dict]) -> str:
    lines = []
    for scenario in SCENARIOS:
        runs = [r for r in results if r["scenario"] == scenario]
        if not runs:
            continue
        w = runs[0]["world"]
        lines += [f"### {scenario} ({len(runs)} seeds)", "",
                  f"New world: churn {100 * w['churn_without_offer']:.1f}% without the offer, "
                  f"mean uplift {100 * w['mean_uplift']:+.1f} points, "
                  f"{100 * w['share_profitable_to_contact']:.0f}% worth contacting.", "",
                  "| policy | true profit per 1,000 | old holdout says | new 10k holdout says |",
                  "|---|---|---|---|"]
        for key in runs[0]["rows"]:
            cells = []
            for field in ("true", "old_holdout", "new_holdout"):
                values = [r["rows"][key][field] for r in runs if field in r["rows"][key]]
                cells.append("{:,.0f} ± {:,.0f}".format(*evaluate._mean_margin(values)) if values else "-")
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)
