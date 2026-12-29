"""Repeat train → choose → score over many seeds and training sizes.

For each seed:
1. a randomized training campaign (20% contacted);
2. a randomized holdout campaign, which is what a company would use to compare
   policies;
3. 50,000 new customers whose true effects are known, used only for scoring.

Every run is appended to a JSON-lines file as soon as it finishes, so a crash
loses at most one run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import policy, samples
from .models import MODELS

BUDGET = 0.20
HOLDOUT_SIZE = 20_000
TEST_SIZE = 50_000


def one_run(seed: int, n_train: int, world: samples.World = samples.World(),
            test_world: samples.World | None = None, calibration: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    train = samples.campaign(n_train, rng, world=world)
    holdout = samples.campaign(HOLDOUT_SIZE, rng, world=world)
    X, truth = samples.customers(TEST_SIZE, rng, test_world or world)
    gain = samples.true_gain(X, truth)

    out = {"seed": seed, "n_train": n_train, "true": {}, "holdout": {}}
    out["true"]["nobody"] = 0.0
    out["true"]["everybody"] = policy.true_profit(np.ones(len(X), bool), X, truth)
    out["true"]["random_top20"] = policy.true_profit(rng.random(len(X)) < BUDGET, X, truth)
    out["true"]["oracle_top20"] = policy.true_profit(policy.top_share(gain, BUDGET), X, truth)
    out["true"]["oracle_positive"] = policy.true_profit(gain > 0, X, truth)
    out["holdout"]["everybody"] = policy.holdout_profit(np.ones(HOLDOUT_SIZE, bool), holdout)

    calib = {}
    for model_class in MODELS:
        model = model_class().fit(train)
        test_gain = policy.expected_gain(model.predict(X), X)
        hold_gain = policy.expected_gain(model.predict(holdout.X), holdout.X)
        rules = {"top20": lambda g: policy.top_share(g, BUDGET)}
        if model.name != "risk":
            rules["positive"] = policy.positive
        for rule, make in rules.items():
            key = f"{model.name}/{rule}"
            out["true"][key] = policy.true_profit(make(test_gain), X, truth)
            out["holdout"][key] = policy.holdout_profit(make(hold_gain), holdout)
            if rule == "positive":
                out.setdefault("contacted_share", {})[key] = float(np.mean(make(test_gain)))
        if calibration and model.name != "risk":
            pred = model.predict(X).uplift
            edges = np.quantile(pred, np.linspace(0, 1, 11))
            idx = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, 9)
            calib[model.name] = [[float(pred[idx == d].mean()), float(truth.uplift[idx == d].mean())]
                                 for d in range(10)]
    if calib:
        out["calibration"] = calib

    candidates = [k for k in out["holdout"] if "/" in k]
    picked = max(candidates, key=lambda k: out["holdout"][k])
    best = max(candidates, key=lambda k: out["true"][k])
    out["picked_by_holdout"] = picked
    out["best_by_truth"] = best
    return out


def run_many(path: str | Path, seeds: list[int], sizes: list[int], **kwargs) -> list[dict]:
    """Run every (size, seed) not already in `path`, appending each result as it finishes."""
    path = Path(path)
    done = set()
    results = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["n_train"], r["seed"]))
            results.append(r)
    for n in sizes:
        for seed in seeds:
            if (n, seed) in done:
                continue
            r = one_run(seed, n, calibration=(seed == seeds[0]), **kwargs)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(r) + "\n")
            results.append(r)
            print(f"n={n} seed={seed} picked {r['picked_by_holdout']} "
                  f"(truth best {r['best_by_truth']})", flush=True)
    return results


# ---------------------------------------------------------------- summary

def _mean_margin(values: list[float]) -> tuple[float, float]:
    a = np.array(values, dtype=float)
    if len(a) < 2:
        return float(a.mean()), 0.0
    return float(a.mean()), float(1.96 * a.std(ddof=1) / math.sqrt(len(a)))


def summarize(results: list[dict]) -> str:
    lines = []
    for n in sorted({r["n_train"] for r in results}):
        runs = [r for r in results if r["n_train"] == n]
        keys = list(runs[0]["true"])
        oracle = np.mean([r["true"]["oracle_positive"] for r in runs])
        lines += [f"### Training campaign of {n:,} customers ({len(runs)} seeds)", "",
                  "| policy | true profit per 1,000 customers | share of best possible | holdout estimate |",
                  "|---|---|---|---|"]
        for key in keys:
            m, e = _mean_margin([r["true"][key] for r in runs])
            hold = [r["holdout"][key] for r in runs if key in r["holdout"]]
            hold_text = "{:,.0f} ± {:,.0f}".format(*_mean_margin(hold)) if hold else "-"
            lines.append(f"| {key} | {m:,.0f} ± {e:,.0f} | {100 * m / oracle:.0f}% | {hold_text} |")
        agree = np.mean([r["picked_by_holdout"] == r["best_by_truth"] for r in runs])
        regret = [r["true"][r["best_by_truth"]] - r["true"][r["picked_by_holdout"]] for r in runs]
        picks = {}
        for r in runs:
            picks[r["picked_by_holdout"]] = picks.get(r["picked_by_holdout"], 0) + 1
        lines += ["", f"The holdout picked the truly best policy in {100 * agree:.0f}% of seeds. "
                  f"Profit lost by trusting the holdout's pick: {np.mean(regret):,.0f} per 1,000 on average. "
                  f"Picks: {', '.join(f'{k} ({v})' for k, v in sorted(picks.items(), key=lambda kv: -kv[1]))}.", ""]
        shares = {}
        for r in runs:
            for k, v in r.get("contacted_share", {}).items():
                shares.setdefault(k, []).append(v)
        if shares:
            lines.append("Share contacted by the 'positive' rule: " + ", ".join(
                f"{k.split('/')[0]} {100 * np.mean(v):.0f}%" for k, v in shares.items()) + ".")
            lines.append("")
    with_calib = [r for r in results if "calibration" in r]
    calib = next((r for r in with_calib if r["n_train"] == 20_000), with_calib[0] if with_calib else None)
    if calib:
        lines += [f"### Predicted vs true uplift by decile of prediction (n={calib['n_train']:,}, seed {calib['seed']})",
                  "", "| decile | " + " | ".join(f"{m} predicted / true" for m in calib["calibration"]) + " |",
                  "|---|" + "---|" * len(calib["calibration"])]
        for d in range(10):
            cells = [f"{100 * v[d][0]:+.1f} / {100 * v[d][1]:+.1f}" for v in calib["calibration"].values()]
            lines.append(f"| {d + 1} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("Uplift in percentage points of churn prevented.")
    return "\n".join(lines)
