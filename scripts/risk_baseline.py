"""Post-freeze diagnostic: risk targeting with *perfect* churn probabilities.

Rebuilds the exact test sets of reports/runs.jsonl (same seed, same draw order,
checked against the stored best-possible profit) and ranks customers by the true
churn probability, and by true probability x customer value. No model is fit,
so this is the best case for risk targeting.

Run: python scripts/risk_baseline.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from uplift import evaluate as ev
from uplift import policy, samples


def main() -> None:
    runs = [json.loads(line) for line in Path("reports/runs.jsonl").read_text(encoding="utf-8").splitlines()]
    lines = ["Post-freeze diagnostic: top 20% by the true churn probability, on the same test sets as "
             "reports/results.md. Profit per 1,000 customers, ± is the 95% margin over seeds.", "",
             "| training campaign | true churn risk | true value at risk | fitted value at risk (from runs) | best possible |",
             "|---|---|---|---|---|"]
    for n in sorted({r["n_train"] for r in runs}):
        rows = []
        for r in (r for r in runs if r["n_train"] == n):
            rng = np.random.default_rng(r["seed"])
            samples.campaign(n, rng)
            samples.campaign(ev.HOLDOUT_SIZE, rng)
            X, truth = samples.customers(ev.TEST_SIZE, rng)
            best = policy.true_profit(samples.true_gain(X, truth) > 0, X, truth)
            if abs(best - r["true"]["oracle_positive"]) > 1e-6:
                raise SystemExit(f"seed {r['seed']}: test set does not match the stored run")
            risk = policy.true_profit(policy.top_share(truth.p0, ev.BUDGET), X, truth)
            var = policy.true_profit(policy.top_share(truth.p0 * samples.customer_value(X), ev.BUDGET), X, truth)
            rows.append((risk, var, r["true"]["risk/top20"], best))
        a = np.array(rows)
        m, e = a.mean(0), 1.96 * a.std(0, ddof=1) / np.sqrt(len(a))
        lines.append(f"| {n:,} | {m[0]:,.0f} ± {e[0]:,.0f} ({100 * m[0] / m[3]:.0f}%) | {m[1]:,.0f} ± {e[1]:,.0f} | "
                     f"{m[2]:,.0f} | {m[3]:,.0f} |")
    text = "\n".join(lines) + "\n"
    Path("reports/risk_baseline.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
