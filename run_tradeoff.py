"""Matched-friction comparison: Static-DenseAE vs CTRA-v2 (configuration
frozen from the pre-test selection: DenseAE, lam=0.5, w=1, p0=0.95,
share=0.5) across a range of step-up budgets. Deny budget = step budget / 10.
Usage: python run_tradeoff.py --cache ..\\results_r4.2\\features_r4.2.pkl --out ..\\results_tradeoff --seeds 5
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from ctrust.features import add_deviation
from ctrust.models import DenseAE, ecdf_calibrate
from ctrust.trust import Policy, TrustParams, beta_trust
from run_experiments import insider_table, response_metrics, split_days
from run_v2 import hybrid_actions

BUDGETS = [0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.03, 0.05]
FROZEN = TrustParams(0.5, 1.0, 0.95)
SHARE = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="results_tradeoff")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = add_deviation(pd.read_pickle(a.cache))
    users, y = df["user"].values, df["label"].values
    meta = df[["user", "day"]].reset_index(drop=True)
    cols = [c for c in df.columns if c.startswith(("r_", "z_"))] + ["weekend"]
    tr, ca, te, _ = split_days(df)
    ins_te = insider_table(meta, y, te)
    ins_all = pd.read_csv(a.cache.replace(".pkl", "_insiders.csv"))
    scen = dict(zip(ins_all["user"], ins_all["scenario"]))
    X = df[cols].values.astype(np.float32)
    X = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)
    rows, per_ins = [], []
    for seed in range(a.seeds):
        M = DenseAE(seed).fit(X[tr])
        s = M.score(X)
        p = ecdf_calibrate(s[tr], s)
        rt = 1 - beta_trust(p, users, FROZEN)[0]
        for b in BUDGETS:
            for name, act in [("Static-DenseAE", Policy(b, b / 10).fit(p[ca]).decide(p)),
                              ("CTRA-v2", hybrid_actions(p, rt, ca, SHARE, b, b / 10))]:
                m = response_metrics(act, meta, ins_te, te)
                m.update(method=name, seed=seed, budget=b)
                rows.append(m)
                if b == 0.02:
                    sub = meta[te].assign(a=act[te])
                    for _, r in ins_te.iterrows():
                        w = sub[(sub["user"] == r["user"]) & (sub["day"] >= r["first"]) &
                                (sub["day"] <= r["last"] + pd.Timedelta(days=7))]
                        per_ins.append({"method": name, "seed": seed, "user": r["user"],
                                        "scenario": scen.get(r["user"]), "hit": int((w["a"] > 0).any()),
                                        "deny": int((w["a"] == 2).any())})
        print("seed", seed, "done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "tradeoff_per_seed.csv"), index=False)
    summ = res.groupby(["method", "budget"])[["detect_rate", "deny_detect_rate", "median_delay_days",
                                              "benign_friction_per_1k", "benign_deny_per_1k",
                                              "benign_users_challenged"]].agg(["mean", "std"])
    summ.to_csv(os.path.join(a.out, "tradeoff_summary.csv"))
    pi = pd.DataFrame(per_ins)
    pi.to_csv(os.path.join(a.out, "per_insider_budget2pct.csv"), index=False)
    by_s = pi.groupby(["method", "scenario"])[["hit", "deny"]].mean()
    by_s.to_csv(os.path.join(a.out, "per_scenario_budget2pct.csv"))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summ.round(3).to_string())
        print(by_s.round(3).to_string())
        print("test insiders per scenario:", pi[pi.seed == 0].groupby(["method", "scenario"]).size().to_dict())


if __name__ == "__main__":
    main()
