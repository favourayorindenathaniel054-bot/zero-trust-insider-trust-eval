"""CTRA-v2: hybrid instantaneous + accumulated-trust policy with all design
choices selected on pre-test data only. The test window is scored once.

Selection protocol
  * Encoders are fitted on the training window without labels (as in v1).
  * Every candidate configuration (encoder set, trust dynamics, budget split)
    gets policy thresholds from the calibration window and is scored on the
    labelled PRE-TEST period (training + calibration windows).
  * The configuration with the highest pre-test insider detection rate
    (ties broken by lower benign friction) is frozen and evaluated on test.
  * A random-score baseline gives the coverage obtainable by chance at the
    same friction budget.
Usage: python run_v2.py --cache ..\\results_r4.2\\features_r4.2.pkl --out ..\\results_v2 --seeds 5
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ctrust.features import add_deviation
from ctrust.models import DenseAE, IForest, TemporalAE, ecdf_calibrate
from ctrust.trust import ALLOW, Policy, TrustParams, beta_trust
from run_experiments import insider_table, response_metrics, split_days

ENCODER_SETS = {"IForest": ["IForest"], "DenseAE": ["DenseAE"], "TemporalAE": ["TemporalAE"],
                "DenseAE+TemporalAE": ["DenseAE", "TemporalAE"],
                "All three": ["IForest", "DenseAE", "TemporalAE"]}
LAMS, WS, P0S, SHARES = [0.5, 0.7, 0.9], [1.0, 4.0], [0.9, 0.95], [1.0, 0.75, 0.5]


def hybrid_actions(p, risk_trust, ca, share, b_s, b_d):
    inst = Policy(b_s * share, b_d * share).fit(p[ca]).decide(p)
    if share >= 1.0:
        return inst
    tr = Policy(b_s * (1 - share), b_d * (1 - share)).fit(risk_trust[ca]).decide(risk_trust)
    return np.maximum(inst, tr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--step-budget", type=float, default=0.02)
    ap.add_argument("--deny-budget", type=float, default=0.002)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    df = add_deviation(pd.read_pickle(a.cache))
    users, y = df["user"].values, df["label"].values
    meta = df[["user", "day"]].reset_index(drop=True)
    cols = [c for c in df.columns if c.startswith(("r_", "z_"))] + ["weekend"]
    tr, ca, te, _ = split_days(df)
    pre = tr | ca
    ins_pre, ins_te = insider_table(meta, y, pre), insider_table(meta, y, te)
    X = df[cols].values.astype(np.float32)
    X = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)
    log = {"pre_test_insiders": int(len(ins_pre)), "test_insiders": int(len(ins_te)),
           "pre_test_malicious_days": int(y[pre].sum()), "selection": [], "test": []}
    rows = []

    for seed in range(a.seeds):
        enc = {}
        for M in (IForest(seed), DenseAE(seed), TemporalAE(seed)):
            M.fit(X[tr], users=users[tr])
            s = M.score(X, users=users)
            enc[M.name] = ecdf_calibrate(s[tr], s)
        # ---- selection on pre-test data only ----
        cands = []
        for (ename, members), lam, w, p0, share in itertools.product(ENCODER_SETS.items(), LAMS, WS, P0S, SHARES):
            if share >= 1.0 and (lam, w, p0) != (LAMS[0], WS[0], P0S[0]):
                continue  # trust parameters are irrelevant when the trust channel is off
            p = np.mean([enc[m] for m in members], 0)
            rt = 1 - beta_trust(p, users, TrustParams(lam, w, p0))[0] if share < 1 else p
            act = hybrid_actions(p, rt, ca, share, a.step_budget, a.deny_budget)
            m = response_metrics(act, meta, ins_pre, pre)
            cands.append({"enc": ename, "lam": lam, "w": w, "p0": p0, "share": share,
                          "pre_detect": m["detect_rate"], "pre_friction": m["benign_friction_per_1k"]})
        sel = sorted(cands, key=lambda c: (-c["pre_detect"], c["pre_friction"]))[0]
        best_static = sorted([c for c in cands if c["share"] >= 1.0], key=lambda c: (-c["pre_detect"], c["pre_friction"]))[0]
        log["selection"].append({"seed": seed, "selected": sel, "best_static_on_pretest": best_static})
        pd.DataFrame(cands).to_csv(os.path.join(a.out, f"selection_seed{seed}.csv"), index=False)

        def run(name, c):
            p = np.mean([enc[m] for m in ENCODER_SETS[c["enc"]]], 0)
            rt = 1 - beta_trust(p, users, TrustParams(c["lam"], c["w"], c["p0"]))[0] if c["share"] < 1 else p
            act = hybrid_actions(p, rt, ca, c["share"], a.step_budget, a.deny_budget)
            m = response_metrics(act, meta, ins_te, te)
            score = p if c["share"] >= 1 else np.maximum(p, rt)
            m.update(method=name, seed=seed, roc_auc=roc_auc_score(y[te], score[te]),
                     pr_auc=average_precision_score(y[te], score[te]), config=json.dumps(c))
            rows.append(m)

        run("CTRA-v2 (selected on pre-test)", sel)
        run("Best static encoder (selected on pre-test)", best_static)
        for e in ENCODER_SETS:  # fixed reference points, not selected
            run(f"Static-{e}", {"enc": e, "lam": 0, "w": 0, "p0": 0, "share": 1.0})
        rng = np.random.default_rng(seed)
        r = rng.random(len(y))
        act = Policy(a.step_budget, a.deny_budget).fit(r[ca]).decide(r)
        m = response_metrics(act, meta, ins_te, te)
        m.update(method="Random score (chance)", seed=seed, roc_auc=roc_auc_score(y[te], r[te]),
                 pr_auc=average_precision_score(y[te], r[te]), config="")
        rows.append(m)
        print("seed", seed, "selected", sel)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "v2_results_per_seed.csv"), index=False)
    metrics = ["roc_auc", "pr_auc", "detect_rate", "deny_detect_rate", "median_delay_days",
               "benign_friction_per_1k", "benign_deny_per_1k", "benign_users_challenged"]
    order = list(dict.fromkeys(res["method"]))
    summ = res.groupby("method")[metrics].agg(["mean", "std"]).reindex(order)
    summ.to_csv(os.path.join(a.out, "v2_results_summary.csv"))
    md = "| Method | " + " | ".join(metrics) + " |\n|" + "---|" * (len(metrics) + 1) + "\n"
    for k, r in summ.iterrows():
        md += f"| {k} | " + " | ".join(f"{r[(x, 'mean')]:.3f} ± {r[(x, 'std')]:.3f}" for x in metrics) + " |\n"
    open(os.path.join(a.out, "v2_results_summary.md"), "w").write(md)
    # per-scenario coverage for the selected method and the strongest static baseline (seed 0)
    log["runtime_seconds"] = time.time() - t0
    json.dump(log, open(os.path.join(a.out, "v2_results.json"), "w"), indent=1, default=str)
    print(md)


if __name__ == "__main__":
    main()
