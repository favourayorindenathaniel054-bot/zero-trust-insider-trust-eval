"""End-to-end experiment for the Continuous Trust and Risk Assessment (CTRA)
framework on the CMU CERT insider threat datasets.

Usage
    python run_experiments.py --root DATA/r4.2 --answers DATA/answers \
        --release r4.2 --out results_r4.2 --seeds 5
"""
from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, precision_recall_curve

from ctrust.features import add_deviation, build
from ctrust.models import DenseAE, IForest, TemporalAE, ecdf_calibrate
from ctrust.trust import ALLOW, DENY, STEP_UP, Policy, TrustParams, beta_trust, ewma_risk

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
GRACE = 7  # days after the last malicious event within which a response still counts


def split_days(df, warmup=30, train_frac=0.35, cal_frac=0.10):
    days = np.sort(df["day"].unique())
    days = days[warmup:]
    n = len(days)
    t1 = days[int(n * train_frac)]
    t2 = days[int(n * (train_frac + cal_frac))]
    tr = (df["day"] >= days[0]) & (df["day"] < t1)
    ca = (df["day"] >= t1) & (df["day"] < t2)
    te = df["day"] >= t2
    return tr.values, ca.values, te.values, (pd.Timestamp(days[0]), pd.Timestamp(t1), pd.Timestamp(t2), pd.Timestamp(days[-1]))


def insider_table(meta, label, mask):
    """Insiders whose malicious activity is (at least partly) inside `mask`."""
    m = meta[mask & (label == 1)]
    if m.empty:
        return pd.DataFrame(columns=["user", "first", "last"])
    return m.groupby("user")["day"].agg(first="min", last="max").reset_index()


def response_metrics(actions, meta, ins, mask):
    """Detection rate, deny rate and median delay over insiders; friction over
    benign user-days, all restricted to rows in `mask`."""
    a = actions[mask]
    sub = meta[mask].assign(a=a)
    benign_users = set(sub["user"]) - set(ins["user"])
    ben = sub[sub["user"].isin(benign_users)]
    hit, deny_hit, delays = 0, 0, []
    for _, r in ins.iterrows():
        s = sub[(sub["user"] == r["user"]) & (sub["day"] >= r["first"]) &
                (sub["day"] <= r["last"] + pd.Timedelta(days=GRACE))]
        acted = s[s["a"] != ALLOW]
        if len(acted):
            hit += 1
            delays.append((acted["day"].iloc[0] - r["first"]).days)
        if (s["a"] == DENY).any():
            deny_hit += 1
    n = max(len(ins), 1)
    return {
        "detect_rate": hit / n,
        "deny_detect_rate": deny_hit / n,
        "median_delay_days": float(np.median(delays)) if delays else float("nan"),
        "benign_friction_per_1k": 1000 * (ben["a"] != ALLOW).mean(),
        "benign_deny_per_1k": 1000 * (ben["a"] == DENY).mean(),
        "benign_users_challenged": float((ben.groupby("user")["a"].max() > ALLOW).mean()),
        "n_insiders": int(len(ins)),
    }


def risks_from(p, users, prm):
    T, U = beta_trust(p, users, prm)
    return 1 - T, U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--release", default="r4.2")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--no-http", action="store_true")
    ap.add_argument("--step-budget", type=float, default=0.02)
    ap.add_argument("--deny-budget", type=float, default=0.002)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = {"args": vars(args)}

    t0 = time.time()
    raw = build(args.root, args.answers, args.release, use_http=not args.no_http,
                cache=os.path.join(args.out, f"features_{args.release}.pkl"))
    log["feature_seconds"] = time.time() - t0
    df = add_deviation(raw)
    users = df["user"].values
    meta = df[["user", "day"]].reset_index(drop=True)
    y = df["label"].values
    cols_all = [c for c in df.columns if c.startswith(("r_", "z_"))] + ["weekend"]
    cols_raw = [c for c in df.columns if c.startswith("r_")] + ["weekend"]
    tr, ca, te, bounds = split_days(df)
    log["split"] = {k: str(v.date()) for k, v in zip(["train_start", "cal_start", "test_start", "end"], bounds)}
    ins_te = insider_table(meta, y, te)
    log["data"] = {"user_days": int(len(df)), "users": int(df["user"].nunique()),
                   "malicious_user_days": int(y.sum()), "test_user_days": int(te.sum()),
                   "test_malicious_user_days": int(y[te].sum()), "test_insiders": int(len(ins_te)),
                   "train_malicious_user_days": int(y[tr].sum()), "n_features": len(cols_all)}
    print(json.dumps(log["data"], indent=1))

    def matrix(cols):
        X = df[cols].values.astype(np.float32)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        return (X - mu) / sd

    X_all, X_raw = matrix(cols_all), matrix(cols_raw)
    prm = TrustParams()
    rows, curves, keep = [], {}, {}

    def evaluate(name, risk, seed):
        pol = Policy(args.step_budget, args.deny_budget).fit(risk[ca])
        act = pol.decide(risk)
        m = response_metrics(act, meta, ins_te, te)
        m.update(method=name, seed=seed, roc_auc=roc_auc_score(y[te], risk[te]),
                 pr_auc=average_precision_score(y[te], risk[te]))
        rows.append(m)
        return risk

    for seed in range(args.seeds):
        print(f"seed {seed}")
        enc = {}
        lat = {}
        for M in (IForest(seed), DenseAE(seed), TemporalAE(seed)):
            M.fit(X_all[tr], users=users[tr])
            t1 = time.time()
            s = M.score(X_all, users=users)
            lat[M.name] = 1e3 * (time.time() - t1) / len(X_all)
            enc[M.name] = (M, ecdf_calibrate(s[tr], s))
        p_ens = (enc["IForest"][1] + enc["TemporalAE"][1]) / 2
        for k, (_, p) in enc.items():
            evaluate(f"Static-{k}", p, seed)
        evaluate("Static-Ensemble", p_ens, seed)
        evaluate("EWMA-Ensemble", ewma_risk(p_ens, users, prm.lam), seed)
        r_ctra, u_ctra = risks_from(p_ens, users, prm)
        evaluate("CTRA (proposed)", r_ctra, seed)
        # ablations
        evaluate("CTRA w/o asymmetry (w=1)", risks_from(p_ens, users, TrustParams(prm.lam, 1.0, prm.p0))[0], seed)
        evaluate("CTRA w/o decay (lam=1)", risks_from(p_ens, users, TrustParams(1.0, prm.w, prm.p0))[0], seed)
        evaluate("CTRA w/o tolerance (p0=0)", risks_from(p_ens, users, TrustParams(prm.lam, prm.w, 0.0))[0], seed)
        evaluate("CTRA IForest only", risks_from(enc["IForest"][1], users, prm)[0], seed)
        evaluate("CTRA TemporalAE only", risks_from(enc["TemporalAE"][1], users, prm)[0], seed)
        iF2, ta2 = IForest(seed).fit(X_raw[tr]), TemporalAE(seed).fit(X_raw[tr], users=users[tr])
        p_raw = (ecdf_calibrate(iF2.score(X_raw[tr]), iF2.score(X_raw)) +
                 ecdf_calibrate(ta2.score(X_raw[tr], users=users[tr]), ta2.score(X_raw, users=users))) / 2
        evaluate("CTRA w/o per-user deviation features", risks_from(p_raw, users, prm)[0], seed)
        log.setdefault("latency_ms_per_user_day", []).append(lat)
        if seed == 0:
            keep = {"enc": enc, "p_ens": p_ens, "r_ctra": r_ctra, "u_ctra": u_ctra}

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "results_per_seed.csv"), index=False)
    metrics = ["roc_auc", "pr_auc", "detect_rate", "deny_detect_rate", "median_delay_days",
               "benign_friction_per_1k", "benign_deny_per_1k", "benign_users_challenged"]
    order = list(dict.fromkeys(res["method"]))
    summ = res.groupby("method")[metrics].agg(["mean", "std"]).reindex(order)
    summ.to_csv(os.path.join(args.out, "results_summary.csv"))
    with open(os.path.join(args.out, "results_summary.md"), "w") as fh:
        fh.write(_markdown(summ, metrics))
    print(_markdown(summ, metrics))

    # ---------------- friction-detection trade-off (seed 0) ----------------
    budgets = [0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]
    p_ens, r_ctra = keep["p_ens"], keep["r_ctra"]
    trade = {}
    for name, risk in [("Static-IForest", keep["enc"]["IForest"][1]),
                       ("Static-TemporalAE", keep["enc"]["TemporalAE"][1]),
                       ("Static-Ensemble", p_ens), ("EWMA-Ensemble", ewma_risk(p_ens, users, prm.lam)),
                       ("CTRA (proposed)", r_ctra)]:
        trade[name] = []
        for b in budgets:
            act = Policy(b, b / 10).fit(risk[ca]).decide(risk)
            m = response_metrics(act, meta, ins_te, te)
            trade[name].append((b, m["detect_rate"], m["benign_friction_per_1k"], m["median_delay_days"]))
    log["tradeoff"] = trade
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    for name, pts in trade.items():
        pts = np.array(pts, dtype=float)
        ls = "-" if "CTRA" in name else "--"
        ax[0].plot(pts[:, 2], pts[:, 1], ls, marker="o", ms=3, label=name)
        ax[1].plot(pts[:, 2], pts[:, 3], ls, marker="o", ms=3, label=name)
    ax[0].set_xlabel("Benign friction (challenges per 1,000 user-days)"); ax[0].set_ylabel("Insiders challenged or denied")
    ax[1].set_xlabel("Benign friction (challenges per 1,000 user-days)"); ax[1].set_ylabel("Median response delay (days)")
    ax[0].legend(frameon=False, fontsize=7)
    fig.savefig(os.path.join(args.out, "fig_tradeoff.png")); plt.close(fig)

    # ---------------- ROC / PR curves (seed 0) ----------------
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    for name, risk in [("Static-IForest", keep["enc"]["IForest"][1]), ("Static-DenseAE", keep["enc"]["DenseAE"][1]),
                       ("Static-TemporalAE", keep["enc"]["TemporalAE"][1]), ("CTRA (proposed)", r_ctra)]:
        f, t, _ = roc_curve(y[te], risk[te]); ax[0].plot(f, t, label=name)
        pr, rc, _ = precision_recall_curve(y[te], risk[te]); ax[1].plot(rc, pr, label=name)
    ax[0].plot([0, 1], [0, 1], ":", c="grey"); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_yscale("log"); ax[0].legend(frameon=False, fontsize=7)
    fig.savefig(os.path.join(args.out, "fig_roc_pr.png")); plt.close(fig)

    # ---------------- sensitivity of trust dynamics ----------------
    lams, ws = [0.7, 0.8, 0.9, 0.95, 1.0], [1, 2, 4, 8]
    grid_d, grid_p = np.zeros((len(lams), len(ws))), np.zeros((len(lams), len(ws)))
    for i, l in enumerate(lams):
        for j, w in enumerate(ws):
            r = risks_from(p_ens, users, TrustParams(l, w, prm.p0))[0]
            m = response_metrics(Policy(args.step_budget, args.deny_budget).fit(r[ca]).decide(r), meta, ins_te, te)
            grid_d[i, j], grid_p[i, j] = m["detect_rate"], average_precision_score(y[te], r[te])
    log["sensitivity"] = {"lam": lams, "w": ws, "detect_rate": grid_d.tolist(), "pr_auc": grid_p.tolist()}
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    for a, g, t in [(ax[0], grid_d, "Insider detection rate"), (ax[1], grid_p, "PR-AUC (user-day)")]:
        im = a.imshow(g, cmap="Blues", aspect="auto")
        a.set_xticks(range(len(ws)), ws); a.set_yticks(range(len(lams)), lams)
        a.set_xlabel("Asymmetry weight w"); a.set_ylabel("Forgetting factor λ"); a.set_title(t)
        for (i, j), v in np.ndenumerate(g):
            a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="k" if v < g.max() * 0.7 else "w")
    fig.savefig(os.path.join(args.out, "fig_sensitivity.png")); plt.close(fig)

    # ---------------- trust trajectories ----------------
    fig, ax = plt.subplots(figsize=(7, 2.6))
    cand = ins_te.assign(span=(ins_te["last"] - ins_te["first"]).dt.days).sort_values("span", ascending=False)
    pol = Policy(args.step_budget, args.deny_budget).fit(r_ctra[ca])
    shown = []
    for u in cand["user"].head(2).tolist() + [next(iter(set(meta["user"][te]) - set(ins_te["user"])))]:
        m = (meta["user"] == u).values & te
        ax.plot(meta["day"][m], 1 - r_ctra[m], lw=1, label=f"{u} ({'insider' if u in set(ins_te['user']) else 'benign'})")
        mal = m & (y == 1)
        ax.scatter(meta["day"][mal], 1 - r_ctra[mal], s=8, c="red", zorder=3)
        shown.append(u)
    ax.axhline(1 - pol.t_step, ls="--", c="orange", lw=0.8, label="step-up threshold")
    ax.axhline(1 - pol.t_deny, ls="--", c="red", lw=0.8, label="deny threshold")
    ax.set_ylabel("Trust T"); ax.legend(frameon=False, fontsize=7, ncol=3)
    fig.savefig(os.path.join(args.out, "fig_trust_trajectory.png")); plt.close(fig)

    # ---------------- explanations ----------------
    ta = keep["enc"]["TemporalAE"][0]
    fe = ta.feature_error(X_all, users)
    base = fe[tr].mean(0) + 1e-9
    act = pol.decide(r_ctra)
    flagged = te & (y == 1) & (act != ALLOW)
    ratio = fe[flagged] / base
    top = np.argsort(-ratio, 1)[:, :3]
    freq = pd.Series(np.array(cols_all)[top.ravel()]).value_counts()
    freq.to_csv(os.path.join(args.out, "explanations_top3_features.csv"))
    expl = {"tae_top_features_for_flagged_malicious_days": freq.head(15).to_dict()}
    try:
        import shap
        rng = np.random.default_rng(0)
        idx = np.r_[rng.choice(np.where(te & (y == 0))[0], 1500, replace=False), np.where(te & (y == 1))[0][:500]]
        sv = shap.TreeExplainer(keep["enc"]["IForest"][0].m).shap_values(X_all[idx])
        imp_mal = np.abs(sv[y[idx] == 1]).mean(0)
        imp_ben = np.abs(sv[y[idx] == 0]).mean(0)
        shp = pd.DataFrame({"feature": cols_all, "mean_abs_shap_malicious": imp_mal,
                            "mean_abs_shap_benign": imp_ben}).sort_values("mean_abs_shap_malicious", ascending=False)
        shp.to_csv(os.path.join(args.out, "shap_iforest.csv"), index=False)
        expl["iforest_shap_top"] = shp.head(15).to_dict("records")
        fig, ax = plt.subplots(figsize=(4, 3.2))
        h = shp.head(12)[::-1]
        ax.barh(h["feature"], h["mean_abs_shap_malicious"], label="malicious days")
        ax.barh(h["feature"], h["mean_abs_shap_benign"], alpha=0.6, label="benign days")
        ax.set_xlabel("Mean |SHAP| (Isolation Forest path length)"); ax.legend(frameon=False, fontsize=7)
        fig.savefig(os.path.join(args.out, "fig_shap.png")); plt.close(fig)
    except Exception as exc:  # explanation is reported but not required
        expl["shap_error"] = repr(exc)
    log["explanations"] = expl
    log["policy_thresholds_seed0"] = {"t_step": float(pol.t_step), "t_deny": float(pol.t_deny)}
    log["runtime_seconds"] = time.time() - t0
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(log, fh, indent=1, default=str)
    print("done in", round(log["runtime_seconds"]), "s")


def _markdown(summ, metrics):
    head = "| Method | " + " | ".join(metrics) + " |\n|" + "---|" * (len(metrics) + 1) + "\n"
    body = ""
    for m, r in summ.iterrows():
        body += f"| {m} | " + " | ".join(f"{r[(k, 'mean')]:.3f} ± {r[(k, 'std')]:.3f}" for k in metrics) + " |\n"
    return head + body


if __name__ == "__main__":
    main()
