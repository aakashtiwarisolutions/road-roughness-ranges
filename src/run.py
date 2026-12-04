import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from data import FEATURES

LEVELS = [0.8, 0.9]
FOLDS = 5


def conformal_q(res, level):
    n = len(res)
    k = min(int(np.ceil((n + 1) * level)), n)
    return np.sort(res)[k - 1]


def gb(seed):
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, min_samples_leaf=40, random_state=seed)


def condition(iri):
    return np.where(iri < 1.5, "good", np.where(iri <= 2.7, "fair", "poor"))


def run(p, seed=0):
    rng = np.random.default_rng(seed)
    X, y, groups = p[FEATURES].values, p["IRI_NEXT"].values, p["SECTION_ID"].values
    out = p[["SECTION_ID", "CLIMATE", "GAP_YEARS", "IRI_NOW", "IRI_NEXT", "AGE"]].copy()
    for c in ["pred_same", "pred_linear", "pred_gb"] + [f"{m}_{int(l*100)}_{s}" for m in ["plain", "group", "cond"] for l in LEVELS for s in ["lo", "hi"]]:
        out[c] = np.nan
    for tr, te in GroupKFold(FOLDS).split(X, y, groups):
        secs = np.unique(groups[tr])
        cal_secs = set(rng.choice(secs, size=len(secs) // 4, replace=False))
        cal = np.array([g in cal_secs for g in groups[tr]])
        fit_idx, cal_idx = tr[~cal], tr[cal]
        lin = LinearRegression().fit(X[tr], y[tr])
        model = gb(seed).fit(X[fit_idx], y[fit_idx])
        full = gb(seed).fit(X[tr], y[tr])
        out.iloc[te, out.columns.get_loc("pred_same")] = p["IRI_NOW"].values[te]
        out.iloc[te, out.columns.get_loc("pred_linear")] = lin.predict(X[te])
        out.iloc[te, out.columns.get_loc("pred_gb")] = full.predict(X[te])
        pred_te = model.predict(X[te])
        res = np.abs(y[cal_idx] - model.predict(X[cal_idx]))
        key_cal = (p["CLIMATE"].values[cal_idx] + "|" + (p["GAP_YEARS"].values[cal_idx] > 1).astype(str))
        key_te = (p["CLIMATE"].values[te] + "|" + (p["GAP_YEARS"].values[te] > 1).astype(str))
        ckey_cal = condition(p["IRI_NOW"].values[cal_idx]) + "|" + (p["GAP_YEARS"].values[cal_idx] > 1).astype(str)
        ckey_te = condition(p["IRI_NOW"].values[te]) + "|" + (p["GAP_YEARS"].values[te] > 1).astype(str)
        for level in LEVELS:
            q = conformal_q(res, level)
            tag = int(level * 100)
            out.iloc[te, out.columns.get_loc(f"plain_{tag}_lo")] = pred_te - q
            out.iloc[te, out.columns.get_loc(f"plain_{tag}_hi")] = pred_te + q
            qg = np.array([conformal_q(res[key_cal == k], level) for k in key_te])
            out.iloc[te, out.columns.get_loc(f"group_{tag}_lo")] = pred_te - qg
            out.iloc[te, out.columns.get_loc(f"group_{tag}_hi")] = pred_te + qg
            qc = np.array([conformal_q(res[ckey_cal == k], level) for k in ckey_te])
            out.iloc[te, out.columns.get_loc(f"cond_{tag}_lo")] = pred_te - qc
            out.iloc[te, out.columns.get_loc(f"cond_{tag}_hi")] = pred_te + qc
    return out


def summarize(o):
    s = {"n_pairs": int(len(o)), "n_sections": int(o["SECTION_ID"].nunique())}
    for m in ["same", "linear", "gb"]:
        e = o[f"pred_{m}"] - o["IRI_NEXT"]
        s[f"mae_{m}"] = float(e.abs().mean())
        s[f"rmse_{m}"] = float(np.sqrt((e ** 2).mean()))
    o = o.copy()
    o["long_gap"] = np.where(o["GAP_YEARS"] > 1, "2 to 5 years", "1 year")
    o["start"] = condition(o["IRI_NOW"])
    cov = {}
    for m in ["plain", "group", "cond"]:
        for l in LEVELS:
            tag = int(l * 100)
            inside = (o["IRI_NEXT"] >= o[f"{m}_{tag}_lo"]) & (o["IRI_NEXT"] <= o[f"{m}_{tag}_hi"])
            width = o[f"{m}_{tag}_hi"] - o[f"{m}_{tag}_lo"]
            o["_in"], o["_w"] = inside, width
            entry = {"all": [float(inside.mean()), float(width.mean())]}
            for col in ["CLIMATE", "long_gap", "start"]:
                for k, g in o.groupby(col):
                    entry[f"{col}={k}"] = [float(g["_in"].mean()), float(g["_w"].mean()), int(len(g))]
            lo_c, hi_c = condition(o[f"{m}_{tag}_lo"].clip(lower=0)), condition(o[f"{m}_{tag}_hi"])
            entry["one_condition_pct"] = float((lo_c == hi_c).mean())
            cov[f"{m}_{tag}"] = entry
    s["coverage"] = cov
    return s


if __name__ == "__main__":
    p = pd.read_csv(sys.argv[1])
    outs = []
    for seed in [0, 1, 2]:
        o = run(p, seed)
        o["seed"] = seed
        outs.append(o)
    allo = pd.concat(outs)
    allo.to_csv(sys.argv[2] + "/predictions.csv", index=False)
    per_seed = [summarize(o) for o in outs]
    json.dump({"per_seed": per_seed}, open(sys.argv[2] + "/prediction_summary.json", "w"), indent=1)
    s = per_seed[0]
    print({k: round(v, 4) for k, v in s.items() if k.startswith(("mae", "rmse"))})
    for k, v in s["coverage"].items():
        print(k, {kk: [round(x, 3) for x in vv[:2]] for kk, vv in v.items() if kk != "one_condition_pct"}, round(v["one_condition_pct"], 3))
