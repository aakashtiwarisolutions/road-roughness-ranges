import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

CONTROLS = ["IRI_NOW", "AGE", "LOG_ESAL", "RIGID", "IS_REHAB", "URBAN", "GAP_YEARS"]


def section_means(p):
    return p.groupby(["SECTION_ID", "CLIMATE"])["GROWTH_PER_YEAR"].mean().reset_index()


def boot_diff(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return np.percentile(d, [2.5, 97.5]).tolist()


def controlled(p, n=1000, seed=0):
    p = p.copy()
    p["FREEZE"] = (p["CLIMATE"] == "freeze").astype(int)
    cols = ["FREEZE"] + CONTROLS
    coef = LinearRegression().fit(p[cols], p["GROWTH_PER_YEAR"]).coef_[0]
    rng = np.random.default_rng(seed)
    secs = p["SECTION_ID"].unique()
    by = {s: g for s, g in p.groupby("SECTION_ID")}
    bs = []
    for _ in range(n):
        q = pd.concat([by[s] for s in rng.choice(secs, len(secs))])
        bs.append(LinearRegression().fit(q[cols], q["GROWTH_PER_YEAR"]).coef_[0])
    return float(coef), np.percentile(bs, [2.5, 97.5]).tolist()


if __name__ == "__main__":
    p = pd.read_csv(sys.argv[1])
    sm = section_means(p)
    fr = sm[sm.CLIMATE == "freeze"]["GROWTH_PER_YEAR"].values
    nf = sm[sm.CLIMATE == "no freeze"]["GROWTH_PER_YEAR"].values
    p["FT_GROUP"] = pd.qcut(p["FREEZE_THAW"], 3, labels=["fewest", "middle", "most"])
    ft = p.groupby(["SECTION_ID", "FT_GROUP"], observed=True)["GROWTH_PER_YEAR"].mean().reset_index()
    coef, ci = controlled(p)
    out = {
        "sections_freeze": int(len(fr)), "sections_no_freeze": int(len(nf)),
        "mean_growth_freeze": float(fr.mean()), "mean_growth_no_freeze": float(nf.mean()),
        "median_growth_freeze": float(np.median(fr)), "median_growth_no_freeze": float(np.median(nf)),
        "diff_ci": boot_diff(fr, nf),
        "controlled_freeze_effect": coef, "controlled_ci": ci,
        "freeze_thaw_groups": {str(k): [float(g.GROWTH_PER_YEAR.mean()), float(g.GROWTH_PER_YEAR.median()), int(len(g))]
                               for k, g in ft.groupby("FT_GROUP", observed=True)},
        "freeze_thaw_cut_points": [float(x) for x in pd.qcut(p["FREEZE_THAW"], 3, retbins=True)[1]],
    }
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print(json.dumps(out, indent=1))
