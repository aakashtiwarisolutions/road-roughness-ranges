import sys
import numpy as np
import pandas as pd

FEATURES = ["IRI_NOW", "GAP_YEARS", "AGE", "TEMP_AVG", "FREEZE_INDEX", "FREEZE_THAW",
            "LOG_ESAL", "LOG_AADTT", "SHARE_CLASS9", "RIGID", "IS_REHAB", "URBAN"]
FREEZE_LIMIT = 83.3


def build_pairs(path, max_gap=5):
    d = pd.read_csv(path, dtype={"SHRP_ID": str})
    d = d.sort_values(["SECTION_ID", "CONSTRUCTION_NO", "YEAR"])
    d["RIGID"] = (d["PAVEMENT_TYPE"] == "Rigid").astype(int)
    rows = []
    for (sec, cn), g in d.groupby(["SECTION_ID", "CONSTRUCTION_NO"]):
        g = g.reset_index(drop=True)
        for i in range(len(g) - 1):
            a, b = g.iloc[i], g.iloc[i + 1]
            gap = int(b["YEAR"] - a["YEAR"])
            if gap < 1 or gap > max_gap:
                continue
            rows.append({
                "SECTION_ID": sec, "CONSTRUCTION_NO": cn, "STATE": a["STATE_CODE_EXP"], "YEAR": int(a["YEAR"]),
                "IRI_NOW": a["IRI_AVG"], "IRI_NEXT": b["IRI_AVG"], "GAP_YEARS": gap, "AGE": a["AGE_SINCE_CN"],
                "TEMP_AVG": a["TEMP_AVG"], "FREEZE_INDEX": a["FREEZE_INDEX"], "FREEZE_THAW": a["FREEZE_THAW"],
                "LOG_ESAL": a["LOG_ESAL"], "LOG_AADTT": a["LOG_AADTT"], "SHARE_CLASS9": a["SHARE_CLASS9"],
                "RIGID": a["RIGID"], "IS_REHAB": a["IS_REHAB"], "URBAN": a["URBAN"],
            })
    p = pd.DataFrame(rows)
    p["CLIMATE"] = np.where(p["FREEZE_INDEX"] > FREEZE_LIMIT, "freeze", "no freeze")
    p["GROWTH_PER_YEAR"] = (p["IRI_NEXT"] - p["IRI_NOW"]) / p["GAP_YEARS"]
    return p


if __name__ == "__main__":
    p = build_pairs(sys.argv[1])
    p.to_csv(sys.argv[2], index=False)
    print(len(p), p["SECTION_ID"].nunique(), p["CLIMATE"].value_counts().to_dict())
