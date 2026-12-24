"""Apply results/v5/metrics/reference_correction.json to a loaded confirm_summary dict. Raw files stay untouched."""
import json


def corrected(d, path="results/v5/metrics/reference_correction.json"):
    add = json.load(open(path))["add_mha"]
    for g in d["geometries"]:
        s = add.get(f"{g['mol']} {g['r']:g}")
        if s:
            for budgets in g["m"].values():
                for v in budgets.values():
                    v[0], v[1], v[2] = round(v[0] + s, 4), round(v[1] + s, 4), round(v[2] + s, 4)
    return d
