"""Scoring for L-218.

    python3 score.py pilot        prints the pilot quantities, the stop rules and the bounds that pilot_rule.md gives
    python3 score.py registered   scores runs/ against prereg.json once and writes runs/score.json

The registered mode refuses to run if runs/score.json exists, and checks hashes.txt first.
"""
import glob
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BAND = 30.0 / 19.0
ARMS = ("A", "B", "B2", "C", "D")


def verify_hashes():
    for line in open(os.path.join(HERE, "hashes.txt")):
        want, rel = line.split()
        got = hashlib.sha256(open(os.path.join(HERE, rel), "rb").read()).hexdigest()
        if got != want:
            raise SystemExit(f"{rel} does not match hashes.txt")


def load(folder, split):
    runs = {}
    for path in sorted(glob.glob(os.path.join(HERE, folder, f"*_{split}.json"))):
        run = json.load(open(path))
        runs[(run["data"], run["arm"], run["seed"])] = run
    return runs


def per_label(run):
    out = {}
    for row in run["labels"]:
        n, pos, pred, tp = row["n"], row["pos"], row["pred_pos"], row["tp"]
        q = {"r": row["pos_weight"], "ppr": pred / n, "pos": pos}
        if "auc" in row:
            q["ba"] = 0.5 * (tp / pos + (n - pos - (pred - tp)) / (n - pos))
            q["auc"] = row["auc"]
            q["f1"] = 2 * tp / (pred + pos)
        out[row["label"]] = q
    return out


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def quantities(runs, data, seed):
    """The numbers that the five predictions are about, for one data set and one seed."""
    lab = {arm: per_label(runs[(data, arm, seed)]) for arm in ARMS}
    names = list(lab["A"])
    r = {k: lab["A"][k]["r"] for k in names}
    H = [k for k in names if r[k] >= 19 * BAND]
    X = [k for k in H if r[k] <= 99 / BAND]
    H2 = [k for k in names if r[k] >= 99 * BAND]
    scored = [k for k in names if "auc" in lab["A"][k]]
    Hs, Xs = [k for k in H if k in scored], [k for k in X if k in scored]
    q = {"n_H": len(H), "n_H_scored": len(Hs), "n_X": len(X), "n_X_scored": len(Xs), "n_H2": len(H2)}
    for arm in ARMS:
        q[f"ppr_H_{arm}"] = mean(lab[arm][k]["ppr"] for k in H)
        q[f"ba_H_{arm}"] = mean(lab[arm][k]["ba"] for k in Hs)
        q[f"auc_H_{arm}"] = mean(lab[arm][k]["auc"] for k in Hs)
        q[f"auc_all_{arm}"] = mean(lab[arm][k]["auc"] for k in scored)
        q[f"f1_all_{arm}"] = mean(lab[arm][k]["f1"] for k in scored)
    q["min_ppr_H_B"] = min(lab["B"][k]["ppr"] for k in H)
    q["min_ppr_H2_B2"] = min(lab["B2"][k]["ppr"] for k in H2) if H2 else float("nan")
    q["ppr_X_B"] = mean(lab["B"][k]["ppr"] for k in X)
    q["ppr_X_B2"] = mean(lab["B2"][k]["ppr"] for k in X)
    q["ba_X_B2"] = mean(lab["B2"][k]["ba"] for k in Xs)
    return q


def predictions(q, t):
    """Each prediction as a list of (description, value, bound, holds).  t holds the registered bounds."""
    out = {
        "P1": [("smallest PPR of an H label under B >=", q["min_ppr_H_B"], t["p1"], q["min_ppr_H_B"] >= t["p1"]),
               ("BA_H(B) <=", q["ba_H_B"], 0.5 + t["b1"], q["ba_H_B"] <= 0.5 + t["b1"])],
        "P2": [("PPR_H(A) <=", q["ppr_H_A"], t["a2"], q["ppr_H_A"] <= t["a2"]),
               ("PPR_H(D) <=", q["ppr_H_D"], t["d2"], q["ppr_H_D"] <= t["d2"]),
               ("BA_H(A) >=", q["ba_H_A"], 0.5 + t["b2"], q["ba_H_A"] >= 0.5 + t["b2"])],
        "P3": [("|PPR_H(C) - PPR_H(A)| <=", abs(q["ppr_H_C"] - q["ppr_H_A"]), t["c3"],
                abs(q["ppr_H_C"] - q["ppr_H_A"]) <= t["c3"]),
               ("BA_H(C) - BA_H(A) >=", q["ba_H_C"] - q["ba_H_A"], -t["b3"], q["ba_H_C"] - q["ba_H_A"] >= -t["b3"])],
        "P4": [], "P5": []}
    if t.get("u4") is not None:
        for arm in ("B", "C"):
            d = abs(q[f"auc_H_{arm}"] - q["auc_H_A"])
            out["P4"].append((f"|AUC_H({arm}) - AUC_H(A)| <=", d, t["u4"], d <= t["u4"]))
    if t.get("p5") is not None:
        out["P5"].append(("smallest PPR of an H2 label under B2 >=", q["min_ppr_H2_B2"], t["p5"],
                          q["min_ppr_H2_B2"] >= t["p5"]))
    if t.get("g5") is not None:
        gap = q["ppr_X_B"] - q["ppr_X_B2"]
        out["P5"].append(("PPR_X(B) - PPR_X(B2) >=", gap, t["g5"], gap >= t["g5"]))
        out["P5"].append(("BA_X(B2) >=", q["ba_X_B2"], 0.5 + t["b5"], q["ba_X_B2"] >= 0.5 + t["b5"]))
    return out


def away(value, direction):
    """Rounds to two decimals, away from the pilot values: down for a lower bound, up for an upper bound."""
    return math.floor(value * 100 + 1e-9) / 100 if direction < 0 else math.ceil(value * 100 - 1e-9) / 100


def lower(a, b, floor_margin):
    return away(min(a, b) - max(3 * abs(a - b), floor_margin), -1)


def upper(a, b, floor_margin):
    return away(max(a, b) + max(3 * abs(a - b), floor_margin), +1)


def pilot():
    runs = load("pilot", "val")
    bounds = {}
    for data, s1_bound in (("goemotions", 0.75), ("chest", 0.65)):
        qs = [quantities(runs, data, seed) for seed in (100, 101)]
        print(f"\n== {data}: seeds 100 and 101, validation split ==")
        for key in qs[0]:
            print(f"  {key:16s} {qs[0][key]:9.4f} {qs[1][key]:9.4f}")
        s1 = all(q["auc_all_A"] >= s1_bound for q in qs)
        s2 = all(q["ppr_H_B"] >= 0.90 and q["min_ppr_H_B"] >= 0.75 for q in qs)
        s3 = all(abs(q["ppr_H_C"] - q["ppr_H_A"]) <= 0.20 for q in qs)
        print(f"  S1 {'holds' if s1 else 'FAILS'}   S2 {'holds' if s2 else 'FAILS'}   S3 {'holds' if s3 else 'FAILS'}")
        a, b = qs
        t = {"p1": max(0.75, lower(a["min_ppr_H_B"], b["min_ppr_H_B"], 0.05)),
             "b1": min(0.05, upper(a["ba_H_B"], b["ba_H_B"], 0.05) - 0.5),
             "a2": upper(a["ppr_H_A"], b["ppr_H_A"], 0.05),
             "d2": upper(a["ppr_H_D"], b["ppr_H_D"], 0.05),
             "b2": lower(a["ba_H_A"], b["ba_H_A"], 0.05) - 0.5,
             "c3": upper(abs(a["ppr_H_C"] - a["ppr_H_A"]), abs(b["ppr_H_C"] - b["ppr_H_A"]), 0.05),
             "b3": -lower(a["ba_H_C"] - a["ba_H_A"], b["ba_H_C"] - b["ba_H_A"], 0.05),
             "u4": max(upper(abs(a[f"auc_H_{arm}"] - a["auc_H_A"]), abs(b[f"auc_H_{arm}"] - b["auc_H_A"]), 0.01)
                       for arm in ("B", "C")),
             "p5": None, "g5": None, "b5": None}
        if a["n_H2"]:
            t["p5"] = max(0.75, lower(a["min_ppr_H2_B2"], b["min_ppr_H2_B2"], 0.05))
        gaps = [q["ppr_X_B"] - q["ppr_X_B2"] for q in qs]
        if min(gaps) >= 0.10 and min(q["ba_X_B2"] for q in qs) >= 0.55:
            t["g5"] = lower(gaps[0], gaps[1], 0.05)
            t["b5"] = lower(a["ba_X_B2"], b["ba_X_B2"], 0.05) - 0.5
        bounds[data] = {k: (None if v is None else round(v, 2)) for k, v in t.items()}
        print("  bounds by the rule:", json.dumps(bounds[data]))
        for seed, q in zip((100, 101), qs):
            res = predictions(q, bounds[data])
            print(f"  seed {seed}:", {k: all(p[3] for p in v) for k, v in res.items()})
    return bounds


def registered():
    out_path = os.path.join(HERE, "runs", "score.json")
    if os.path.exists(out_path):
        raise SystemExit("runs/score.json exists: the test has been scored")
    verify_hashes()
    reg = json.load(open(os.path.join(HERE, "prereg.json")))
    runs = load("runs", "test")
    missing = [(d, a, s) for d in reg["seeds"] for s in reg["seeds"][d] for a in ARMS if (d, a, s) not in runs]
    if missing:
        raise SystemExit(f"runs missing: {missing}")
    score = {"per_seed": {}, "predictions": {}}
    for data in reg["seeds"]:
        for seed in reg["seeds"][data]:
            q = quantities(runs, data, seed)
            res = predictions(q, reg["bounds"][data])
            score["per_seed"][f"{data}_s{seed}"] = {
                "quantities": q,
                "parts": {k: [{"what": w, "value": v, "bound": b, "holds": bool(h)} for w, v, b, h in parts]
                          for k, parts in res.items()}}
    for p in ("P1", "P2", "P3", "P4", "P5"):
        parts = [part for rec in score["per_seed"].values() for part in rec["parts"][p]]
        score["predictions"][p] = {"parts": len(parts), "hold": sum(part["holds"] for part in parts),
                                   "holds": bool(parts) and all(part["holds"] for part in parts)}
    n_hold = sum(v["holds"] for v in score["predictions"].values())
    score["verdict"] = "SUPPORTED" if n_hold == 5 else f"NOT SUPPORTED ({n_hold} of 5)"
    with open(out_path, "w") as f:
        json.dump(score, f, indent=1)
    for p, v in score["predictions"].items():
        print(p, f"{v['hold']} of {v['parts']} parts hold:", "holds" if v["holds"] else "FAILS")
    print("verdict:", score["verdict"])


if __name__ == "__main__":
    pilot() if sys.argv[1] == "pilot" else registered()
