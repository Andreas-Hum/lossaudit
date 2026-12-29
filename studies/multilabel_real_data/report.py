"""Tables of the README.  Reads runs/score.json and the 40 run files; scores nothing and writes nothing.

    python3 report.py > report.txt
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ("A", "B", "B2", "C", "D")
NAMES = {"goemotions": "GoEmotions", "chest": "ChestMNIST"}

score = json.load(open(os.path.join(HERE, "runs", "score.json")))
reg = json.load(open(os.path.join(HERE, "prereg.json")))
runs = {}
for path in sorted(glob.glob(os.path.join(HERE, "runs", "*_test.json"))):
    run = json.load(open(path))
    runs[(run["data"], run["arm"], run["seed"])] = run


def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else float("nan")


print("verdict:", score["verdict"])
for p, v in score["predictions"].items():
    print(f"{p}: {v['hold']} of {v['parts']} parts hold")

print("\n## Parts of the predictions, every seed\n")
for data in reg["seeds"]:
    seeds = reg["seeds"][data]
    print(f"**{NAMES[data]}** (seeds {', '.join(map(str, seeds))})\n")
    print("| prediction | part | bound | " + " | ".join(f"seed {s}" for s in seeds) + " | holds |")
    print("|---|---|---|" + "---|" * len(seeds) + "---|")
    first = score["per_seed"][f"{data}_s{seeds[0]}"]["parts"]
    for p in ("P1", "P2", "P3", "P4", "P5"):
        for i, part in enumerate(first[p]):
            vals = [score["per_seed"][f"{data}_s{s}"]["parts"][p][i] for s in seeds]
            ok = all(v["holds"] for v in vals)
            print(f"| {p} | {part['what']} | {part['bound']:.2f} | "
                  + " | ".join(f"{v['value']:.4f}" for v in vals) + f" | {'yes' if ok else 'NO'} |")
    print()

print("## Groups of labels, mean over seeds (reported, not scored)\n")
for data in reg["seeds"]:
    seeds = reg["seeds"][data]
    labels = runs[(data, "A", seeds[0])]["labels"]
    print(f"**{NAMES[data]}**\n")
    print("| group | labels (scored) | quantity | " + " | ".join(f"arm {a}" for a in ARMS) + " |")
    print("|---|---|---|" + "---|" * len(ARMS))
    for grp in ("H", "M", "L"):
        names = [row["label"] for row in labels if row["group"] == grp]
        scored = [row["label"] for row in labels if row["group"] == grp and "auc" in row]
        for qname in ("PPR", "BA", "AUC"):
            cells = []
            for arm in ARMS:
                per_seed = []
                for s in seeds:
                    rows = {row["label"]: row for row in runs[(data, arm, s)]["labels"]}
                    if qname == "PPR":
                        per_seed.append(mean(rows[k]["pred_pos"] / rows[k]["n"] for k in names))
                    elif qname == "BA":
                        per_seed.append(mean(0.5 * (rows[k]["tp"] / rows[k]["pos"]
                                                    + (rows[k]["n"] - rows[k]["pos"] - (rows[k]["pred_pos"] - rows[k]["tp"]))
                                                    / (rows[k]["n"] - rows[k]["pos"])) for k in scored))
                    else:
                        per_seed.append(mean(rows[k]["auc"] for k in scored))
                cells.append(f"{mean(per_seed):.3f}")
            print(f"| {grp} | {len(names)} ({len(scored)}) | {qname} | " + " | ".join(cells) + " |")
    print()

print("## All scored labels, mean over seeds (reported, not scored)\n")
print("| data | quantity | " + " | ".join(f"arm {a}" for a in ARMS) + " |")
print("|---|---|" + "---|" * len(ARMS))
for data in reg["seeds"]:
    seeds = reg["seeds"][data]
    for key, qname in (("auc_all", "mean AUC"), ("f1_all", "mean F1 at the threshold 0.5")):
        cells = []
        for arm in ARMS:
            vals = [score["per_seed"][f"{data}_s{s}"]["quantities"][f"{key}_{arm}"] for s in seeds]
            cells.append(f"{mean(vals):.3f} ({min(vals):.3f} to {max(vals):.3f})")
        print(f"| {NAMES[data]} | {qname} | " + " | ".join(cells) + " |")

print("\n## Every label, mean over seeds (reported, not scored)\n")
for data in reg["seeds"]:
    seeds = reg["seeds"][data]
    labels = sorted(runs[(data, "A", seeds[0])]["labels"], key=lambda row: -row["pos_weight"])
    print(f"**{NAMES[data]}**: share of test inputs predicted present (PPR) and balanced accuracy (BA)\n")
    print("| label | r | group | test positives | PPR A | PPR B | PPR B2 | PPR C | PPR D | BA A | BA B | BA B2 | BA C | BA D |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row0 in labels:
        k = row0["label"]
        ppr, ba = [], []
        for arm in ARMS:
            pv, bv = [], []
            for s in seeds:
                row = {r["label"]: r for r in runs[(data, arm, s)]["labels"]}[k]
                pv.append(row["pred_pos"] / row["n"])
                if "auc" in row:
                    bv.append(0.5 * (row["tp"] / row["pos"]
                                     + (row["n"] - row["pos"] - (row["pred_pos"] - row["tp"])) / (row["n"] - row["pos"])))
            ppr.append(f"{mean(pv):.3f}")
            ba.append(f"{mean(bv):.3f}" if bv else "n/a")
        print(f"| {k} | {row0['pos_weight']:.1f} | {row0['group']} | {row0['pos']} | " + " | ".join(ppr) + " | " + " | ".join(ba) + " |")
    print()

secs = [run["seconds"] for run in runs.values()]
print(f"runs: {len(runs)}; training time {sum(secs) / 3600:.2f} hours of one CPU thread in total")
