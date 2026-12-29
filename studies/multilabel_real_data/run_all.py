"""Runs a list of (data, arm, seed) jobs of train.py, four at a time, one thread each.

    python3 run_all.py DATA pilot      seeds 100 and 101, validation split, into pilot/
    python3 run_all.py DATA registered seeds of prereg.json, test split, into runs/
A job whose result file exists is skipped, so an interrupted batch can be started again with the same command.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ("A", "B", "B2", "C", "D")


def job(root, data, arm, seed, split, out):
    name = f"{data}_{arm}_s{seed}_{split}"
    if os.path.exists(os.path.join(out, name + ".json")):
        return name, "kept"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with open(os.path.join(out, name + ".log"), "a") as log:
        code = subprocess.call([sys.executable, "-u", "-B", os.path.join(HERE, "train.py"), "--root", root,
                                "--data", data, "--arm", arm, "--seed", str(seed), "--split", split, "--out", out],
                               stdout=log, stderr=subprocess.STDOUT, env=env, cwd=HERE)
    return name, "done" if code == 0 else f"FAILED ({code})"


def main():
    root, mode = sys.argv[1], sys.argv[2]
    if mode == "pilot":
        seeds = {"goemotions": [100, 101], "chest": [100, 101]}
        split, out = "val", os.path.join(HERE, "pilot")
    else:
        from score import verify_hashes
        verify_hashes()                                    # the registered files are the ones that were hashed
        seeds = json.load(open(os.path.join(HERE, "prereg.json")))["seeds"]
        split, out = "test", os.path.join(HERE, "runs")
    os.makedirs(out, exist_ok=True)
    jobs = [(root, data, arm, seed, split, out) for data in ("chest", "goemotions") for seed in seeds[data]
            for arm in ARMS]
    with ThreadPoolExecutor(4) as pool:
        for name, state in pool.map(lambda j: job(*j), jobs):
            print(name, state, flush=True)


if __name__ == "__main__":
    main()
