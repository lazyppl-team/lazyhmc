#!/usr/bin/env python3
"""Lightweight read-back + sanity evaluation of the smoke-test chains produced
by run_chains_test.sh.

This is a fast analogue of NPHMC-comparison/reproduce_*.py: for every method of every model
it loads each chain, pools the samples, and prints a one-line summary plus a
model-appropriate sanity metric (the same *kind* of quantity the real analysis
reports). It only needs the chain files themselves — no importance-sampling
ground truth, no numpyro.

It is NOT a statistical reproduction: with ~100 samples the numbers are noisy.
Its job is to confirm the run -> read -> evaluate pipeline works end to end.

Usage:
    python3 evaluate_test.py [--count 100] [--model all|walk|geometric|gmm|poly]
"""
import argparse
import glob
import json
import math
import os
import pickle
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# alg name stored in each file's metadata -> display name (cf. reproduce_*.py).
NICE = {
    "lazyHMCmod": "lazyHMC1",
    "lazyHMCOsc": "lazyHMC2",
    "lazyHMCoriginal": "lazyHMC3",
    "lazyNUTS": "lazyNUTS",
    "lazyLMH": "lazyLMH",
    "paperNPHMC": "NP-HMC",
}

# model -> (lazyppl chain dir, NP-HMC chain dir)
DIRS = {
    "walk":      ("samples_produced/walk",  "NPHMC-comparison/samples_produced/walk"),
    "geometric": ("samples_produced/geom",  "NPHMC-comparison/samples_produced/geom"),
    "gmm":       ("samples_produced/gmmDCC", "NPHMC-comparison/samples_produced/gmm_DCC"),
    "poly":      ("samples_produced/poly",   "NPHMC-comparison/samples_produced/poly_reg"),
}


def load(path):
    if path.endswith(".json"):
        with open(path) as f:
            return json.load(f)
    with open(path, "rb") as f:
        return pickle.load(f)


def collect(model, count):
    """Return ({display method -> list of chains}, [(file, error) skipped])."""
    lp_dir, np_dir = DIRS[model]
    pattern = f"*count{count}_*"
    files = sorted(glob.glob(os.path.join(ROOT, lp_dir, pattern + ".json")))
    files += sorted(glob.glob(os.path.join(ROOT, np_dir, pattern + ".pickle")))

    methods = defaultdict(list)
    skipped = []
    for path in files:
        try:
            obj = load(path)
            alg = obj["metadata"]["alg"]
            samples = obj[alg]["samples"]
        except Exception as e:  # noqa: BLE001 - report and continue
            skipped.append((os.path.relpath(path, ROOT), f"{type(e).__name__}: {e}"))
            continue
        methods[NICE.get(alg, alg)].append(samples)
    return methods, skipped


# --- per-model sanity metrics ------------------------------------------------

def _mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / n
    return m, math.sqrt(var)


def summary_geometric(chains):
    p = 0.2
    vals = [int(x) for ch in chains for x in ch]
    n = len(vals)
    cnt = Counter(vals)
    kmax = max(vals)
    # TVD between empirical mass and the analytic Geometric(0.2), cf. paper.
    tvd = 0.5 * (sum(abs(cnt.get(k, 0) / n - (1 - p) ** (k - 1) * p)
                     for k in range(1, kmax + 1)) + (1 - p) ** kmax)
    m, sd = _mean_std(vals)
    return f"mean={m:6.3f}  TVD_vs_Geom(0.2)={tvd:6.4f}  (true mean=5.0)"


def summary_walk(chains):
    vals = [float(x) for ch in chains for x in ch]
    m, sd = _mean_std(vals)
    return f"start mean={m:7.4f}  std={sd:6.4f}"


def summary_gmm(chains):
    ks = [len(s) for ch in chains for s in ch]   # #components per sample
    m, sd = _mean_std([float(k) for k in ks])
    dist = ", ".join(f"{k}:{c}" for k, c in sorted(Counter(ks).items()))
    return f"mean #components={m:5.2f}  (counts {dist})"


def summary_poly(chains):
    degs = [len(s) - 1 for ch in chains for s in ch]  # degree per sample
    m, sd = _mean_std([float(d) for d in degs])
    mode = Counter(degs).most_common(1)[0][0]
    return f"mean degree={m:5.2f}  mode={mode}  (true degree=5)"


SUMMARY = {
    "geometric": summary_geometric,
    "walk": summary_walk,
    "gmm": summary_gmm,
    "poly": summary_poly,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=100,
                    help="sample count used by the test run (default 100)")
    ap.add_argument("--model", default="all",
                    choices=["all", "walk", "geometric", "gmm", "poly"])
    args = ap.parse_args()

    models = list(DIRS) if args.model == "all" else [args.model]
    any_missing = False

    for model in models:
        print(f"\n=== {model}  (count={args.count}) ===")
        methods, skipped = collect(model, args.count)
        if not methods:
            print("  NO chain files found — did the test run produce them?")
            any_missing = True
        for label in sorted(methods):
            chains = methods[label]
            n_samples = sum(len(c) for c in chains)
            metric = SUMMARY[model](chains)
            print(f"  {label:<9} {len(chains)} chain(s), {n_samples:>6} samples | {metric}")
        for fname, err in skipped:
            print(f"  (skipped {fname}: {err})")

    if any_missing:
        print("\nSome models had no chains — the pipeline did not complete.")
        raise SystemExit(1)
    print("\nOK: read and evaluated all available test chains.")


if __name__ == "__main__":
    main()
