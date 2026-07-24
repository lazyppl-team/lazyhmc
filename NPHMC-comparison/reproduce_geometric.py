#!/usr/bin/env python3
"""Reproduce the geometric distribution results from the paper.

Usage:
    python reproduce_geometric.py

Reads the run names listed in paper_samples_geometric.txt, loads every chain of
each run, thins the chains to a common length, and produces:
  - the per-method running times,
  - the total variation distance (TVD) of each method from Geometric(0.2),
  - plots/geometricProb.pdf (estimated probability mass vs. the ground truth).

paper_samples_geometric.txt lists one name per run (any single chain of the
run); the remaining chains are found automatically, since chains of a run
differ only in the chain/seed number after the first hyphen. There is no
ground-truth file: the reference is the analytic Geometric(0.2) distribution.

Requirements: the sample files referenced in paper_samples_geometric.txt.
"""

import glob
import json
import os
import pickle
import re
from collections import defaultdict
from decimal import Decimal

import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts in the PDF
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from torch.distributions import Geometric

sns.set_palette("colorblind")

SAMPLE_LIST_FILE = "paper_samples_geometric.txt"
OUTPUT_PDF = "plots/geometricProb.pdf"
GEOMETRIC_P = 0.2

# Display names for the methods.
NICE_NAME = {
    "lazyHMCmod": "lazyHMC1",
    "lazyHMCOsc": "lazyHMC2",
    "lazyHMCoriginal": "lazyHMC3",
    "paperNPHMC": "NPHMC",
}
# Methods shown in the TVD table but omitted from the probability-mass plot.
EXCLUDE_FROM_PLOT = {"lazyHMC2", "lazyHMC3"}
LARGE_JSON_BYTES = 5 * 10 ** 7

# The chain/seed is the number directly after the first hyphen in the filename.
SEED_PATTERN = r"(-)\d+"


def expand_run(name):
    """Return all chain files of a run given one chain's name.

    SEED_PATTERN locates the chain/seed digits (the part that varies between
    chains of a run) and replaces them with a wildcard, so one name matches
    every chain. A name the pattern does not match matches only itself.
    """
    stem = name
    for ext in (".pickle", ".json"):
        if stem.endswith(ext):
            stem = stem[:-len(ext)]
    if "*" not in stem:
        head, base = os.path.split(stem)
        base = re.sub(SEED_PATTERN, r"\1*", base, count=1)
        stem = os.path.join(head, base)
    return sorted(glob.glob(stem + ".pickle")) + sorted(glob.glob(stem + ".json"))


def _convert_decimals(obj):
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, list):
        return [_convert_decimals(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _convert_decimals(v) for k, v in obj.items()}
    return obj


def _thin_json(path):
    """Stream-read and thin a JSON sample file too large to load whole."""
    import ijson
    with open(path, "rb") as f:
        metadata = next(ijson.items(f, "metadata"))
    alg, count = metadata["alg"], metadata["count"]
    step = max(1, count // 10000)
    with open(path, "rb") as f:
        payload = next(ijson.items(f, alg))
    payload.pop("samples", None)
    thinned = []
    with open(path, "rb") as f:
        for i, row in enumerate(ijson.items(f, f"{alg}.samples.item")):
            if i % step == 0:
                thinned.append(float(row) if not isinstance(row, list) else [float(x) for x in row])
    payload["samples"] = thinned
    return _convert_decimals({"metadata": metadata, alg: payload})


def load_raw(path):
    """Open a sample file (.pickle or .json) and return its contents."""
    if path.endswith(".pickle"):
        with open(path, "rb") as f:
            return pickle.load(f)
    if path.endswith(".json"):
        if os.path.getsize(path) < LARGE_JSON_BYTES:
            with open(path, "r") as f:
                return json.load(f)
        print(f"    (large file, thinning) {path}")
        return _thin_json(path)
    raise ValueError(f"file must end in .pickle or .json: {path}")


def read_run_names(list_path):
    names = []
    with open(list_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                names.append(line)
    if not names:
        raise SystemExit(f"{list_path} contains no run names.")
    return names


# --- thinning / regrouping (so every chain contributes equally) ---
def thin_list(values, target_size):
    size = len(values)
    return [values[i * size // target_size] for i in range(target_size)]


def runs_from_methods(methods):
    """Reorganise {method: [chain0, chain1, ...]} into a list of per-index dicts."""
    max_len = max(len(v) for v in methods.values())
    runs = []
    for i in range(max_len):
        runs.append({m: cs[i] for m, cs in methods.items() if i < len(cs)})
    return runs


def thin_runs(runs):
    """Thin every method in a run to the smallest sample count in that run."""
    out = []
    for run in runs:
        n = min(len(run[m]["samples"]) for m in run)
        out.append({m: thin_list(run[m]["samples"], n) for m in run})
    return out


def collect_values(thinned_runs):
    values = defaultdict(list)
    for run in thinned_runs:
        for m in run:
            values[m] += run[m]
    return values


def total_variation_distance(samples, p=GEOMETRIC_P):
    """TVD between the empirical sample distribution and Geometric(p) on 1,2,..."""
    samples = sorted(samples)
    N = len(samples)
    mx = int(samples[-1])
    freq = [0] * (mx + 1)
    for s in samples:
        freq[int(s)] += 1
    dist = 0.0
    for x in range(1, mx + 1):
        dist += abs(freq[x] / N - (1 - p) ** (x - 1) * p)
    dist += (1 - p) ** mx          # mass in the unsampled tail
    return dist / 2


def main():
    run_names = read_run_names(SAMPLE_LIST_FILE)

    methods = defaultdict(list)            # method name -> list of chains
    for name in run_names:
        files = expand_run(name)
        if not files:
            raise SystemExit(f"No files found for: {name}\n"
                             f"(check the path and spelling in {SAMPLE_LIST_FILE})")
        for path in files:
            obj = load_raw(path)
            alg = obj["metadata"]["alg"]
            methods[NICE_NAME.get(alg, alg)].append(obj[alg])
        print(f"  loaded {len(files):>2} file(s) for {os.path.basename(name)}")

    labels = list(methods)

    # --- running times (no warm-up, no burn-in discard for this example) ---
    print("\nRunning times:")
    for label, chains in methods.items():
        times = [c["time"] for c in chains]                       # seconds
        n_samples = len(chains[0]["samples"])
        per_sample = sum(times) / (len(chains) * n_samples)
        hrs = torch.tensor(times, dtype=torch.float64) / 3600.0
        total_s = sum(times)
        avg_s = total_s / len(chains)
        print(f"  {label:>9}: {per_sample:.4f}s/sample   "
              f"per-chain {hrs.mean():.2f} +/- {hrs.std(unbiased=False):.2f} h   "
              f"({len(chains)} chains)")
        print(f"  {'':>9}  total {total_s/3600:.2f} h / {total_s/60:.1f} min   "
              f"avg/chain {avg_s/3600:.2f} h / {avg_s/60:.1f} min")

    # --- thin chains to a common length and flatten ---
    values = collect_values(thin_runs(runs_from_methods(methods)))

    # --- total variation distance from Geometric(0.2) ---
    print(f"\nTotal variation distance from Geometric({GEOMETRIC_P}) (lower = better):")
    for label in labels:
        print(f"  {label:>9}: {total_variation_distance(values[label]):.4f}")

    # --- probability-mass plot vs. the ground truth ---
    x_label = "x"
    plotted_labels = [label for label in labels if label not in EXCLUDE_FROM_PLOT]
    rows = [(label, v) for label in plotted_labels for v in values[label]]
    n_gt = len(values[labels[0]])
    ground_truth = [Geometric(GEOMETRIC_P).sample().item() + 1 for _ in range(n_gt)]
    rows += [("ground truth", v) for v in ground_truth]

    # one colour per plotted method, plus one for the ground truth
    n_colors = len(plotted_labels) + 1

    df = pd.DataFrame(rows, columns=["method", x_label])
    plot = sns.displot(
        data=df, x=x_label, hue="method", stat="density", common_norm=False,
        discrete=True, binrange=(1, 20), multiple="dodge", shrink=0.7,
        aspect=1.7, facet_kws={"legend_out": False},
        palette=sns.color_palette(n_colors=n_colors), height=8 / 3,
    )
    plot.set_ylabels(label="probability mass")
    plt.xticks(list(range(1, 20)))
    plot.set(xlim=(0, 10.5))
    os.makedirs(os.path.dirname(OUTPUT_PDF) or ".", exist_ok=True)
    plot.savefig(OUTPUT_PDF, bbox_inches="tight")
    print(f"\nSaved figure -> {OUTPUT_PDF}\n")


if __name__ == "__main__":
    main()