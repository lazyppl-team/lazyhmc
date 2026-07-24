#!/usr/bin/env python3
"""Reproduce the random walk results from the paper.

Usage:
    python reproduce_walk.py

Reads the run names listed in paper_samples_walk.txt, loads every chain of each
run, discards burn-in, thins the chains to a common length, and produces:
  - the per-method running times,
  - the effective sample sizes (ESS) and ESS/time,
  - plots/walk-kde.pdf (posterior over the starting point).

paper_samples_walk.txt lists one name per run (any single chain of the run);
the remaining chains are found automatically, since chains of a run differ only
in the chain/seed number that follows "id<dataset>-". The final entry is the
importance-sampling ground-truth file, which provides both the reference values
and the importance weights used for its effective sample size.

Requirements: the sample files referenced in paper_samples_walk.txt, and numpyro.
"""

import glob
import json
import math
import os
import pickle
import re
from collections import defaultdict
from decimal import Decimal

import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts in the PDF
import numpyro.diagnostics as diag
import pandas as pd
import seaborn as sns
import torch

sns.set_palette("colorblind")

SAMPLE_LIST_FILE = "paper_samples_walk.txt"
OUTPUT_PDF = "plots/walk-kde.pdf"

# Display names for the methods.
NICE_NAME = {
    "lazyHMCmod": "lazyHMC1",
    "lazyHMCOsc": "lazyHMC2",
    "lazyHMCoriginal": "lazyHMC3",
    "paperNPHMC": "NPHMC",
}
# Methods shown in the ESS table but omitted from the KDE plot.
EXCLUDE_FROM_PLOT = {"lazyHMC3"}
LARGE_JSON_BYTES = 5 * 10 ** 7
# The chain/seed is the number directly after the first hyphen in the filename.
SEED_PATTERN = r"(-)\d+"


def expand_run(name):
    """Return all chain files of a run given one chain's name.

    SEED_PATTERN locates the chain/seed digits (the part that varies between
    chains of a run) and replaces them with a wildcard, so one name matches
    every chain. A name the pattern does not match (e.g. the ground-truth file)
    matches only itself.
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
                thinned.append([float(x) for x in row])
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


def collect_chains(thinned_runs):
    chains = defaultdict(list)
    for run in thinned_runs:
        for m in run:
            chains[m].append(run[m])
    return chains


def collect_values(thinned_runs):
    values = defaultdict(list)
    for run in thinned_runs:
        for m in run:
            values[m] += run[m]
    return values


def ess_is(log_weights):
    """Effective sample size of an importance-weighted sample, from log weights."""
    lw = torch.tensor(log_weights)
    log_ss = torch.logsumexp(2 * lw, dim=0)
    log_sq = 2 * torch.logsumexp(lw, dim=0)
    return math.exp((log_sq - log_ss).item())


def gunzip_ground_truths():
    """The large importance-sampling ground-truth pickles are shipped
    compressed (.pickle.gz); decompress any that have not been unzipped yet."""
    import gzip
    import shutil
    for gz in glob.glob("samples_produced/*/*.pickle.gz"):
        target = gz[:-3]
        if not os.path.exists(target):
            print(f"Decompressing {gz} ...")
            with gzip.open(gz, "rb") as fin, open(target, "wb") as fout:
                shutil.copyfileobj(fin, fout)


def main():
    gunzip_ground_truths()
    run_names = read_run_names(SAMPLE_LIST_FILE)

    methods = defaultdict(list)            # method name -> list of chains
    ground_truth = None
    weighted_ground_truth = None
    for name in run_names:
        files = expand_run(name)
        if not files:
            raise SystemExit(f"No files found for: {name}\n"
                             f"(check the path and spelling in {SAMPLE_LIST_FILE})")
        for path in files:
            obj = load_raw(path)
            if isinstance(obj, dict) and "metadata" in obj:       # a sample file
                alg = obj["metadata"]["alg"]
                methods[NICE_NAME.get(alg, alg)].append(obj[alg])
            else:                                                 # ground truth
                weighted_ground_truth, ground_truth = obj[0], obj[1]
        print(f"  loaded {len(files):>2} file(s) for {os.path.basename(name)}")

    labels = list(methods)

    # --- running times ---
    all_times = {}
    print("\nRunning times:")
    for label, chains in methods.items():
        times = [c["time"] for c in chains]                       # seconds
        n_samples = len(chains[0]["samples"])
        warmup = chains[0]["warmup"]
        per_sample = sum(times) / (len(chains) * (warmup + n_samples))
        all_times[label] = sum(times)
        hrs = torch.tensor(times, dtype=torch.float64) / 3600.0
        total_s = sum(times)
        avg_s = total_s / len(chains)
        print(f"  {label:>9}: {per_sample:.4f}s/sample   "
              f"per-chain {hrs.mean():.2f} +/- {hrs.std(unbiased=False):.2f} h   "
              f"({len(chains)} chains)")
        print(f"  {'':>9}  total {total_s/3600:.2f} h / {total_s/60:.1f} min   "
              f"avg/chain {avg_s/3600:.2f} h / {avg_s/60:.1f} min")

        # Discard burn-in: drop the first (stored warm-up + 20% of the stored
        # samples) of each chain. Times above are computed before this trim.
        n_discard = warmup + n_samples // 5
        for c in chains:
            c["samples"] = c["samples"][n_discard:]
            if "nb_states_visited" in c:
                c["nb_states_visited"] = c["nb_states_visited"][n_discard:]

    # --- thin chains to a common length, then collect per-chain and flat ---
    thinned_runs = thin_runs(runs_from_methods(methods))
    chains_by_method = collect_chains(thinned_runs)
    values = collect_values(thinned_runs)

    # --- effective sample size ---
    print("\nEffective sample sizes:")
    for label in labels:
        min_size = min(len(c) for c in chains_by_method[label])
        trimmed = [c[:min_size] for c in chains_by_method[label]]
        ess = float(diag.effective_sample_size(torch.tensor(trimmed).numpy()))
        print(f"  {label:>9}: ESS {ess:.1f}    ESS/time {ess / all_times[label]:.4f}")
    if weighted_ground_truth is not None:
        gt_log_weights = [w for (w, _) in weighted_ground_truth]
        print(f"  {'ground':>9}: ESS {ess_is(gt_log_weights):.1f} (from weights)")

    # --- KDE of the starting point ---
    x_label = "starting point"
    rows = [(label, v) for label in labels if label not in EXCLUDE_FROM_PLOT
            for v in values[label]]
    if ground_truth is not None:
        rows += [("ground truth", v) for v in ground_truth[::10]]

    df = pd.DataFrame(rows, columns=["method", x_label])
    plot = sns.displot(
        data=df, x=x_label, hue="method", kind="kde", common_norm=False,
        facet_kws={"legend_out": False}, palette="tab10",
        aspect=1.9, height=4, lw=2.3,
    )
    plot.set_ylabels(label="posterior density")
    linestyles = ["solid", "dashed", "dotted", (0, (10, 2)), (0, (3, 2, 1, 2))]
    for ax in plot.axes.flat:
        for j, line in enumerate(ax.lines):
            line.set_linestyle(linestyles[j % len(linestyles)])
    os.makedirs(os.path.dirname(OUTPUT_PDF) or ".", exist_ok=True)
    plot.savefig(OUTPUT_PDF, bbox_inches="tight")
    print(f"\nSaved figure -> {OUTPUT_PDF}\n")


if __name__ == "__main__":
    main()