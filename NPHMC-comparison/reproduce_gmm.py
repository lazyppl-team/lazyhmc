#!/usr/bin/env python3
"""Reproduce the Gaussian mixture model (GMM) results from the paper.

Usage:
    python reproduce_gmm.py

Reads the run names listed in paper_samples_gmm.txt, loads every chain of each run,
discards burn-in, and produces:
  - the per-method running times,
  - the log posterior predictive density (LPPD) table,
  - plots/gmm-histogram.pdf (posterior over the number of mixture components).

paper_samples_gmm.txt lists one name per run (any single chain of the run); the
remaining chains are found automatically, since chains of a run differ only in
the chain/seed number that follows "id<dataset>-". The importance-sampling
ground-truth file is listed there too.

Requirements: the sample files referenced in paper_samples_gmm.txt, and the
example_gmm_DCC module on the import path.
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
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch

sns.set_palette("colorblind")

SAMPLE_LIST_FILE = "paper_samples_gmm.txt"
OUTPUT_PDF = "plots/gmm-histogram.pdf"

# Display names for the methods.
NICE_NAME = {"lazyHMCmod": "lazyHMC1", "lazyHMCOsc": "lazyHMC2", "paperNPHMC": "NPHMC"}
LARGE_JSON_BYTES = 5 * 10 ** 7
# The chain/seed in a filename is the number after "id<dataset>-".
SEED_PATTERN = r"(id\d+-)\d+"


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

    methods = defaultdict(list)   # method name -> list of chains
    ground_truth = None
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
                ground_truth = obj[1]                             # (weighted, gt, info)
        print(f"  loaded {len(files):>2} file(s) for {os.path.basename(name)}")

    labels = list(methods)

    # --- running times ---
    print("\nRunning times:")
    for label, chains in methods.items():
        times = [c["time"] for c in chains]                       # seconds
        n_samples = len(chains[0]["samples"])
        warmup = chains[0]["warmup"]
        per_sample = sum(times) / (len(chains) * (warmup + n_samples))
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

    # --- log posterior predictive density (on the post-burn-in samples) ---
    import example_gmm_DCC as gmm
    info = methods[labels[0]][0]["model_info"]
    # The dataset comes from datasets/gmmDCC/ (loaded by the example module;
    # the same file the Haskell model reads) rather than the copy stored in
    # each pickle's model_info.
    data_means = gmm.data_means
    data_std = info["model_hyperparam"]["std"]
    test_data = gmm.test_data

    def gmm_lppd(samples):
        M = len(samples)
        logps = torch.stack([
            gmm.loglikelihoods(torch.tensor(s), test_data, data_std)
            for s in samples
        ])
        return torch.sum(torch.logsumexp(logps, dim=0) - math.log(float(M)))

    def lppd_stats(list_of_chains):
        vals = torch.tensor([gmm_lppd(c) for c in list_of_chains])
        vals = torch.tensor([v for v in vals if math.isfinite(v)])
        if len(vals) == 1:
            return vals[0].item(), 0.0
        std, mean = torch.std_mean(vals)
        return mean.item(), std.item()

    print("\nLog posterior predictive densities (higher = better):")
    dm = data_means.tolist() if hasattr(data_means, "tolist") else data_means
    true_mean, _ = lppd_stats([[dm]])
    print(f"  {'True':>9}: {true_mean:.2f}")
    for label in labels:
        mean, std = lppd_stats([c["samples"] for c in methods[label]])
        print(f"  {label:>9}: {mean:.2f} +/- {std:.2f}")

    # --- histogram of the number of mixture components ---
    x_label = "number of mixture components"
    rows = [(label, len(s)) for label in labels
            for c in methods[label] for s in c["samples"]]
    if ground_truth is not None:
        rows += [("ground_truth", len(x)) for x in ground_truth[::10]]
    rows += [("prior", int(k) + 1)
             for k in torch.distributions.Poisson(9).sample((2000,))]

    df = pd.DataFrame(rows, columns=["method", x_label])
    plot = sns.displot(
        data=df, x=x_label, hue="method", stat="density", common_norm=False,
        discrete=True, binrange=(3, 20), multiple="dodge", shrink=0.6,
        aspect=3.0, facet_kws={"legend_out": False}, palette="tab10", height=8 / 3,
    )
    plot.set(xlim=(2, 16))
    plot.set_ylabels(label="posterior density")
    plt.xticks(list(range(3, 16)))
    os.makedirs(os.path.dirname(OUTPUT_PDF) or ".", exist_ok=True)
    plot.savefig(OUTPUT_PDF, bbox_inches="tight")
    print(f"\nSaved figure -> {OUTPUT_PDF}\n")


if __name__ == "__main__":
    main()