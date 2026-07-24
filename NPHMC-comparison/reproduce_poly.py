#!/usr/bin/env python3
"""Reproduce the polynomial regression results from the paper.

Usage:
    python reproduce_poly.py

Reads the run names listed in paper_samples_poly.txt, loads every chain of each
run, and produces:
  - the per-method running times,
  - the log posterior predictive density (LPPD) table, with the true-polynomial
    reference,
  - plots/poly-histogram.pdf  (posterior over the polynomial degree),
  - plots/posterior_polynomials.pdf  (posterior-predictive polynomial curves).

Samples are polynomial coefficient vectors, so a sample's degree is its length
minus one. There is no ground-truth file: the reference is the analytic true
polynomial stored in each run's model_info.

paper_samples_poly.txt lists one name per run (any single chain of the run);
the remaining chains are found automatically, since chains of a run differ only
in the chain/seed number after the first hyphen.

Requirements: the sample files referenced in paper_samples_poly.txt, and (for
the posterior-polynomials PDF export) plotly with kaleido.
"""

import glob
import json
import math
import os
import pickle
import re
from collections import defaultdict
from decimal import Decimal
from itertools import zip_longest

import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts in the PDF
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch.distributions import Normal, Poisson

sns.set_palette("colorblind")

SAMPLE_LIST_FILE = "paper_samples_poly.txt"
DATASET_FILE = "datasets/poly/poly_alpha0.0_coef_std0.5_min_degree1_noise_std0.25_po_rate4.0_true_degree5_id_0.json"
HISTOGRAM_PDF = "plots/poly-histogram.pdf"
SPAGHETTI_PDF = "plots/posterior_polynomials.pdf"

# Display names for the methods.
NICE_NAME = {
    "lazyHMCmod": "lazyHMC1",
    "lazyHMCOsc": "lazyHMC2",
    "paperNPHMC": "NPHMC",
}
LARGE_JSON_BYTES = 5 * 10 ** 7

# The chain/seed is the number directly after the first hyphen in the filename.
SEED_PATTERN = r"(-)\d+"

BURNIN = 1500             # samples discarded from the front of every chain
TOP = 300000              # upper slice bound used by the LPPD (chains are shorter)
MAX_SAMPLES_PER_CHAIN = 3000   # chains longer than this are stride-thinned down
HIST_METHODS = 4          # number of methods shown in the degree histogram
EXCLUDE_FROM_SPAGHETTI = {"NPHMC", "lazyHMC1"}
SPAGHETTI_THIN = 2        # extra stride applied to chains for the curve plot
MAX_CURVES_PER_METHOD = 300


def expand_run(name):
    """Return all chain files of a run given one chain's name."""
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


# --- polynomial helpers ---
def poly_eval(x, coeffs):
    """Evaluate sum_j coeffs[j] * x^j for a 1-D tensor x. Returns a 1-D tensor."""
    D = coeffs.numel() - 1
    powers = torch.stack([x ** j for j in range(D + 1)], dim=1)
    return powers @ coeffs


def poly_eval_np(x_grid, coeffs):
    coeffs = np.asarray(coeffs, dtype=float)
    return np.vander(x_grid, N=len(coeffs), increasing=True) @ coeffs


def raw_to_standardized_coeffs(a, mu, sigma):
    """Convert polynomial coefficients from raw-x space to standardized-x space."""
    a = torch.tensor(a, dtype=torch.float64)
    d = len(a) - 1
    b = torch.zeros_like(a)
    for k in range(d + 1):
        total = 0.0
        for j in range(k, d + 1):
            total += a[j] * math.comb(j, k) * (mu ** (j - k)) * (sigma ** k)
        b[k] = total
    return b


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

    # --- running times (computed before thinning), then stride-thin long chains ---
    print("\nRunning times:")
    for label, chains in methods.items():
        times = [c["time"] for c in chains]                       # seconds
        n_total = sum(len(c["samples"]) for c in chains)
        per_sample = sum(times) / n_total
        hrs = torch.tensor(times, dtype=torch.float64) / 3600.0
        total_s = sum(times)
        avg_s = total_s / len(chains)
        print(f"  {label:>9}: {per_sample:.6f}s/sample   "
              f"per-chain {hrs.mean():.4f} +/- {hrs.std(unbiased=False):.4f} h   "
              f"({len(chains)} chains)")
        print(f"  {'':>9}  total {total_s/3600:.4f} h / {total_s/60:.1f} min   "
              f"avg/chain {avg_s/3600:.4f} h / {avg_s/60:.1f} min")

        if len(chains[0]["samples"]) > MAX_SAMPLES_PER_CHAIN:
            stride = len(chains[0]["samples"]) // MAX_SAMPLES_PER_CHAIN
            for c in chains:
                c["samples"] = c["samples"][::stride]

    # --- model / data info (shared across methods) ---
    info = methods[labels[0]][0]["model_info"]
    # The dataset is read from datasets/ (the same file the Haskell model and
    # example_poly.py use) rather than the copy stored in each pickle's
    # model_info.
    with open(DATASET_FILE) as f:
        _ds = json.load(f)
    di = {"x_train": torch.tensor(_ds[0]), "y_train": torch.tensor(_ds[1]),
          "x_test": torch.tensor(_ds[2]), "y_test": torch.tensor(_ds[3]),
          "true_coeffs": torch.tensor(_ds[4])}
    true_coeffs = di["true_coeffs"]
    x_train, x_test, y_test = di["x_train"], di["x_test"], di["y_test"]
    noise_std = info["model_hyperparam"]["noise_std"]
    po_rate = info["model_hyperparam"]["po_rate"]

    x_mean = x_train.mean()
    x_std_train = x_train.std(unbiased=False).clamp(min=1e-6)
    x_test_std = (x_test - x_mean) / x_std_train

    # --- log posterior predictive density ---
    def loglik_pointwise(coeffs, x, y):
        return Normal(poly_eval(x, coeffs), noise_std).log_prob(y)

    def poly_lppd(samples):
        M = len(samples)
        logps = torch.stack([loglik_pointwise(torch.tensor(s), x_test_std, y_test)
                             for s in samples])
        return torch.sum(torch.logsumexp(logps, dim=0) - math.log(float(M)))

    def poly_lppd_stats(chains):
        vals = torch.tensor([poly_lppd(c) for c in chains])
        vals = torch.tensor([v for v in vals if math.isfinite(v)])
        if len(vals) == 1:
            return vals[0].item(), 0.0, vals[0].item()
        std, mean = torch.std_mean(vals)
        return mean.item(), std.item(), torch.median(vals).item()

    print("\nLog posterior predictive densities (higher = better):")
    b_true = raw_to_standardized_coeffs(true_coeffs, x_mean.item(),
                                        x_std_train.item()).to(x_test_std)
    mu_true_std = poly_eval(x_test_std.reshape(-1), b_true.reshape(-1).to(x_test_std))
    true_lppd = Normal(mu_true_std, noise_std).log_prob(y_test).sum()
    print(f"  {'True':>9}: {true_lppd:.2f}")
    for label in labels:
        sliced = [c["samples"][BURNIN:TOP] for c in methods[label]]
        mean, std, median = poly_lppd_stats(sliced)
        print(f"  {label:>9}: {mean:.2f} +/- {std:.2f}   (median {median:.2f})")

    # --- degree histogram (first HIST_METHODS methods + prior) ---
    hist_labels = labels[:HIST_METHODS]
    x_label = "degree"
    rows = [(label, len(s) - 1)
            for label in hist_labels
            for c in methods[label] for s in c["samples"][BURNIN:]]
    rows += [("prior", int(k) + 1)
             for k in Poisson(po_rate).sample((2000,))]

    df = pd.DataFrame(rows, columns=["method", x_label])
    plot = sns.displot(
        data=df, x=x_label, hue="method", stat="density", common_norm=False,
        discrete=True, binrange=(0, 20), multiple="dodge", shrink=0.6,
        aspect=3.0, facet_kws={"legend_out": False},
        palette=sns.color_palette(n_colors=len(hist_labels) + 1), height=8 / 3,
    )
    plot.set(xlim=(2, 10))
    plt.xticks(list(range(2, 10)))
    plot.set_axis_labels(x_label, "posterior density", fontsize=16)
    for ax in plot.axes.flat:
        ax.tick_params(axis="both", labelsize=14)
    if plot._legend is not None:
        plot._legend.get_title().set_fontsize(16)
        for text in plot._legend.texts:
            text.set_fontsize(14)
    os.makedirs(os.path.dirname(HISTOGRAM_PDF) or ".", exist_ok=True)
    plot.savefig(HISTOGRAM_PDF, bbox_inches="tight")
    print(f"\nSaved figure -> {HISTOGRAM_PDF}")

    # --- posterior-predictive polynomial curves (spaghetti) ---
    make_spaghetti(methods, labels, di, x_mean, x_std_train, true_coeffs)


def make_spaghetti(methods, labels, di, x_mean, x_std_train, true_coeffs):
    import plotly.graph_objects as go
    import plotly.express as px

    spaghetti_labels = [l for l in labels if l not in EXCLUDE_FROM_SPAGHETTI]
    palette = px.colors.qualitative.D3
    color_map = {l: palette[i % len(palette)] for i, l in enumerate(spaghetti_labels)}

    x_train = np.asarray(di["x_train"], dtype=float)
    y_train = np.asarray(di["y_train"], dtype=float)
    x_test = np.asarray(di["x_test"], dtype=float)
    y_test = np.asarray(di["y_test"], dtype=float)
    tc = None if true_coeffs is None else np.asarray(true_coeffs, dtype=float)

    x_min = float(min(x_train.min(), x_test.min()))
    x_max = float(max(x_train.max(), x_test.max()))
    x_grid = np.linspace(x_min, x_max, 300)
    t_grid = (x_grid - float(x_mean)) / float(x_std_train)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_train, y=y_train, mode="markers",
                             name="train data", marker=dict(size=6), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x_test, y=y_test, mode="markers", name="test data",
                             marker=dict(size=6, symbol="x"), hoverinfo="skip"))
    if tc is not None:
        fig.add_trace(go.Scatter(x=x_grid, y=poly_eval_np(x_grid, tc), mode="lines",
                                 name="true polynomial",
                                 line=dict(width=5, color="rgba(165, 117, 245, 0.8)"),
                                 hoverinfo="skip"))

    for label in spaghetti_labels:
        method_chains = [[s for s in c["samples"][BURNIN::SPAGHETTI_THIN] if len(s) > 0]
                         for c in methods[label]]
        # interleave chains round-robin so curves are spread across chains
        samples = [s for group in zip_longest(*method_chains)
                   for s in group if s is not None]
        samples = samples[:MAX_CURVES_PER_METHOD]
        if not samples:
            continue
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=label,
                                 legendgroup=label, showlegend=True,
                                 line=dict(color=color_map[label], width=3),
                                 hoverinfo="skip"))
        for coeffs in samples:
            fig.add_trace(go.Scatter(
                x=x_grid, y=poly_eval_np(t_grid, coeffs), mode="lines",
                name=label, legendgroup=label, showlegend=False, opacity=0.05,
                line=dict(width=1, color=color_map[label]), hoverinfo="skip"))

    axis = lambda title: dict(title=dict(text=title, font=dict(size=25)),
                              showline=True, linewidth=1, linecolor="black",
                              mirror=False, showgrid=False, zeroline=False,
                              tickfont=dict(size=25))
    fig.update_layout(
        width=950, height=650, paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=70, r=40, t=40, b=90),
        xaxis=axis("x"), yaxis={**axis("y"), "range": [-2, 3]},
        legend=dict(x=0.02, y=0.98, xanchor="left", yanchor="top", orientation="v",
                    bgcolor="rgba(255,255,255,0.9)", bordercolor="rgba(0,0,0,0.25)",
                    borderwidth=1, font=dict(size=25), title_text=""),
        showlegend=True,
    )
    os.makedirs(os.path.dirname(SPAGHETTI_PDF) or ".", exist_ok=True)
    fig.write_image(SPAGHETTI_PDF, format="pdf", scale=2)
    fig.write_image(SPAGHETTI_PDF.replace(".pdf", ".svg"))
    print(f"Saved figure -> {SPAGHETTI_PDF}\n")


if __name__ == "__main__":
    main()