# LazyHMC

Code accompanying the ICFP 2026 paper **“LazyHMC: Hamiltonian Monte Carlo simulation for lazy, infinite dimensional probabilistic programs.”** It contains the implementation of our samplers, the four models from the paper, the NP-HMC comparison baseline, and scripts to regenerate and evaluate the experimental results of Section 6.

**At a glance:**

| I want to… | Run |
|---|---|
| Smoke-test one experiment (~minutes) | `./scripts/run_chains_test.sh geometric` |
| Smoke-test everything (~minutes) | `./scripts/run_chains_test.sh` |
| Reproduce one experiment end to end | `./scripts/run_chains.sh geometric` then `cd NPHMC-comparison && python3 reproduce_geometric.py` |
| Generate all chains (≈11 h ÷ number of cores, e.g. ~½ h on 60 cores) | `./scripts/run_chains.sh` |

**Contents:** [Our contribution](#our-contribution-and-where-to-find-it) · [NP-HMC baseline](#the-np-hmc-baseline) · [Models](#the-models-from-the-paper) · [Repository layout](#repository-layout) · [Getting started](#getting-started-minutes) · [Reproducing the results](#reproducing-the-paper-results) · [Time & resources](#time-and-resource-requirements) · [Dependencies](#dependencies) · [Provenance](#provenance-and-attribution)

## Our contribution (and where to find it)

Our contribution is a family of **gradient-based Monte Carlo samplers that run over the infinite-dimensional, lazily-evaluated parameter space of LazyPPL**: the **LazyHMC** variants and **LazyNUTS**. They are implemented as an extension *on top of* the existing [LazyPPL](https://github.com/lazyppl-team/lazyppl) library (Dash, Kaddar, Paquet, Staton 2023), which provides the lazy probability/measure monads we build on. We did not write LazyPPL itself (see [Provenance and attribution](#provenance-and-attribution)).

All of our new code is in [src/LazyPPLHMC.hs](src/LazyPPLHMC.hs):

| Paper method | Paper section | Function |
|---|---|---|
| lazyHMC1 | §4 (LazyHMC, first instantiation) | `hmcKernel` |
| lazyHMC2 | §4 (different Hamiltonian splitting) | `hmcOscKernel` |
| lazyHMC3 | §4 (usual leapfrog integrator) | `hmcOriginalKernel` |
| lazyNUTS | §4 (LazyNUTS) | `nutsKernel` |

The samplers find their gradients by automatic differentiation ([AD.hs](src/AD.hs)), using the sparse-map version of the Nagata numbers from van den Berg et al. (2023), adapted to this infinite-dimensional setting (§3 of the paper). In the infinite-dimensional setting this sparse approach is not merely an efficiency gain but essential: laziness and the sparse map discover the finitely many dimensions with non-zero gradient, as justified by the paper's PACAP smoothness analysis.

What is **not** our contribution:

- `lmhKernel` (lazyLMH) in the same file is LazyPPL’s existing gradient-free lazy Metropolis–Hastings, included only as a baseline.
- **NP-HMC**, the Python comparison baseline in [`NPHMC-comparison/`](NPHMC-comparison/README.md), is a modification of the *Nonparametric HMC* implementation of Mak, Zaiser & Ong (ICML 2021); see [The NP-HMC baseline](#the-np-hmc-baseline) below.

## The NP-HMC baseline

**NP-HMC is only a comparison baseline, not a contribution of this paper.** It lives in the Python directory [`NPHMC-comparison/`](NPHMC-comparison/README.md) and is based on the original *Nonparametric HMC* implementation of Mak, Zaiser & Ong (ICML 2021). Starting from their code, we implemented the **paper version of NP-HMC**: the variant that follows the algorithm as presented in their paper, which differs slightly from their released implementation in that it performs **no truncation between the leapfrog steps** and **extends traces from the initial trace** (it also does not use discontinuous HMC). This is the version used for comparison in our experiments; it lives in [`NPHMC-comparison/inferWoTruncInitialExt.py`](NPHMC-comparison/inferWoTruncInitialExt.py) and is labelled `paperNPHMC` / “NP-HMC” in the results.

## The models from the paper

Each experiment in §6 has a Haskell model (run with our LazyHMC/LazyNUTS) and a matching Python model (run with the NP-HMC baseline):

| Experiment (paper) | LazyPPL / our methods (Haskell) | NP-HMC baseline (Python) |
|---|---|---|
| Geometric distribution | [Geometric.hs](src/Geometric.hs) | [example_geometric.py](NPHMC-comparison/example_geometric.py) |
| Random walk | [Walk.hs](src/Walk.hs) | [example_walk.py](NPHMC-comparison/example_walk.py) |
| Gaussian mixture (unbounded number of components) | [GaussianMixtureDCC.hs](src/GaussianMixtureDCC.hs) | [example_gmm_DCC.py](NPHMC-comparison/example_gmm_DCC.py) |
| Polynomial regression (unbounded degree) | [Poly.hs](src/Poly.hs) | [example_poly.py](NPHMC-comparison/example_poly.py) |

## Repository layout

```
README.md              ← you are here (entry point)
REPRODUCE_CHAINS.md    ← full guide to generating + evaluating the chains
LICENSE                ← MIT (LazyPPL upstream; see Provenance)
package.yaml           ← Haskell build definition (stack / hpack)
stack.yaml(.lock)      ← Stackage resolver + pinned dependency versions
src/                   ← our LazyHMC/LazyNUTS extension (Haskell)
                         LazyPPLHMC.hs, AD.hs, and the four models
datasets/              ← input datasets (gmm, poly) read by the Haskell models
samples_produced/      ← LazyPPL chains are written here (regenerated, not shipped)
scripts/               ← run + evaluate the chains
  run_chains.sh          generate all sample chains (parallel, uses all cores)
  run_chains_test.sh     fast smoke test (tiny chains) + evaluation
  evaluate_test.py       lightweight read-back/sanity evaluation of test chains
NPHMC-comparison/      ← NP-HMC comparison baseline (Python)
  reproduce_*.py         the analysis/plotting scripts (produce the paper figures)
  paper_samples_*.txt    the list of chain files each analysis consumes
  datasets/              identical copy of the datasets (the Python models
                         have the same data hardcoded; kept for reference)
  samples_produced/      NP-HMC chains are written here (regenerated, not
                         shipped) + the compressed IS ground truths (shipped)
```

All commands below are run from this directory (the repository root).

## Getting started (~minutes)

Install the [dependencies](#dependencies) first. Note that from a fresh checkout the first `stack build` compiles all Haskell dependencies and can take a long time (tens of minutes); after that, everything below runs immediately.

Run one experiment end to end at a tiny sample count and evaluate it:

```bash
./scripts/run_chains_test.sh geometric   # generate tiny chains, then read + evaluate them
```

This generates ~100-sample chains for every method of the geometric model (across cores), reads them back, and prints a per-method sanity metric (e.g. total-variation distance from the analytic Geometric(0.2)). It exercises the whole **build → run → read → evaluate** pipeline in a few minutes.

To smoke-test all four models: `./scripts/run_chains_test.sh`.

## Reproducing the paper results

**The sample chains are not shipped** (they total ~1.8 GB); they are regenerated deterministically by the run script: the seeds are fixed and the sampling code is unchanged since the paper experiments. What *is* shipped is everything the pipeline cannot cheaply recreate: the input datasets (`datasets/`) and the two 10⁶-sample importance-sampling ground truths (compressed, under `NPHMC-comparison/samples_produced/`; the analysis scripts decompress them automatically on first use).

To reproduce the paper results, run the full pipeline (**generate the chains → analyse**):

```bash
./scripts/run_chains.sh                            # generate all chains at paper sample sizes
cd NPHMC-comparison && python3 reproduce_walk.py   # and reproduce_{geometric,gmm,poly}.py
```

The analysis scripts (`reproduce_*.py`) look up the chains by their exact filenames (listed in `paper_samples_*.txt`), which the run script produces. You can go model by model; see the quickest-first order below.

See **[REPRODUCE_CHAINS.md](REPRODUCE_CHAINS.md)** for the complete guide: the exact hyperparameters per experiment, output locations, how to run with different hyperparameters, the parallelism/`JOBS` controls, and how the analysis scripts find the produced files.

## Time and resource requirements

**A full regeneration is ≈11 CPU-hours, spread over 210 independent single-core chains** (4 models × methods × 10 seeds). Chains run in parallel across all available CPU cores (see *Parallelism* in REPRODUCE_CHAINS.md), so wall time scales with the core count: with tens of cores it is bounded by the longest single chain (~25 minutes); on a typical laptop expect a few hours. Measured per-chain averages, at the paper sample sizes, on one CPU core of a cluster node (these match the runtimes reported in §6 of the paper):

| Model | Total CPU time | Heaviest method (per chain) | Other methods (per chain) |
|---|---|---|---|
| Geometric | ~0.3 h | NP-HMC ~1.7 min | ≤ 0.1 min |
| Walk | ~0.4 h | NP-HMC ~1.9 min | ≤ 0.2 min |
| GMM | ~5.7 h | lazyNUTS ~13 min | lazyHMC ~7 min, lazyLMH ~4 min, NP-HMC ~3 min |
| Poly | ~4.8 h | NP-HMC ~23 min | ≤ 2.5 min (incl. lazyLMH's 10⁶ samples) |

The GMM is the heaviest model overall, due to the cost of the current, unoptimised automatic-differentiation implementation in LazyPPL (as noted in the paper).

**Run one experiment at a time, quickest first.** Both the generation and the analysis take a model name, so you can reproduce the paper experiment by experiment in increasing order of cost, checking each result before moving on:

```bash
./scripts/run_chains.sh geometric  && (cd NPHMC-comparison && python3 reproduce_geometric.py)  # fastest
./scripts/run_chains.sh walk       && (cd NPHMC-comparison && python3 reproduce_walk.py)
./scripts/run_chains.sh poly       && (cd NPHMC-comparison && python3 reproduce_poly.py)
./scripts/run_chains.sh gmm        && (cd NPHMC-comparison && python3 reproduce_gmm.py)        # slowest
```

Geometric and walk finish in minutes even on a few cores; poly and gmm carry almost all of the compute.

**Lighter / scaled-down runs.** For a quick functional check, use the smaller chains:

```bash
./scripts/run_chains_test.sh                               # all models, count=100, 2 seeds, + evaluation
COUNT_OVERRIDE=300 NSEEDS=3 ./scripts/run_chains.sh poly   # custom scaled-down full run
```

These finish in minutes. **Caveat:** with so few samples the statistics are noisy and the numbers will *not* match the paper; they confirm that the pipeline works, not the quantitative claims. Reproducing the paper’s figures/tables requires the full sample sizes.

**Other requirements:** multi-core CPU recommended (chains parallelise over cores); no GPU is needed. A few GB of RAM and disk for the generated samples.

## Dependencies

- **Haskell**: [`stack`](https://docs.haskellstack.org) (the project pins Stackage `lts-18.27`). Build once with `stack build` from the repository root. For background on the LazyPPL library this extends, see its [upstream repository](https://github.com/lazyppl-team/lazyppl).
- **Python 3**: install with `pip install -r NPHMC-comparison/requirements.txt`. The direct dependencies are `torch`, `numpy`, `scipy`, `numpyro`, `pandas`, `seaborn`, `matplotlib`, `plotly`, `kaleido`, `ijson`, `tqdm`. The versions are pinned to the environment the paper's experiments ran on; its full `pip freeze` is kept in [`NPHMC-comparison/requirements_freeze.txt`](NPHMC-comparison/requirements_freeze.txt) as the environment of record.
  - `numpyro` is needed **only by `reproduce_walk.py`** (effective-sample-size diagnostics); the other three analysis scripts do not import it.
  - `plotly` + `kaleido` are needed **only by `reproduce_poly.py`** (the posterior-curves figure export).

## Provenance and attribution

This repository is derived from two existing codebases; our own contribution is the LazyHMC/LazyNUTS samplers described above.

- **LazyPPL** (the Haskell library this extends): the repository is a modification of [github.com/lazyppl-team/lazyppl](https://github.com/lazyppl-team/lazyppl), branch `hmc-mala-experiments`. LazyPPL is by Dash, Kaddar, Paquet, and Staton; everything outside `src/LazyPPLHMC.hs` and `src/AD.hs` (in particular the monad definitions) is theirs. The automatic differentiation in `src/AD.hs` uses the sparse-map Nagata numbers of van den Berg et al. (2023); see §3 of the paper. It is MIT-licensed; the upstream `LICENSE` (Copyright 2021 Sam Staton and others) is retained at the repository root.
- **NP-HMC** (the Python comparison baseline in `NPHMC-comparison/`): a modification of the *Nonparametric HMC* implementation of Mak, Zaiser & Ong, [github.com/fzaiser/nonparametric-hmc](https://github.com/fzaiser/nonparametric-hmc) (ICML 2021: [proceedings](https://proceedings.mlr.press/v139/mak21a.html), [arXiv](https://arxiv.org/abs/2106.10238)). It is used here **only** as the comparison baseline and is not a contribution of this paper. It is MIT-licensed; the upstream license is retained at `NPHMC-comparison/LICENSE`.
