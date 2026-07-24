# NP-HMC comparison baseline

This directory is the **comparison baseline** for the LazyHMC paper; it is not a contribution of the paper. See the [repository README](../README.md) for the overall project and how the baseline is used.

It is a modification of the original *Nonparametric HMC* implementation of Mak, Zaiser & Ong:

- source: [github.com/fzaiser/nonparametric-hmc](https://github.com/fzaiser/nonparametric-hmc)
- paper: *Nonparametric Hamiltonian Monte Carlo*, ICML 2021 ([proceedings](https://proceedings.mlr.press/v139/mak21a.html), [arXiv](https://arxiv.org/abs/2106.10238))

Starting from their code we kept only the **paper version of NP-HMC** used in our experiments: the variant that follows the algorithm as presented in their paper, which differs slightly from their released implementation in that it performs **no truncation between the leapfrog steps** and **extends traces from the initial trace** (and does not use discontinuous HMC). It is implemented in [`inferWoTruncInitialExt.py`](inferWoTruncInitialExt.py) and labelled `paperNPHMC` / "NP-HMC" in the results. The importance-sampling helpers used to produce the gmm/poly ground truth (`importance_sample` / `importance_resample`) are kept in the same file. The rest of the original implementation (NP-DHMC / lookahead / Pyro, formerly `infer.py`) has been removed.

Licensed under MIT (see [`LICENSE`](LICENSE), Copyright 2021 Fabian Zaiser, Carol Mak).

The reproduction workflow (regenerating the chains and producing the paper figures) is documented in the repository's [`REPRODUCE_CHAINS.md`](../REPRODUCE_CHAINS.md).
