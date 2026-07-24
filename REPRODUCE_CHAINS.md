# Reproducing the paper's sample chains

`scripts/run_chains.sh` generates the MCMC sample chains for the four experiments in §6 of the LazyHMC paper. The analysis/plotting scripts already exist (`NPHMC-comparison/reproduce_*.py`); this only produces the chains they read.

## Quick start

```bash
# everything (10 chains per method per model, as reported in the paper)
./scripts/run_chains.sh

# a single model, both backends
./scripts/run_chains.sh walk

# only the Haskell (LazyPPL) chains for the polynomial model
./scripts/run_chains.sh poly lazyppl

# one chain of each method for the GMM, as a fast smoke test
NSEEDS=1 ./scripts/run_chains.sh gmm
```

Then analyse, e.g.:

```bash
cd NPHMC-comparison && python3 reproduce_walk.py   # also reproduce_geometric/gmm/poly.py
```

Arguments: `./scripts/run_chains.sh [model] [backend]`
- `model`   = `all` | `walk` | `geometric` | `gmm` | `poly`  (default `all`)
- `backend` = `all` | `lazyppl` | `nphmc`                    (default `all`)

Environment: `JOBS` (concurrent chains, default = all CPU cores), `NSEEDS` (chains per run, default 10), `PYTHON` (default `python3`), `COUNT_OVERRIDE` (force every method to a given sample count; used by the smoke test).

### Parallelism

Every chain is an independent process, so they run in parallel across the CPU cores of the machine: up to `JOBS` chains at once, where `JOBS` defaults to the detected core count (`nproc`). Each Haskell chain is pinned to a single RTS capability (`+RTS -N1`) and each Python chain to a single BLAS/OpenMP thread, so `JOBS` chains occupy `JOBS` cores without oversubscription. Set `JOBS=4` to cap it, or `JOBS=1` for sequential runs. Per-chain stdout/stderr is captured under `run_logs/`, and the run reports how many chains (if any) failed.

Concurrent runs are safe: each chain writes its own uniquely-named output file and the examples share no mutable state.

## Smoke test (fast)

To check the whole **run → read → evaluate** pipeline without the full runs (≈11 CPU-hours in total), use `scripts/run_chains_test.sh`. It runs every model exactly as in the paper but with a tiny sample count (default 100) and few seeds (default 2), then reads the chains back and prints a lightweight per-method evaluation (`evaluate_test.py`):

```bash
./scripts/run_chains_test.sh                 # all models, count=100, 2 seeds, then evaluate
./scripts/run_chains_test.sh poly lazyppl    # just the Haskell poly chains
TEST_COUNT=200 NSEEDS=3 ./scripts/run_chains_test.sh walk
```

`evaluate_test.py` can also be run on its own against already-produced chains, e.g. `python3 evaluate_test.py --model geometric --count 1300`. It reports a model-appropriate sanity metric (geometric: TVD vs the analytic Geometric(0.2); walk: posterior mean/std of the start; gmm: mean number of components; poly: mean and modal degree). These are sanity checks, **not** a statistical reproduction: with ~100 samples the numbers are noisy. Use the full `scripts/run_chains.sh` + `NPHMC-comparison/reproduce_*.py` for the paper's results.

## What gets run

Each run produces `NSEEDS` chains (seeds `0 .. NSEEDS-1`).

| Model | Backend | Methods | Key hyperparameters |
|---|---|---|---|
| Geometric | lazyppl | lazyHMC1/2/3, lazyNUTS, lazyLMH | `count=1300` (lazyLMH `10000`), `eps=0.1` (lazyLMH `0.5`), `L=15` (lazyNUTS `5`), `p=0.2`, warmup 0 |
| Geometric | nphmc | NP-HMC | `L=15`, `eps=0.1`, `count=1300` |
| Walk | lazyppl | lazyHMC1/2/3, lazyNUTS, lazyLMH | `count=1300` (lazyLMH `20000`), `eps=0.1` (lazyLMH `0.5`), `L=5`, `dist_lim=10`, warmup 100 |
| Walk | nphmc | NP-HMC | `L=5`, `eps=0.1`, `count=1300`, warmup 100 |
| GMM | lazyppl | lazyHMC1/2, lazyNUTS, lazyLMH | `count=2000` (lazyLMH `40000`), `eps=0.05` (lazyNUTS/lazyLMH `0.1`/`0.5`), `L=20` (lazyNUTS `5`), warmup 0 |
| GMM | nphmc | NP-HMC | `L=20`, `eps=0.05`, `count=2000` |
| Poly | lazyppl | lazyHMC1, lazyNUTS, lazyLMH | `count=3000` (lazyLMH `10^6`), `eps=0.005` (lazyLMH `0.5`), `L=64` (lazyNUTS `6`), warmup 0 |
| Poly | nphmc | NP-HMC | `L=64`, `eps=0.005`, `count=3000` |

Output locations:
- lazyppl → `samples_produced/{walk,geom,gmmDCC,poly}/…json`
- nphmc   → `NPHMC-comparison/samples_produced/{walk,geom,gmm_DCC,poly_reg}/…pickle`

## Running with different hyperparameters

The sample count, step size, leapfrog steps, warm-up, etc. can all be changed. Every produced filename encodes the hyperparameters (e.g. `…__count1300_eps0.2_leapfrogsteps10_warmup100.json`), so different settings land in different files and never clobber each other.

### LazyPPL (Haskell): all hyperparameters are CLI flags

Run an executable directly from the repository root:

```bash
stack build                       # once
stack exec walk-exe -- --alg hmc --eps 0.2 --steps 10 --count 1300 --warmup 100 --dist 10 --seed 0
```

Omit `--seed` to run seeds `0..9`. Flags per executable:

| Executable | Flags |
|---|---|
| `walk-exe` | `--alg {hmc,hmcosc,hmcoriginal,nuts,lmh} --eps --steps --count --warmup --dist --seed` |
| `geometric-exe` | `--alg … --eps --steps --count --warmup --p --seed` |
| `gaussianmixturedcc-exe` | `--alg … --eps --steps --count --warmup --seed` |
| `poly-exe` | `--alg … --eps --steps --count --warmup --seed` |

All four executables take the same warm-up flag, `--warmup`, which appears as `_warmup<n>` in the filename.

**Step-size limit.** For `--alg hmc` and `--alg nuts` the step size must satisfy `eps < 2/3`: each iteration jitters it to a value in `[0.5*eps, 1.5*eps)`, and the corresponding momentum step size is only defined below 1, so larger values silently produce NaN trajectories. The paper values (at most 0.1) are far below the limit. (The GMM/Poly model hyperparameters `po_rate`, `dims`, the degree priors and the dataset are fixed in the source and read from the dataset files, not exposed as flags.)

To run a *custom sweep across cores*, edit the `hs …`/`py …` lines in the per-model functions of `scripts/run_chains.sh` and run it as usual; it still builds once and parallelizes over `JOBS`.

### NP-HMC (Python): all hyperparameters are CLI flags

Each `NPHMC-comparison/example_*.py` accepts `--seed`, `--count`, `--eps`, `--L` (leapfrog steps) and `--warmup`. Defaults are the paper values for that model, so omitting a flag reproduces the paper setting. From `NPHMC-comparison/`:

```bash
python3 example_walk.py --seed 0 --eps 0.2 --L 10 --warmup 100 --count 1300
```

| File | Defaults (eps, L, warmup, count) |
|---|---|
| `example_walk.py` | `0.1, 5, 100, 1300` (model `walk3`) |
| `example_geometric.py` | `0.1, 15, 0, 1300` (model `geometric3`) |
| `example_gmm_DCC.py` | `0.05, 20, 0, 2000` |
| `example_poly.py` | `0.005, 64, 0, 3000` |

### Evaluating a custom run

- **Quick sanity**: `evaluate_test.py` groups chains by their sample count, so use a distinct `--count` for the custom run (or clear old files first), then:

  ```bash
  python3 evaluate_test.py --model walk --count 1300
  ```

  It loads every chain of that count under the model's directories and prints the per-method metric (TVD / mean / #components / degree). Note it keys only on the count, so if two runs share a count but differ in `eps`/`L` it will pool them.

- **Full analysis**: `NPHMC-comparison/reproduce_<model>.py` loads the exact filenames listed in `NPHMC-comparison/paper_samples_<model>.txt`. To analyse a custom run, update the relevant line(s) in that list to the new filenames (they encode `eps`/`steps`/`count`/`warmup`), then `cd NPHMC-comparison && python3 reproduce_<model>.py`.

## Prerequisites

- **Haskell**: `stack` (the project pins `lts-18.27`). The first `stack build` compiles all dependencies and can take a long time.
- **Python**: the env used by the NP-HMC examples and the analysis scripts (`torch`, `numpyro`, `pandas`, `seaborn`, `ijson`, …).
- The dataset files the Haskell samplers read at startup already exist: `datasets/poly/…id_0.json` and `datasets/gmmDCC/…id0.json`. (An identical copy of the datasets is kept in `NPHMC-comparison/datasets/` for reference; the Python examples have the same data hardcoded and do not read these files.)

## Ground truth (not regenerated by default)

The walk and GMM analyses compare against a 10⁶-sample importance-sampling reference. These are shipped **compressed** and are decompressed automatically by `reproduce_walk.py` / `reproduce_gmm.py` on first use:
- `NPHMC-comparison/samples_produced/walk/walk_is_distlim_10_1000000.pickle.gz`
- `NPHMC-comparison/samples_produced/gmm_DCC/gmm_DCC_is_model_info_rate9_dims1_num5_std1p5_1000000.pickle.gz`

To regenerate the GMM reference, see the commented block at the end of `NPHMC-comparison/example_gmm_DCC.py`. (Geometric and Poly use analytic references, so they need no ground-truth file.)

These ground-truth files are the only sample files that must be kept; everything else under the `samples_produced/` directories is regenerated by `scripts/run_chains.sh` and can be deleted freely.
