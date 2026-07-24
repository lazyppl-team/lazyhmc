#!/usr/bin/env bash
#
# run_chains.sh — generate the MCMC sample chains for the LazyHMC paper.
#
# This drives the two existing samplers and writes the per-chain sample files
# that the analysis scripts (NPHMC-comparison/reproduce_*.py) consume:
#
#   * lazyppl   — the Haskell LazyPPL extension (lazyHMC1/2/3, lazyNUTS, lazyLMH)
#   * nphmc     — the Python NP-HMC baseline   (paperNPHMC, labelled "NP-HMC")
#
# Each chain is an independent process, so they are run in parallel across the
# CPU cores available on the machine. The number
# of concurrent chains is JOBS (default: auto-detected core count). Each Haskell
# chain is pinned to one RTS capability (+RTS -N1) and each Python chain to one
# BLAS/OpenMP thread, so JOBS chains fill JOBS cores without oversubscription.
#
# It does NOT regenerate the importance-sampling ground truth (walk + gmm):
# those 10^6-sample files already exist under samples_produced/ and are reused
# by the analysis. See REPRODUCE_CHAINS.md for how to regenerate them.
#
# Usage:
#   ./scripts/run_chains.sh [model] [backend]
#     model    = all | walk | geometric | gmm | poly      (default: all)
#     backend  = all | lazyppl | nphmc                     (default: all)
#
#   JOBS=<n>   number of chains to run concurrently (default: all CPU cores).
#   NSEEDS=10  number of seeds/chains per run (paper uses 10).
#   PYTHON=python3   interpreter used for the NP-HMC examples.
#   COUNT_OVERRIDE=<n>   force every method to <n> samples (used by run_chains_test.sh).
#
# Per-chain stdout/stderr is captured under run_logs/.
#
# Examples:
#   ./scripts/run_chains.sh                 # everything, all cores
#   ./scripts/run_chains.sh walk            # walk: lazyppl + nphmc
#   ./scripts/run_chains.sh poly lazyppl    # only the Haskell poly chains
#   JOBS=4 ./scripts/run_chains.sh          # cap at 4 concurrent chains
#
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAZYPPL="$ROOT"
NPHMC="$ROOT/NPHMC-comparison"
LOGDIR="$ROOT/run_logs"

MODEL="${1:-all}"
BACKEND="${2:-all}"
NSEEDS="${NSEEDS:-10}"
PY="${PYTHON:-python3}"

hr()  { printf -- '------------------------------------------------------------\n'; }
log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

# Number of CPU cores available (Linux: nproc; macOS: sysctl; portable fallback).
detect_cores() {
  if command -v nproc >/dev/null 2>&1; then nproc
  elif getconf _NPROCESSORS_ONLN >/dev/null 2>&1; then getconf _NPROCESSORS_ONLN
  elif command -v sysctl >/dev/null 2>&1; then sysctl -n hw.ncpu
  else echo 1; fi
}
JOBS="${JOBS:-$(detect_cores)}"
case "$JOBS" in ''|*[!0-9]*) JOBS=1;; esac
[ "$JOBS" -lt 1 ] && JOBS=1

mkdir -p "$LOGDIR"
FAILDIR="$(mktemp -d)"
trap 'rm -rf "$FAILDIR"' EXIT

# Block until fewer than JOBS background chains are running.
throttle() { while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 0.2; done; }

# Sample count: COUNT_OVERRIDE if set, else the per-method paper count ($1).
cnt() { if [ -n "${COUNT_OVERRIDE:-}" ]; then echo "$COUNT_OVERRIDE"; else echo "$1"; fi; }

# One Haskell chain (run in the background). cwd must be $LAZYPPL so the relative
# dataset/output paths resolve; +RTS -N1 keeps each process on a single core.
hs_job() {
  local exe="$1" s="$2"; shift 2
  local log="$LOGDIR/${exe}-seed${s}-$(printf '%s' "$*" | sed 's/[^A-Za-z0-9]/_/g').log"
  if ( cd "$LAZYPPL" && stack exec "$exe" -- +RTS -N1 -RTS --seed "$s" "$@" ) >"$log" 2>&1; then
    log "ok   lazyppl $exe seed $s [$*]"
  else
    : > "$(mktemp "$FAILDIR/fail.XXXXXX")"
    log "FAIL lazyppl $exe seed $s [$*]  (log: ${log#"$ROOT"/})"
  fi
}

# One Python NP-HMC chain (run in the background). One BLAS/OMP thread per
# process so JOBS processes do not oversubscribe the cores.
py_job() {
  local script="$1" s="$2"; shift 2
  local log="$LOGDIR/$(basename "$script" .py)-seed${s}.log"
  if ( cd "$NPHMC" && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
         "$PY" "$script" --seed "$s" ${COUNT_OVERRIDE:+--count $COUNT_OVERRIDE} "$@" ) >"$log" 2>&1; then
    log "ok   nphmc $script seed $s"
  else
    : > "$(mktemp "$FAILDIR/fail.XXXXXX")"
    log "FAIL nphmc $script seed $s  (log: ${log#"$ROOT"/})"
  fi
}

# Queue all seeds of a Haskell executable / Python example onto the job pool.
hs() {
  local exe="$1"; shift
  local s
  for s in $(seq 0 $((NSEEDS - 1))); do throttle; hs_job "$exe" "$s" "$@" & done
}
py() {
  local script="$1"; shift
  local s
  for s in $(seq 0 $((NSEEDS - 1))); do throttle; py_job "$script" "$s" "$@" & done
}

want_model()   { [ "$MODEL" = "all" ] || [ "$MODEL" = "$1" ]; }
want_backend() { [ "$BACKEND" = "all" ] || [ "$BACKEND" = "$1" ]; }

# ---------------------------------------------------------------------------
# Per-model chains. Hyperparameters match the figures in the LazyHMC paper (Sec. 6) and
# the file lists in NPHMC-comparison/paper_samples_*.txt.
# Note: all four executables take --warmup as the warm-up flag (unified from
# the former --warmup; the on-disk filenames all say "_warmup").
# ---------------------------------------------------------------------------

walk_lazyppl() {        # dist_lim 10, 1300 samples (20000 for lazyLMH), warmup 100
  hs walk-exe --alg hmc          --eps 0.1 --steps 5  --count "$(cnt 1300)"  --warmup 100 --dist 10
  hs walk-exe --alg hmcosc       --eps 0.1 --steps 5  --count "$(cnt 1300)"  --warmup 100 --dist 10
  hs walk-exe --alg hmcoriginal  --eps 0.1 --steps 5  --count "$(cnt 1300)"  --warmup 100 --dist 10
  hs walk-exe --alg nuts         --eps 0.1 --steps 5  --count "$(cnt 1300)"  --warmup 100 --dist 10
  hs walk-exe --alg lmh          --eps 0.5 --steps 10 --count "$(cnt 20000)" --warmup 0   --dist 10
}
walk_nphmc() { py example_walk.py; }   # run_chains_paper("walk3", L=5, eps=0.1, warmup=100)

geometric_lazyppl() {   # p 0.2, 1300 samples (10000 for lazyLMH), warmup 0
  hs geometric-exe --alg hmc          --eps 0.1 --steps 15 --count "$(cnt 1300)"  --warmup 0 --p 0.2
  hs geometric-exe --alg hmcosc       --eps 0.1 --steps 15 --count "$(cnt 1300)"  --warmup 0 --p 0.2
  hs geometric-exe --alg hmcoriginal  --eps 0.1 --steps 15 --count "$(cnt 1300)"  --warmup 0 --p 0.2
  hs geometric-exe --alg nuts         --eps 0.1 --steps 5  --count "$(cnt 1300)"  --warmup 0 --p 0.2
  hs geometric-exe --alg lmh          --eps 0.5 --steps 10 --count "$(cnt 10000)" --warmup 0 --p 0.2
}
geometric_nphmc() { py example_geometric.py; }   # run_chains_paper("geometric3", L=15, eps=0.1)

gmm_lazyppl() {         # Poisson(9)+1, 2000 samples (40000 for lazyLMH), warmup 0
  hs gaussianmixturedcc-exe --alg hmc    --eps 0.05 --steps 20 --count "$(cnt 2000)"  --warmup 0
  hs gaussianmixturedcc-exe --alg hmcosc --eps 0.05 --steps 20 --count "$(cnt 2000)"  --warmup 0
  hs gaussianmixturedcc-exe --alg nuts   --eps 0.1  --steps 5  --count "$(cnt 2000)"  --warmup 0
  hs gaussianmixturedcc-exe --alg lmh    --eps 0.5  --steps 10 --count "$(cnt 40000)" --warmup 0
}
gmm_nphmc() { py example_gmm_DCC.py; }   # run_chains_paper(L=20, eps=0.05)

poly_lazyppl() {        # Poisson(4)+1, 3000 samples (10^6 for lazyLMH), warmup 0
  hs poly-exe --alg hmc  --eps 0.005 --steps 64 --count "$(cnt 3000)"    --warmup 0
  hs poly-exe --alg nuts --eps 0.005 --steps 6  --count "$(cnt 3000)"    --warmup 0
  hs poly-exe --alg lmh  --eps 0.5   --steps 10 --count "$(cnt 1000000)" --warmup 0
}
poly_nphmc() { py example_poly.py; }   # run_chains_paper(L=64, eps=0.005)

# ---------------------------------------------------------------------------

log "model=$MODEL backend=$BACKEND seeds=0..$((NSEEDS - 1)) jobs=$JOBS (cores)"

# Build the Haskell project once (the first build compiles all dependencies and
# can take a long time). Must finish before any parallel `stack exec`.
if want_backend lazyppl; then
  hr; log "Building LazyPPL (stack build) ..."
  if ! ( cd "$LAZYPPL" && stack build ); then
    log "ERROR: stack build failed — cannot run the Haskell chains."; exit 1
  fi
fi

for m in walk geometric gmm poly; do
  want_model "$m" || continue
  if want_backend lazyppl; then hr; log "=== ${m}: queue lazyppl chains ==="; "${m}_lazyppl"; fi
  if want_backend nphmc;   then hr; log "=== ${m}: queue NP-HMC chains ===";  "${m}_nphmc";   fi
done

wait   # let all queued chains finish
FAILS="$(find "$FAILDIR" -type f | wc -l | tr -d ' ')"

hr
if [ "$FAILS" -eq 0 ]; then
  log "Done. All chains completed. Analyse with: cd NPHMC-comparison && python3 reproduce_<model>.py"
else
  log "Done with $FAILS failed chain(s) — see the FAIL lines above and run_logs/."
  exit 1
fi
