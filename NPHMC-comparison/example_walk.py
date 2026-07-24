import pickle  # used by the commented-out ground-truth regeneration block below
import torch
import os  # used by the commented-out ground-truth regeneration block below
import time
import argparse

from torch.distributions import Normal, Uniform

from useful_functions import *

from inferWoTruncInitialExt import run_inference_HMCWithoutTrunc_InitExt

from pplprior import ProbCtx, run_prob_prog


def walk_model(ctx: ProbCtx) -> float:
    """Random walk model.

    Mak et al. (2020): Densities of almost-surely terminating probabilistic programs are differentiable almost everywhere.
    """
    distance = torch.tensor(0.0, requires_grad=True)
    start = ctx.sample(Uniform(0, 3), is_cont=False)
    position = start
    while position > 0 and distance < distance_limit:
        step = ctx.sample(Uniform(-1, 1), is_cont=False)
        distance = distance + torch.abs(step)
        position = position + step
    ctx.observe(distance, Normal(1.1, 0.1))
    return start.item()

def walk_model2(ctx: ProbCtx) -> float:
    #the uniform samples are transformed from normal samples
    distance = torch.tensor(0.0, requires_grad=True)
    start = ctx.sample(Normal(0,1), is_cont=False)
    start = 3 * Normal(0,1).cdf(start)
    position = start
    while position > 0 and distance < distance_limit:
        step = ctx.sample(Normal(0, 1), is_cont = False)
        step = 2* Normal(0,1).cdf(step) - 1
        distance = distance + torch.abs(step)
        position = position + step
    ctx.observe(distance, Normal(1.1, 0.1))
    return start.item()

def walk_model3(ctx: ProbCtx) -> float:
    #the uniform samples are transformed from normal samples and we mark them as continuous
    distance = torch.tensor(0.0, requires_grad=True)
    start = ctx.sample(Normal(0,1), is_cont=True)
    start = 3 * Normal(0,1).cdf(start)
    position = start
    while position > 0 and distance < distance_limit:
        step = ctx.sample(Normal(0, 1), is_cont = True)
        step = 2* Normal(0,1).cdf(step) - 1
        distance = distance + torch.abs(step)
        position = position + step
    ctx.observe(distance, Normal(1.1, 0.1))
    return start.item()


distance_limit = 10
model_hyperparam = {"dist_lim": distance_limit}
data_info = {}
model_info = {"model_hyperparam": model_hyperparam, "data_info": data_info}
count = 1300
models = {"walk": walk_model, "walk2": walk_model2, "walk3": walk_model3}

def run_chains_paper(model_name, L, epsilon, burnin, rep: int):
    run_inference_HMCWithoutTrunc_InitExt(
        lambda trace: run_prob_prog(models[model_name], trace=trace),
        count=count,
        burnin=burnin,
        eps=epsilon,
        leapfrog_steps=L,
        name=f"walk/{model_name}_"+dict_to_sorted_string(model_hyperparam)+f"-{rep}",
        seed=rep,
        model_info=model_info,
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=None,
                        help="override module sample count (for quick test runs)")
    parser.add_argument("--eps", type=float, default=0.1, help="HMC step size")
    parser.add_argument("--L", type=int, default=5, help="leapfrog steps")
    parser.add_argument("--warmup", type=int, default=100, help="warm-up samples discarded")
    args = parser.parse_args()

    seed = args.seed
    if args.count is not None:
        count = args.count

    start = time.time()
    
    tasks = [(run_chains_paper, ("walk3", args.L, args.eps, args.warmup, seed))]

    for func, args in tasks:
        func(*args)

    end = time.time()
    print(start, end, end-start)
            
    """  print("Generating importance samples as ground truth...")
    #ground_truth_count = 1000 * count * repetitions
    ground_truth_count = 1000000
    torch.manual_seed(0)
    weighted, samples = importance_resample(
        (lambda trace: run_prob_prog(walk_model, trace)),
        count=ground_truth_count,
    ) 
    os.makedirs("samples_produced/walk", exist_ok=True)
    with open(f"samples_produced/walk/walk_is_distlim_{distance_limit}_{ground_truth_count}.pickle", "wb") as f:
        pickle.dump((weighted, samples), f) """

    