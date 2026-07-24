from torch.distributions import Uniform, Normal
import time
import argparse

from useful_functions import *

from inferWoTruncInitialExt import run_inference_HMCWithoutTrunc_InitExt

from pplprior import ProbCtx, run_prob_prog

standard_normal = Normal(0,1)

def geometric(ctx: ProbCtx) -> int:
    """Describes a geometric distribution"""
    sample = ctx.sample(Uniform(0.0, 1.0), is_cont=False)
    ctx.constrain(sample, 0.0, 1.0)
    if sample < p:
        return 1
    else:
        return 1 + geometric(ctx)

def geometric2(ctx: ProbCtx) -> int:
    """Describes a geometric distribution"""
    sample = ctx.sample(standard_normal, is_cont=False)
    #ctx.constrain(sample, 0.0, 1.0)
    sample = standard_normal.cdf(sample)
    if sample < p:
        return 1
    else:
        return 1 + geometric2(ctx)
    

def geometric3(ctx: ProbCtx) -> int:
    """Describes a geometric distribution"""
    sample = ctx.sample(standard_normal, is_cont=True)
    #ctx.constrain(sample, 0.0, 1.0)
    sample = standard_normal.cdf(sample)
    if sample < p:
        return 1
    else:
        return 1 + geometric3(ctx)
    
def geometric_truncated(ctx: ProbCtx, t: int) -> int: 
    samples = ctx.sample_n(t, standard_normal, is_cont=True)
    samples = standard_normal.cdf(samples)
    count = 0
    for x in samples:
        count += 1
        if x < p:
            break
    return count
        
p = 0.2
model_hyperparam = {"p": p}
data_info = {}
model_info = {"model_hyperparam": model_hyperparam, "data_info": data_info}
count = 1300
models = {"geometric": geometric, "geometric2": geometric2, "geometric3": geometric3, "geom_trunc20": (lambda x: geometric_truncated(x, 20)), "geom_trunc40": (lambda x: geometric_truncated(x, 40)), "geom_trunc80": (lambda x: geometric_truncated(x, 80)), "geom_trunc60": (lambda x: geometric_truncated(x, 60)), "geom_trunc100": (lambda x: geometric_truncated(x, 100)), "geom_trunc120": (lambda x: geometric_truncated(x, 120)), "geom_trunc140": (lambda x: geometric_truncated(x, 140))}

def run_chains_paper(model_name, L, epsilon, burnin, rep: int):
    run_inference_HMCWithoutTrunc_InitExt(
        lambda trace: run_prob_prog(models[model_name], trace=trace),
        count=count,
        burnin=burnin,
        eps=epsilon,
        leapfrog_steps=L,
        name=f"geom/"+model_name+f"_"+dict_to_sorted_string(model_hyperparam)+f"-{rep}",
        seed=rep,
        model_info = model_info,
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=None,
                        help="override module sample count (for quick test runs)")
    parser.add_argument("--eps", type=float, default=0.1, help="HMC step size")
    parser.add_argument("--L", type=int, default=15, help="leapfrog steps")
    parser.add_argument("--warmup", type=int, default=0, help="warm-up samples discarded")
    args = parser.parse_args()
    seed = args.seed
    if args.count is not None:
        count = args.count
    repetitions = 10

    start = time.time()
        
    tasks = [(run_chains_paper, ("geometric3", args.L, args.eps, args.warmup, seed))]
    
    for func, args in tasks:
        func(*args)


        
    end = time.time()
    print(start, end, end-start)

