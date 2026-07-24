import math
import os
import multiprocessing  # used by the commented-out ground-truth regeneration block below
import json
import argparse

import torch
from torch.distributions import Normal, Poisson
from useful_functions import *
from itertools import chain  # used by the commented-out ground-truth regeneration block below

import pickle

from inferWoTruncInitialExt import run_inference_HMCWithoutTrunc_InitExt, importance_resample, importance_sample

from pplprior import ProbCtx, run_prob_prog



po_rate = 9
dims = 1
num_mixtures = 5
std = 1.5

def loglikelihoods(means, data, std):
    (K, d) = means.size()
    N = len(data)
    liks = Normal(means.view(1, K, d).expand(N, K, d), std).log_prob(
        data.view(N, 1, d).expand(N, K, d)
    )
    liks = torch.sum(liks, dim=2)
    return torch.logsumexp(liks, dim=1) - torch.log(torch.tensor(float(K)))


def loglikelihood(means, data, std):
    return torch.sum(loglikelihoods(means, data, std))



torch.manual_seed(0)

# The dataset (mixture means, training and test data) is loaded from
# datasets/ and is identical to the one the Haskell model reads
# (datasets/gmmDCC/ at the repo root). It was originally generated with
# uniformly spaced segment means and the sample_prior helper below; note that
# re-running that generation would NOT reproduce the shipped dataset (it may
# have used a different seed and/or torch version), which is why the dataset
# is a file.
with open("datasets/gmmDCC/dims1_num_mix5_po_rate9_std1.5_id0.json") as _f:
    _dataset = json.load(_f)

data_means = torch.tensor(_dataset[0])


def sample_prior(data_means, std, num_mixtures, num_samples):
    return torch.stack(
        [
            Normal(
                data_means[math.floor(torch.rand(()).item() * num_mixtures)],
                torch.tensor(std),
            ).sample(())
            for n in range(num_samples)
        ]
    )


training_data = torch.tensor(_dataset[1])
test_data = torch.tensor(_dataset[2])
standard_normal = Normal(0, 1)



def gmm(ctx: ProbCtx, K:int = None, po_rate = po_rate, std = std):
    """Gaussian Mixture Model from the paper"""
    if K == None:
        poisson = ctx.sample(dist=Poisson(po_rate, validate_args=False), is_cont=True)
        ctx.constrain(poisson, geq=0)
        K = math.floor(poisson.item()) + 1
    else: 
        K = K+1

    means = standard_normal.cdf(ctx.sample_n(K * dims, standard_normal, is_cont=True))
    means = means.reshape(K, dims) * 20/K + + 20/K *torch.tensor(range(K)).unsqueeze(1)
    #means = ctx.sample_n(K * dims, Uniform(0,1), is_cont=True)
    #means = means.reshape(K, dims) * 100
    lik = loglikelihood(means, training_data, std)
    ctx.score_log(lik)
    return means.tolist()


model_hyperparam = {"po_rate":po_rate , "dims": dims, "num_mix": num_mixtures, "std": std}
data_info = {"test_data": test_data,  "train_data": training_data, "data_means": data_means}
model_id = 0
model_info = {"model_hyperparam": model_hyperparam, "data_info": data_info, "model_id": model_id}
count = 2000


def run_chains_paper(L, epsilon, burnin, rep: int):
    run_inference_HMCWithoutTrunc_InitExt(
        lambda trace: run_prob_prog(gmm, trace=trace), 
        count=count,
        burnin=burnin,
        eps=epsilon,
        leapfrog_steps=L,
        name=f"gmm_DCC/gmmDCC_"+dict_to_sorted_string(model_hyperparam)+f"id{model_id}-{rep}", 
        seed=rep,
        model_info = model_info,  
    )

def run_is(count, po, sd):
    print("Generating importance samples as ground truth...")
    #ground_truth_count = 1000 * count * repetitions
    ground_truth_count = count
    #ground_truth_count = 0
    
    torch.manual_seed(0)
    weighted, samples = importance_resample(
        (lambda trace: run_prob_prog(lambda x: gmm(x, None, po_rate = po, std = sd), trace)),
        count=ground_truth_count,
    ) 
    os.makedirs("samples_produced/gmm_DCC", exist_ok=True)
    with open(f"samples_produced/gmm_DCC/gmm_DCC_is_model_info_rate{po}_dims{dims}_num{num_mixtures}_std"+str(sd).replace('.', 'p')+f"_{ground_truth_count}.pickle", "wb") as f:
        pickle.dump((weighted, samples, model_info), f)

def run_is2(count, po, sd, seed):
    print("Generating importance samples as ground truth...")
    #ground_truth_count = 1000 * count * repetitions
    ground_truth_count = count
    #ground_truth_count = 0
    
    torch.manual_seed(seed)
    print(test_data[:10])
    samples = list (importance_sample(
        (lambda trace: run_prob_prog(lambda x: gmm(x, None, po_rate = po, std = sd), trace)),
        count=ground_truth_count,
    ) )
    #with open(f"samples_produced/gmm_DCC/gmm_DCC_is_model_info_rate{po}_dims{dims}_num{num_mixtures}_std"+str(sd).replace('.', 'p')+f"_{ground_truth_count}_seed{seed}.pickle", "wb") as f:
        #pickle.dump((weighted, samples, model_info), f)
    return samples

def task(func, seed):
    return func(*seed)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=None,
                        help="override module sample count (for quick test runs)")
    parser.add_argument("--eps", type=float, default=0.05, help="HMC step size")
    parser.add_argument("--L", type=int, default=20, help="leapfrog steps")
    parser.add_argument("--warmup", type=int, default=0, help="warm-up samples discarded")
    args = parser.parse_args()
    seed = args.seed
    if args.count is not None:
        count = args.count
    
    print(f"True training LPPD: {loglikelihood(data_means, training_data, std)}")
    print(f"True test LPPD: {loglikelihood(data_means, test_data, std)}")

    # NP-HMC chains for the GMM experiment (paperNPHMC, eps=0.05, L=20, 2000 samples).
    tasks = [(run_chains_paper, (args.L, args.eps, args.warmup, seed))]

    for func, args in tasks:
        func(*args)

    # To regenerate the importance-sampling ground truth instead (10^6 samples,
    # produced once and reused by the analysis scripts), run the block below:
    #
    # count_is = 100000
    # tasks = [(run_is2, (count_is, po, sd, s)) for po in [9] for sd in [1.5] for s in range(10)]
    # with multiprocessing.Pool(processes=10) as pool:
    #     results = pool.starmap(task, tasks)
    # if results and not all(r is None for r in results):
    #     weighted_samples = list(chain.from_iterable(results))
    #     weighted, samples = importance_resample(
    #         (lambda trace: run_prob_prog(lambda x: gmm(x, None, po_rate=po_rate, std=std), trace)),
    #         count=count_is,
    #         weighted_samples=weighted_samples,
    #     )
    #     with open(f"samples_produced/gmm_DCC/gmm_DCC_is_model_info_rate{po_rate}_dims{dims}_num{num_mixtures}_std"+str(std).replace('.', 'p')+f"_{count_is*10}.pickle", "wb") as f:
    #         pickle.dump((weighted, samples, model_info), f)
