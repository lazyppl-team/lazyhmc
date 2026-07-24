import math
import os
import json
import argparse

import torch
from torch.distributions import Normal, Poisson
from useful_functions import *

import pickle

from inferWoTruncInitialExt import run_inference_HMCWithoutTrunc_InitExt, importance_resample

from pplprior import ProbCtx, run_prob_prog

torch.manual_seed(0)

n_train = 40
n_test = 25

x_low, x_high = -2, 2

# "True" data-generating polynomial
""" true_degree = 3
true_coeffs = torch.tensor([0.8, -1.2, 0.4, 0.9])  # length = true_degree + 1 """

true_degree = 5
#true_coeffs = torch.tensor([0.20, -0.80, 0.60, -0.25, 0.10, 0.06])

noise_std = 0.25

# The dataset is loaded from datasets/ and is identical to the one the
# Haskell models read (datasets/poly/ at the repo root). It was originally generated
# with sampling of the form commented below — note that re-running that code
# will NOT reproduce the shipped dataset (the generation may have used a
# different seed and/or torch version), which is why the dataset is a file:
#x_train = Uniform(x_low, x_high).sample((n_train,))
#x_test = Uniform(x_low, x_high).sample((n_test,))
with open("datasets/poly/poly_alpha0.0_coef_std0.5_min_degree1_noise_std0.25_po_rate4.0_true_degree5_id_0.json") as _f:
    _dataset = json.load(_f)

x_train = torch.tensor(_dataset[0])
x_test = torch.tensor(_dataset[2])
true_coeffs = torch.tensor(_dataset[4])

def poly_eval(x: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
    """
    Evaluate polynomial: sum_{j=0}^D coeffs[j] * x^j
    x: (N,)
    coeffs: (D+1,)
    returns: (N,)
    """
    D = coeffs.numel() - 1
    powers = torch.stack([x ** j for j in range(D + 1)], dim=1)  # (N, D+1)
    return powers @ coeffs  # (N,)


# y_train / y_test also come from the dataset file (same caveat as above —
# the commented generation would not reproduce them exactly):
#y_train = poly_eval(x_train, true_coeffs) + Normal(0.0, noise_std).sample((n_train,))
#y_test = poly_eval(x_test, true_coeffs) + Normal(0.0, noise_std).sample((n_test,))
y_train = torch.tensor(_dataset[1])
y_test = torch.tensor(_dataset[3])

# train-only standardization constants (computed once)
x_mean = x_train.mean()
x_std_train = x_train.std(unbiased=False)  
x_std_train = torch.clamp(x_std_train, min=1e-6)  

def loglikelihood_poly(coeffs: torch.Tensor, x: torch.Tensor, y: torch.Tensor, obs_std: float) -> torch.Tensor:
    mu = poly_eval(x, coeffs)
    return Normal(mu, obs_std).log_prob(y).sum()

# Poly reg model

po_rate = 4.0          # Poisson prior on (degree-1) or degree offset; see model below
#coef_std=float(os.environ.get("coef_std", 0.5))         # Normal prior std for coefficients
coef_std = 0.5
alpha = 0.0            # shrink rate with order: alpha = 0 no shrink
min_degree = 1         # enforce degree >= 1 by construction (degree = poisson + min_degree)

standard_normal = Normal(0.0, 1.0)

def polynomial_regression(ctx: ProbCtx, degree: int = None):
    """
    Polynomial regression with:
      degree ~ Poisson(po_rate) + min_degree   (if degree is None)
      coeffs_j ~ Normal(0, coef_std)
      y_i ~ Normal(poly(x_i; coeffs), noise_std)

    Returns coefficients as a Python list (for logging / pickling consistency).
    """
    if degree is None:
        # sample non-negative integer from Poisson, then shift so degree >= min_degree
        k = ctx.sample(dist=Poisson(po_rate, validate_args=False), is_cont=True)
        ctx.constrain(k, geq=0)
        D = int(math.floor(k.item())) + int(min_degree)
    else:
        D = int(degree)

    # standardize x inside the model (using TRAIN stats)
    x_train_std = (x_train - x_mean) / x_std_train

    # sample coefficients with decreasing std by order
    #coeffs = ctx.sample_n(D + 1, Normal(0.0, coef_std), is_cont=True)
    # sd_j = coef_std * (j+1)^(-alpha)
    coeffs_list = []
    for j in range(D+1):
        sd_j = coef_std*((j+1)**(-alpha))
        bj = ctx.sample(dist=Normal(0.0, sd_j), is_cont = True)
        coeffs_list.append(bj)

    coeffs = torch.stack(coeffs_list)

    # likelihood on training data
    mu = poly_eval(x_train_std, coeffs)
    lik = Normal(mu, noise_std).log_prob(y_train).sum()
    ctx.score_log(lik)
    return coeffs.tolist()

model_hyperparam = {
    "po_rate": po_rate,
    "coef_std": coef_std,
    "alpha": alpha,
    "noise_std": noise_std,
    "min_degree": min_degree,
    "true_degree": true_degree,
}

data_info = {
    "x_train": x_train,
    "y_train": y_train,
    "x_test": x_test,
    "y_test": y_test,
    "true_degree": torch.tensor(true_degree),
    "true_coeffs": true_coeffs,
    "x_range": torch.tensor([x_low, x_high])
}

model_id = 0
model_info = {"model_hyperparam": model_hyperparam, "data_info": data_info, "model_id": model_id}

count = 3000


def run_chains_paper(L, epsilon, burnin, rep: int):
    run_inference_HMCWithoutTrunc_InitExt(
        lambda trace: run_prob_prog(polynomial_regression, trace=trace),
        count=count,
        burnin=burnin,
        eps=epsilon,
        leapfrog_steps=L,
        name=f"poly_reg/polyCont_"
             + dict_to_sorted_string(model_hyperparam)
             + f"id{model_id}-{rep}",
        seed=rep,
        model_info=model_info,
    )


def run_is(count_is: int):
    print("Generating importance samples as ground truth...")
    torch.manual_seed(0)
    weighted, samples = importance_resample(
        (lambda trace: run_prob_prog(polynomial_regression, trace)),
        count=count_is,
    )
    out = f"samples_produced/poly_reg/poly_is_{dict_to_sorted_string(model_hyperparam)}_id{model_id}_{count_is}.pickle"
    with open(out, "wb") as f:
        pickle.dump((weighted, samples, model_info), f)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=None,
                        help="override module sample count (for quick test runs)")
    parser.add_argument("--eps", type=float, default=0.005, help="HMC step size")
    parser.add_argument("--L", type=int, default=64, help="leapfrog steps")
    parser.add_argument("--warmup", type=int, default=0, help="warm-up samples discarded")
    args = parser.parse_args()

    seed = args.seed
    if args.count is not None:
        count = args.count
    # Useful sanity checks (true model likelihoods under the data generating coeffs)
    print(f"Train loglik under true coeffs: {loglikelihood_poly(true_coeffs, x_train, y_train, noise_std)}")
    print(f"Test  loglik under true coeffs: {loglikelihood_poly(true_coeffs, x_test, y_test, noise_std)}")

    count_is = 100000

    tasks = [(run_chains_paper, (args.L, args.eps, args.warmup, seed))]
    os.makedirs("samples_produced/poly_reg", exist_ok=True)
    
    for func, args in tasks:
        func(*args)

