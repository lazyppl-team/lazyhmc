import math
import os
import pickle
import time
from typing import Callable, Iterator, List, Tuple
import numpy as np
import torch
from torch.distributions import Uniform, Laplace, Normal
from tqdm import tqdm
from copy import deepcopy

from pplprior import ProbRun, T

torch.manual_seed(0)  # makes executions deterministic
torch.set_printoptions(precision=10)  # more precise printing for debugging

"""Modified version of the orignal implementation of NP-HMC: 
 -- this version is close to the one presented in the paper where:
 -- no truncation is done throughout the leapfrog steps
 -- extensions are made from the initial trace 
"""
standard_normal = Normal(0,1)

class State:
    """Describes a state in phase space (position q, momentum p) for NP-DHMC

    The field `is_cont` stores which variables are continuous.
    """

    def __init__(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        is_cont: torch.Tensor,
    ) -> None:
        self.q = q
        """position"""
        self.p = p
        """momentum"""
        self.is_cont = is_cont
        """is_cont[i] == True if the density function is continuous in coordinate i.

        If a branch (if-statement) in a program depends on self.q[i], it is discontinuous and is_cont[i] == False."""

    def kinetic_energy(self) -> torch.Tensor:
        """Computes the kinetic energy of the particle.

        In discontinuous HMC, discontinuous coordinates use Laplace momentum, not Gaussian momentum."""
        gaussian = self.p * self.is_cont
        laplace = self.p * ~self.is_cont
        return gaussian.dot(gaussian) / 2 + torch.sum(torch.abs(laplace))



def coord_integrator(
    run_prog: Callable[[torch.Tensor], ProbRun[T]],
    i: int,
    t: float,
    eps: float,
    state: State,
    state_0: State,
    result: ProbRun,
) -> ProbRun[T]:
    """Coordinate integrator adapted from discontinuous HMC.

    For NP-DHMC, it also has to deal with possible changes in dimension."""
    U = -result.log_weight
    q = state.q.clone().detach()
    p = state.p.clone().detach()
    q[i] += eps * torch.sign(state.p[i])
    new_result = run_prog(q)
    is_cont = new_result.is_cont.clone().detach()
    N2 = new_result.len
    while N2 > len(q):
        #extend the intial trace and momentum and then compute the extension of the current trace and momentum 
        q0_padding = standard_normal.sample([1])
        state_0.q = torch.cat((state_0.q, q0_padding))
        is_cont = new_result.is_cont[:(len(q)+1)].clone().detach()
        state_0.is_cont = torch.cat((state_0.is_cont, is_cont[len(q):(len(q)+1)]))
        gauss = Normal(0, 1).sample([1])
        laplace = Laplace(0, 1).sample([1])
        p_padding = gauss * is_cont[len(q):(len(q)+1)] + laplace * ~is_cont[len(q):(len(q)+1)]
        p = torch.cat((p, p_padding))
        state_0.p = torch.cat((state_0.p, p_padding))
        q_padding = (
                state_0.q[len(q):(len(q)+1)].clone().detach()
                + t * state_0.p[len(q):(len(q)+1)] * is_cont[len(q):(len(q)+1)]
                + t * torch.sign(state_0.p[len(q):(len(q)+1)]) * ~is_cont[len(q):(len(q)+1)]
            )
        q = torch.cat((q, q_padding))
        new_result = run_prog(q)
        N2 = new_result.len
    
    state.p = p   
    new_U = -new_result.log_weight.item()
    delta_U = new_U - U 
    if not math.isfinite(new_U) or torch.abs(state.p[i]) <= delta_U:
        state.p[i] = -state.p[i]
        state.q = torch.cat((state.q, q[len(state.q):]))
        state.is_cont = torch.cat((state.is_cont, is_cont[len(state.is_cont):]))

    else:
        state.p[i] -= torch.sign(state.p[i]) * delta_U
        state.q = q
        state.is_cont = new_result.is_cont.clone().detach()
        result = new_result
    assert len(state.p) == len(state_0.p)
    assert len(state.p) == len(state.q)
    assert len(state.is_cont) == len(state.p)
    assert len(state_0.is_cont) == len(state_0.p)
    assert len(state_0.p) == len(state_0.q)
    return result


def integrator_step(
    run_prog: Callable[[torch.Tensor], ProbRun[T]],
    t: float,
    eps: float,
    state: State,
    state_0: State,
) -> ProbRun[T]:
    """Performs one integrator step (called "leapfrog step" in standard HMC)."""
    result = run_prog(state.q)
    # first half of leapfrog step for continuous variables:
    state.p = state.p - eps / 2 * result.gradU() * state.is_cont
    state.q = state.q + eps / 2 * state.p * state.is_cont
    result = run_prog(state.q)
    #is_cont = new_result.is_cont.clone().detach()
    # Integrate the discontinuous coordinates in a random order:
    disc_indices = torch.flatten(torch.nonzero(~state.is_cont, as_tuple=False))
    perm = torch.randperm(len(disc_indices))
    disc_indices_permuted = disc_indices[perm]
    for j in disc_indices_permuted:
        if j >= len(state.q):
            continue  # out-of-bounds can happen if q changes length during the loop
        result = coord_integrator(
            run_prog, int(j.item()), t, eps, state, state_0, result
        )
    # second half of leapfrog step for continuous variables
    state.q = state.q + eps / 2 * state.p * state.is_cont
    q = state.q
    p = state.p
    new_result = run_prog(state.q)
    N2 = new_result.len
    while N2 > len(q):
        q0_padding = standard_normal.sample([1])
        state_0.q = torch.cat((state_0.q, q0_padding))
        is_cont = new_result.is_cont[:(len(q)+1)].clone().detach()
        state_0.is_cont = torch.cat((state_0.is_cont, is_cont[len(q):(len(q)+1)]))
        gauss = Normal(0, 1).sample([1])
        laplace = Laplace(0, 1).sample([1])
        p_padding = gauss * is_cont[len(q):(len(q)+1)] + laplace * ~is_cont[len(q):(len(q)+1)]
        p = torch.cat((p, p_padding))
        state_0.p = torch.cat((state_0.p, p_padding))
        q_padding = (
                state_0.q[len(q):(len(q)+1)].clone().detach()
                + t * state_0.p[len(q):(len(q)+1)] * is_cont[len(q):(len(q)+1)]
                + t * torch.sign(state_0.p[len(q):(len(q)+1)]) * ~is_cont[len(q):(len(q)+1)]
            )
        q = torch.cat((q, q_padding))
        new_result = run_prog(q)
        N2 = new_result.len
    state.q = q
    state.p = p
    result = new_result
    state.is_cont = new_result.is_cont.clone().detach()
    state.p = state.p - eps / 2 * result.gradU() * state.is_cont
    return result


def np_dhmc_woTrunc_initExt(
    run_prog: Callable[[torch.Tensor], ProbRun[T]],
    count: int,
    leapfrog_steps: int,
    eps: float,
    burnin: int = None,
    **kwargs
) -> List[T]:
    """Samples from a probabilistic program using NP-DHMC.

    Args:
        run_prog (Callable[[torch.Tensor], ProbRun[T]]): runs the probabilistic program on a trace.
        count (int, optional): the desired number of samples. Defaults to 10_000.
        burnin (int): number of samples to discard at the start. Defaults to `count // 10`.
        leapfrog_steps (int): number of leapfrog steps the integrator performs.
        eps (float): the step size of the leapfrog steps.

    Returns:
        List[T]: list of samples
    """
    if burnin is None:
        burnin = 0
    final_samples = []
    log_weights = []
    result = run_prog(torch.tensor([]))
    U = -result.log_weight
    q = result.samples.clone().detach()
    is_cont = result.is_cont.clone().detach()
    count += burnin
    accept_count = 0

    dt = eps
    #dt = find_reasonable_epsilon(run_prog, q)
    delta = 0.65
    mu = np.log(10*dt)
    dt_avg = 1
    log_dt_avg = np.exp(dt_avg)
    H = 0
    gamma = 0.05
    t = 10
    k = 0.75
    m_adapt = count/2

    for m in tqdm(range(count), disable=None):
        N = len(q)
        dt = ((torch.rand(()) + 0.5) * eps).item()
        gaussian = Normal(0, 1).sample([N]) * is_cont
        laplace = Laplace(0, 1).sample([N]) * ~is_cont
        p = gaussian + laplace
        state_0 = State(q, p, is_cont)
        state = State(q, p, is_cont)
        prev_res = result
        for step in range(leapfrog_steps):
            if not math.isfinite(result.log_weight.item()):
                break
            result = integrator_step(run_prog, (1+step) * dt, dt, state, state_0)
        # Note that the acceptance probability differs from the paper in the following way:
        # In the implementation, we can have other continuous distributions than
        # just normal distributions.
        # We treat `x = sample(D)` as `x = sample(normal); score(pdf_D(x) / pdf_normal(x));`.
        # this means that the `w(q) * pdfnormal(q)` in the acceptance probability just becomes
        # `w(q) * pdf_D(q) = weight(q)`
        # because the weight in the implementation includes the prior.
        # (`w` refers to the weight as defined in the paper and
        # `weight` to the weight as used in the implementation.)
        # Similarly
        #   w(q0 after extension) * pdfnormal(q0 after extension)
        # = w(q0 before extension) * pdfnormal(q0 before extension) * pdfnormal(extended part of q0)
        # = weight(q0 before extensions) * pdfnormal(extended part of q0)
        # For this reason, we add the factor pdfnormal(extended part of q0) in U_0 below.
        
        """ m = max(prev_res.len, result.len)
        state_0.q = state_0.q[:m]
        state_0.p = state_0.p[:m]
        state.q = state.q[:m]
        state.p = state.p[:m]
        state_0.is_cont = state_0.is_cont[:m]
        state.is_cont = state.is_cont[:m] """

        N = prev_res.len
        N2 = result.len

        K_0 = state_0.kinetic_energy()
        U_0 = -prev_res.log_weight - torch.sum(standard_normal.log_prob(state_0.q[N:]))
        K = state.kinetic_energy() 
        U = -result.log_weight - torch.sum(standard_normal.log_prob(state.q[N2:]))
        
       
        """ if m < burnin and (U.item() != math.inf) and result.log_weight > prev_res.log_weight: 
            q = state.q[:N2]
            is_cont = state.is_cont[:N2]
            accept_count += 1
            final_samples.append(result.value) """
        if m < burnin: 
            accept_prob = torch.exp(U_0 - U)
        else: 
            accept_prob = torch.exp(U_0 + K_0 - U - K)
        if U.item() != math.inf and torch.rand(()) < accept_prob:
            q = state.q[:N2]
            is_cont = state.is_cont[:N2]
            accept_count += 1
            final_samples.append(result.value)
            log_weights.append(result.log_weight.item())
        else:
            result = prev_res
            final_samples.append(prev_res.value)
            log_weights.append(prev_res.log_weight.item())

        """ if accept_prob > 1:
            accept_prob = 1
        else:
            accept_prob = accept_prob.item()
        if m + 1 < m_adapt: 
            H = (1-1/(m + 1 + t)) * H + (1/(m + 1 + t))*(delta-accept_prob)
            print(f"{H=}")
            #dt = math.exp(mu - (math.sqrt(m + 1)/gamma)*H)
            dt = np.exp(mu - ((np.sqrt(m + 1))/gamma)*H)
            print(f"{dt=}")
            #dt_avg = math.exp(((1+m)**(-k)) * math.exp(dt) + (1-((1+m)**(-k))) * math.exp(dt_avg))
            #log_dt_avg = ((1+m)**(-k)) * math.log(dt) + (1-((1+m)**(-k))) * log_dt_avg
            log_dt_avg = ((1+m)**(-k)) * np.log(dt) + (1-((1+m)**(-k))) * log_dt_avg
            print(f"{log_dt_avg=}")
        else:
            #dt = math.exp(log_dt_avg)
            dt = np.exp(log_dt_avg)
        print(f"{m=}  {dt=}") """

    count = len(final_samples)
    print(f"acceptance ratio: {accept_count / count * 100}%")
    return final_samples[burnin:], log_weights[burnin:], accept_count / count * 100

def find_reasonable_epsilon(
    run_prog: Callable[[torch.Tensor], ProbRun[T]], 
    q: torch.Tensor
) -> float:
    epsilon = 1
    result = run_prog(q)
    is_cont = result.is_cont.clone().detach()
    N = len(q)
    gaussian = Normal(0, 1).sample([N]) * is_cont
    laplace = Laplace(0, 1).sample([N]) * ~is_cont
    p = gaussian + laplace
    state_0 = State(q.clone().detach(), p, is_cont.clone().detach())
    state = State(q.clone().detach(), p, is_cont.clone().detach())
    prev_res = result
    result = integrator_step(run_prog, 0, epsilon, state, state_0)

    K_0 = state_0.kinetic_energy()
    N = prev_res.len
    N2 = result.len
    U_0 = -prev_res.log_weight - torch.sum(standard_normal.log_prob(state_0.q[N:]))
    K = state.kinetic_energy() 
    U = -result.log_weight - torch.sum(standard_normal.log_prob(state.q[N2:]))

    accept_prob = torch.exp(U_0 + K_0 - U - K)
    a = 1 if accept_prob > 0.5 else -1
    step = 1
    while accept_prob**a > 2**(-a):
        if not math.isfinite(result.log_weight.item()):
            break
        epsilon = (2**a) * epsilon
        state_0 = State(q.clone().detach(), p, is_cont.clone().detach())
        state = State(q.clone().detach(), p, is_cont.clone().detach())
        result= integrator_step(run_prog, 0, epsilon, state, state_0)
        
        K_0 = state_0.kinetic_energy()
        N = prev_res.len
        N2 = result.len
        U_0 = -prev_res.log_weight - torch.sum(standard_normal.log_prob(state_0.q[N:]))
        K = state.kinetic_energy() 
        U = -result.log_weight - torch.sum(standard_normal.log_prob(state.q[N2:]))
        
        print(f"{U_0 =} {K_0 = } {U = } {K = } {prev_res.log_weight = } {result.log_weight =} {U_0 + K_0 - U - K}")

        accept_prob = torch.exp(U_0 + K_0 - U - K)
        step = step + 1
        print(f"{step =} {accept_prob =} {a=} {epsilon=}")
    return epsilon


def run_inference_HMCWithoutTrunc_InitExt(
    run_prog: Callable[[torch.Tensor], ProbRun[T]],
    name: str,
    count: int,
    eps: float,
    leapfrog_steps: int,
    burnin: int = None,
    seed: int = None,
    **kwargs,
) -> dict:
    """Runs importance sampling and NP-DHMC, then saves the samples to a .pickle file.

    The file is located in the `samples_produced/` folder.

    Note: This is not needed to reproduce the results, but hopefully makes the code easier to understand.
    """
    metadata = deepcopy(locals())
    del metadata['run_prog']
    del metadata['name']
    del metadata['seed']
    del metadata['kwargs']
    #del metadata['q']
    metadata['alg'] = 'paperNPHMC'
    samples = {}
    samples["metadata"] = metadata
    filename = f"{name}_paper_nphmc__count{count}_eps{eps}_leapfrogsteps{leapfrog_steps}_warmup{burnin}"
    
    print(filename)
    def run(sampler: Callable) -> dict:
        if seed is not None:
            torch.manual_seed(seed)
        start = time.time()
        results, log_weights, acc_ratio = sampler()
        stop = time.time()
        elapsed = stop - start
        return {
            "time": elapsed,
            "samples": results,
            "log_weights": log_weights, 
            "acc_ratio": acc_ratio
        }

    adjusted_count = count * leapfrog_steps
    print("Running paperNP-DHMC...")
    samples["paperNPHMC"] = run(
        lambda: np_dhmc_woTrunc_initExt(
            run_prog,
            count=count,
            eps=eps,
            leapfrog_steps=leapfrog_steps,
            burnin=burnin,
            **kwargs,
        ),
    )
    samples["paperNPHMC"].update(kwargs)
    samples["paperNPHMC"]["warmup"] = burnin
    samples["paperNPHMC"]["eps"] = eps
    samples["paperNPHMC"]["leapfrog_steps"] = leapfrog_steps
    """ print("Running importance sampling...")
    samples["is"] = run(
        lambda: importance_resample(run_prog, count=adjusted_count),
    )
    weighted, values = samples["is"]["samples"]
    samples["is"]["samples"] = values
    samples["is"]["weighted"] = weighted """

    samples["filename"] = filename
    out_path = f"samples_produced/{filename}.pickle"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(samples, f)
    return samples


# The importance-sampling helpers below are from the ORIGINAL NP-HMC
# implementation of Mak, Zaiser & Ong (ICML 2021) -- not written by us and
# not a contribution of the LazyHMC paper. They are used only to
# (re)generate the importance-sampling ground truth for the gmm and poly
# experiments (see the commented blocks in example_gmm_DCC.py /
# example_poly.py).

def importance_sample(
    run_prog: Callable[[torch.Tensor], ProbRun[T]],
    count: int = 10_000,
) -> Iterator[Tuple[float, T]]:
    """Samples from a probabilistic program using importance sampling.

    The resulting samples are weighted.

    Note: This is not needed to reproduce the results, but hopefully makes the code easier to understand.

    Args:
        run_prog (Callable[[torch.Tensor], ProbRun[T]]): runs the probabilistic program on a trace.
        count (int, optional): the desired number of samples. Defaults to 10_000.

    Yields:
        Iterator[Tuple[torch.Tensor, T]]: samples of the form (log_score, value)
    """
    for _ in tqdm(range(count)):
        result = run_prog(torch.tensor([]))
        yield result.log_score.item(), result.value


def importance_resample(
    run_prog: Callable[[torch.Tensor], ProbRun[T]],
    count: int = 10_000,
    weighted_samples: List[Tuple[float, T]] = None
) -> Tuple[List[Tuple[float, T]], List[T]]:
    """Samples from a probabilistic program using importance sampling and systematic resampling.

    It uses systematic resampling on the weighted importance samples to obtain unweighted samples.

    Note: This is not needed to reproduce the results, but hopefully makes the code easier to understand.

    Args:
        run_prog (Callable[[torch.Tensor], ProbRun[T]]): runs the probabilistic program on a trace.
        count (int, optional): the desired number of samples. Defaults to 10_000.

    Returns:
        Tuple[List[Tuple[float, T]], List[T]]: weighted samples, resamples
    """
    if weighted_samples == None: 
        weighted_samples = list(importance_sample(run_prog, count))
    count = len(weighted_samples)
    mx = max(log_weight for (log_weight, _) in weighted_samples)
    weight_sum = sum(math.exp(log_weight - mx) for (log_weight, _) in weighted_samples)
    # systematic resampling:
    u_n = Uniform(0, 1).sample().item()
    sum_acc = 0.0
    resamples: List[T] = []
    for (log_weight, value) in weighted_samples:
        weight = math.exp(log_weight - mx) * count / weight_sum
        sum_acc += weight
        while u_n < sum_acc:
            u_n += 1
            resamples.append(value)
    return weighted_samples, resamples
