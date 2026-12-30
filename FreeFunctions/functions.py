import numpy as np
import matplotlib.pyplot as plt
import inspect
import math
from scipy.special import gammaln
from collections.abc import Callable
g=9.82
def expdecay (t, N_0, k):
    N_t=N_0*np.exp(-k*t)
    return N_t
def sample_uniform(rng, n, low, high):
    return rng.uniform(low, high, n)
def normal(x: float,sigma: float,mu: float):
    """Calculates the PDF of a normal distribution"""
    pdf= 1/(sigma*np.sqrt(2*np.pi))*np.exp(-((x-mu)**2/(2*sigma**2)))
    return pdf
def poisson(k, lam):
    k = np.asarray(k, dtype=float)
    return np.exp(k * np.log(lam) - lam - gammaln(k+1)) #Uses the gammafunction to let users input non integer values for the factorial input. 
def linear(x,a,b):
    f=a*x+b
    return f
def constant(k):
    return k
def emperical(samples, x):
    samples = np.sort(np.asarray(samples, dtype=float).ravel())
    x = np.asarray(x, dtype=float)
    return np.searchsorted(samples, x, side="right") / samples.size
def projectile(v_i,theta_i,g=g):
    f=v_i**2/g * np.sin(2 * theta_i)
    return f
def lognormal_pdf(x: float, mu: float, sigma: float) -> float:
    """Calculates the PDF of a log-normal distribution."""
    if x <= 0:
        return 0.0
    if sigma <= 0:
        raise ValueError("Standard deviation (sigma) must be greater than 0.")

    coefficient = 1.0 / (x * sigma * np.sqrt(2 * np.pi))
    exponent = -((np.log(x) - mu) ** 2) / (2 * (sigma**2))
    return coefficient * np.exp(exponent)

def lintolog(func):
    return np.log(func)

def check_function_exists(func_name: str) -> bool:
    obj = globals().get(func_name)
    return inspect.isfunction(obj) and obj.__module__ == __name__

def sample_normal(rng, n, mu, sigma):
    return rng.normal(mu, sigma, n)

def sample_poisson(rng, n, lam):
    return rng.poisson(lam, n)

def sample_lognormal(rng, n, mu, sigma):
    return rng.lognormal(mu, sigma, n)

def sample_constant(rng, n, k):
    return np.full(n, k, dtype=float)

def sample_emperical(rng, n, samples):
    return rng.choice(np.asarray(samples, dtype=float).ravel(), n)

sample_empirical = sample_emperical  # alias so both spellings work


def MonteCarlo(inputs: list[tuple], errorprop: Callable, N: int = 10000, seed=None):

    rng = np.random.default_rng(seed)
    sampled_values = []
    for name, *params in inputs:
        sampler_name = f"sample_{name}"
        if not check_function_exists(sampler_name):
            raise ValueError(f"No sampler '{sampler_name}' is defined in this file")
        sampler = globals()[sampler_name]
        sampled_values.append(sampler(rng, N, *params))

    combined = np.asarray(errorprop(*sampled_values))
    return combined.mean(), combined.std()