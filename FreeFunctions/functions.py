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

def MonteCarlo(func, inputs: list[tuple], N: int = 10000, seed=None):
    # func can be a function or the name of one defined in this file
    if isinstance(func, str):
        if not check_function_exists(func):
            raise ValueError(f"{func} is not defined in this file")
        func = globals()["func"]

    rng = np.random.default_rng(seed)

    values = []  # one array of N samples per input
    for kind, *args in inputs:
        if kind == 'constant':
            values.append(np.full(N, args[0]))
        elif kind == 'normal':
            values.append(rng.normal(args[0], args[1], N))
        elif kind == 'poisson':
            values.append(rng.poisson(lam=args[0], size=N))
        elif kind == 'empirical':
            values.append(rng.choice(args[0], N))
        else:
            raise ValueError(f"Unknown input type: {kind}")

    samples = func(*values)
    return samples.mean(), samples.std()