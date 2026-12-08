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


def MonteCarlo(func: list[tuple], errorprop: Callable, N: int = 10000, seed=None):
    sampled_values=[] #list of arrays of all parameters connected to a function
    for n in func:
        name=n[0] #Name of the function used normal, poisson e.g.
        params=n[1:]
        if not check_function_exists(name):
            raise ValueError(f"{name} is not defined in this file")
        f = globals()[name]
        results = np.vectorize(f)(*params)
        sampled_values.append(results)

    combined = errorprop(*sampled_values)
    return combined.mean(), combined.std()
