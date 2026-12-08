import numpy as np
import matplotlib.pyplot as plt
import inspect
import math
from scipy.special import gammaln
def expdecay (t, N_0, k):
    N_t=N_0*np.exp(-k*t)
    return N_t

def pdf_normal(x: float,sigma: float,mu: float):
    """Calculates the PDF of a normal distribution"""
    pdf= 1/(sigma*np.sqrt(2*np.pi))*np.exp(-((x-mu)**2/(2*sigma**2)))
    return pdf
def poisson(k, lam):
    k = np.asarray(k, dtype=float)
    return np.exp(k * np.log(lam) - lam - gammaln(k+1)) #Uses the gammafunction to let users input non integer values for the factorial input. 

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

def Montecarloprojectile(v, sigma_v, theta, sigma_theta, seed=67, n_samples=10000, g=9.82, verbose=True):
    rng=np.random.default_rng(seed)
    
    v_samples=rng.normal(loc=v, scale=sigma_v, size=n_samples)
    theta_samples=rng.normal(loc=theta, scale=sigma_theta, size=n_samples)

    R_samples = []
    for i in range(n_samples):
        v_i=v_samples[i]
        theta_i=theta_samples[i]
        R_samples.append(v_i**2/g * np.sin(2 * theta_i))
    plt.hist(v_samples, label=r"$v$ samples")
    plt.hist(theta_samples, label=r"$\theta$ samples")
    plt.title("Monte Carlo of projectile at speed v and angle theta")
    plt.xlabel("Value")
    plt.ylabel("Counts")
    plt.legend()
    R_mean = np.mean(R_samples)
    R_std = np.std(R_samples)
    plt.show()
    if verbose:
        print(f"The estimated range is: {R_mean:.2f} ± {R_std:.2f}")
    return R_mean, R_std


def check_function_exists(func_name: str) -> bool:
    obj = globals().get(func_name)
    return inspect.isfunction(obj) and obj.__module__ == __name__


def MonteCarlo(func_name: str, params: list[tuple], N: int = 10000, seed=None):
    if not check_function_exists(func_name):
        raise ValueError(f"{func_name} is not defined in this file")
    f = globals()[func_name]
    
    rng = np.random.default_rng(seed)
    samples = []
    for p in params:
        if np.isscalar(p):
            samples.append(np.full(N, p, dtype=float))
        else:
            mu, sigma = p
            samples.append(rng.normal(mu, sigma, N))
    results = np.vectorize(f)(*samples)
    return results.mean(), results.std()
