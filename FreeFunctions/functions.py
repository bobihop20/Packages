import numpy as np
import matplotlib.pyplot as plt
import inspect
from scipy.special import gammaln
from collections.abc import Callable
g=9.82
def expdecay (t: float, N_0: float, k: float) -> float:
    N_t=N_0*np.exp(-k*t)
    return N_t
def sample_uniform(rng: np.random.Generator, n: int, low: float, high: float) -> np.ndarray:
    return rng.uniform(low, high, n)
def normal(x: float,sigma: float,mu: float) -> float:
    """Calculates the PDF of a normal distribution"""
    pdf= 1/(sigma*np.sqrt(2*np.pi))*np.exp(-((x-mu)**2/(2*sigma**2)))
    return pdf
def poisson(k: float, lam: float) -> float:
    k = np.asarray(k, dtype=float)
    return np.exp(k * np.log(lam) - lam - gammaln(k+1)) #Uses the gammafunction to let users input non integer values for the factorial input. 
def linear(x: float, a: float, b: float) -> float:
    f=a*x+b
    return f
def constant(k: float) -> float:
    return k
def emperical(samples: list[float], x: float) -> float:
    samples = np.sort(np.asarray(samples, dtype=float).ravel())
    x = np.asarray(x, dtype=float)
    return np.searchsorted(samples, x, side="right") / samples.size
def projectile(v_i: float, theta_i: float, g: float = g) -> float:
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

def check_function_exists(func_name: str) -> bool:
    obj = globals().get(func_name)
    return inspect.isfunction(obj) and obj.__module__ == __name__

class Sampler:
    """Draws n random samples from different distributions."""

    def __init__(self, n: int = 10000, seed: int | None = None):
        self.n = n
        self.rng = np.random.default_rng(seed)

    def sample_uniform(self, low: float, high: float) -> np.ndarray:
        return self.rng.uniform(low, high, self.n)

    def sample_normal(self, mu: float, sigma: float) -> np.ndarray:
        return self.rng.normal(mu, sigma, self.n)

    def sample_poisson(self, lam: float) -> np.ndarray:
        return self.rng.poisson(lam, self.n)

    def sample_lognormal(self, mu: float, sigma: float) -> np.ndarray:
        return self.rng.lognormal(mu, sigma, self.n)

    def sample_constant(self, k: float) -> np.ndarray:
        return np.full(self.n, k, dtype=float)

    def sample_empirical(self, samples: list[float] | np.ndarray) -> np.ndarray:
        return self.rng.choice(np.asarray(samples, dtype=float).ravel(), self.n)

    sample_emperical = sample_empirical 


def MonteCarlo(inputs: list[tuple], 
               errorprop: Callable, 
               N: int = 10000, 
               seed: int | None = None
               ) -> tuple[float, float]:
    """
    Propagate uncertainties through a function using Monte Carlo sampling.

    Draws N random samples for each input variable, evaluates `errorprop` on
    the samples, and returns the mean and standard deviation of the results.
    The inputs are sampled independently, so correlations between them are
    not taken into account.

    Parameters:
    
    inputs : list of tuple
        One tuple per argument of `errorprop`, in the same order as the
        function's arguments. Each tuple has the form (name, *params), where
        `name` selects the sampler `sample_<name>`:

        - ("uniform", low, high)     : uniform on [low, high)
        - ("normal", mu, sigma)      : normal distribution
        - ("poisson", lam)           : Poisson with expected value lam
        - ("lognormal", mu, sigma)   : log-normal, where mu and sigma belong to the underlying normal distribution
        - ("constant", k)            : fixed value without uncertainty
        - ("empirical", samples)     : resampling with replacement from data
                                       ("emperical" also works)

    errorprop : callable
        Function to propagate the uncertainties through. It is called once
        with arrays of length N as positional arguments, so it must be
        vectorized (e.g. use np.sin rather than math.sin).
    N : int, optional
        Number of samples per input. Default is 10000.
    seed : int, optional
        Seed for the random number generator. Set it to get reproducible
        results. Default is None.

    Returns:
    
    mean : float
        Mean of the values returned by `errorprop`.
    std : float
        Standard deviation of those values (ddof=0), used as the propagated
        uncertainty.

    Raises:
    
    ValueError
        If no sampler named `sample_<name>` is defined in this file.

    Examples:
    
    Range of a projectile with uncertain speed (m/s) and angle (rad):

    >>> inputs = [("normal", 20.0, 0.5), ("normal", np.pi / 4, 0.02)]
    >>> mean, std = MonteCarlo(inputs, projectile, N=100000, seed=1)
    """
    rng = np.random.default_rng(seed)
    sampler = Sampler(N, seed)
    sampled_values = []
    for name, *params in inputs:
        method = getattr(sampler, f"sample_{name}", None)
        if method is None:
            raise ValueError(f"No sampler 'sample_{name}' in Sampler")
        sampled_values.append(method(*params))

    combined = np.asarray(errorprop(*sampled_values))
    return combined.mean(), combined.std()