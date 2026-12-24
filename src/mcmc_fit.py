"""Recover H0, Om0 and sigma8 from simulated cluster counts with an MCMC.

The inverse problem of cluster_number_counts.py: counts are simulated for a known
cosmology, a little noise is added, and emcee samples the three parameters.
"""
import argparse

import emcee
import matplotlib.pyplot as plt
import numpy as np
from colossus.cosmology import cosmology
from getdist import MCSamples, plots

from cluster_number_counts import COSMOLOGY, counts_per_redshift

PARAMETERS = ("H0", "Om0", "sigma8")
LABELS = ("H_0", r"\Omega_m", r"\sigma_8")
TRUTH = np.array([COSMOLOGY[name] for name in PARAMETERS])

LOWER = np.array([68, 0.29, 0.7])    # flat prior on all three parameters
UPPER = np.array([71, 0.31, 0.9])
H0_PRIOR = (70.0, 1.0)               # mean and width of the Gaussian prior on H0

MASSES = 10 ** np.linspace(14, 16, 70)                                # [Msun/h]
REDSHIFTS = 10 ** np.linspace(np.log10(0.001), np.log10(2), 100)
BINS = 15
NOISE = 0.2                          # half width of the uniform noise on each count

# The original script multiplies the Poisson log-likelihood by 0.5. This is kept,
# but it makes the error bars wider than those of a Poisson likelihood.
LIKELIHOOD_WEIGHT = 0.5


def predicted_counts(parameters):
    """Binned dN/dz for the given H0, Om0 and sigma8."""
    values = {**COSMOLOGY, **dict(zip(PARAMETERS, map(float, parameters)))}
    # persistence="" stops colossus from writing a cache file for every sample
    cosmo = cosmology.setCosmology("cluster_fit", {**values, "persistence": ""})
    return np.histogram(REDSHIFTS, bins=BINS,
                        weights=counts_per_redshift(cosmo, MASSES, REDSHIFTS))[0]


def log_probability(parameters, data):
    if np.any(parameters < LOWER) or np.any(parameters > UPPER):
        return -np.inf
    mean, width = H0_PRIOR
    log_prior = -0.5 * ((parameters[0] - mean) / width) ** 2
    prediction = predicted_counts(parameters)
    log_likelihood = np.sum(data * np.log(prediction) - prediction)
    return log_prior + LIKELIHOOD_WEIGHT * log_likelihood


def run(data, walkers, steps, rng):
    start = rng.uniform(LOWER, UPPER, size=(walkers, len(PARAMETERS)))
    sampler = emcee.EnsembleSampler(walkers, len(PARAMETERS), log_probability, args=[data])
    sampler.random_state = np.random.RandomState(rng.integers(2**32)).get_state()
    sampler.run_mcmc(start, steps, progress=True)
    return sampler


def draw(chain):
    samples = MCSamples(samples=chain, names=PARAMETERS, labels=LABELS)
    plotter = plots.get_subplot_plotter()
    plotter.triangle_plot(samples, filled=True,
                          markers=dict(zip(PARAMETERS, TRUTH)))
    return plotter.fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walkers", type=int, default=10)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--burn-in", type=float, default=0.15,
                        help="fraction of each chain to discard (default: %(default)s)")
    parser.add_argument("--thin", type=int, default=10, help="keep one step out of this many")
    parser.add_argument("--seed", type=int, help="make the run repeatable")
    parser.add_argument("--output", help="save the figure here instead of showing it")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    data = predicted_counts(TRUTH) + NOISE * rng.uniform(-1, 1, size=BINS)
    sampler = run(data, args.walkers, args.steps, rng)
    chain = sampler.get_chain(discard=int(args.steps * args.burn_in), thin=args.thin, flat=True)

    for name, truth, column in zip(PARAMETERS, TRUTH, chain.T):
        low, median, high = np.percentile(column, [16, 50, 84])
        print(f"{name} = {median:.4f} (+{high - median:.4f}, -{median - low:.4f}), "
              f"true value {truth:g}")
    fig = draw(chain)
    if args.output:
        fig.savefig(args.output, dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    main()
