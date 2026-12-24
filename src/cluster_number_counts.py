"""Expected number of galaxy clusters per redshift bin over the full sky."""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from colossus.cosmology import cosmology
from colossus.lss import mass_function
from scipy import integrate, special

SPEED_OF_LIGHT = 299792.458  # km/s
FULL_SKY = 4 * np.pi         # solid angle in steradians

COSMOLOGY = {"flat": True, "H0": 70, "Om0": 0.3, "Ob0": 0.05, "sigma8": 0.8, "ns": 0.96}

MASS_THRESHOLD = 10**14.8    # M500c at which half of the clusters are detected [Msun/h]

MASSES = 10 ** np.linspace(12, 16, 700)                               # M500c [Msun/h]
REDSHIFTS = 10 ** np.linspace(np.log10(0.001), np.log10(2), 1000)


def comoving_volume_element(cosmo, redshifts):
    """c D(z)^2 / H(z) in (Mpc/h)^3 per steradian, the volume unit of the mass function.

    colossus returns D in Mpc/h, so H(z) has to be in km/s per Mpc/h, which is 100 E(z).
    """
    distance = cosmo.comovingDistance(z_min=0.0, z_max=redshifts, transverse=False)
    hubble_rate = 100 * cosmo.Ez(redshifts)
    return SPEED_OF_LIGHT * distance**2 / hubble_rate


def halo_mass_function(masses, redshifts):
    """dn/dM of Watson et al. (2013); returns an array of shape (masses, redshifts)."""
    result = np.zeros((len(masses), len(redshifts)))
    for i, redshift in enumerate(redshifts):
        dn_dlnm = mass_function.massFunction(
            masses, redshift, model="watson13", mdef="500c", q_in="M", q_out="dndlnM")
        result[:, i] = dn_dlnm / masses
    return result


def selection_function(masses, redshifts):
    """Probability of detecting a cluster; the scatter grows with redshift."""
    scatter = 0.25 + (0.40 - 0.25) / 2 * redshifts
    argument = np.log(MASS_THRESHOLD / masses)[:, None] / (scatter * np.sqrt(2.0))
    return 0.5 * special.erfc(argument)


def counts_per_redshift(cosmo, masses=MASSES, redshifts=REDSHIFTS):
    """dN/dz, integrated over cluster mass."""
    integrand = (comoving_volume_element(cosmo, redshifts)
                 * halo_mass_function(masses, redshifts)
                 * selection_function(masses, redshifts) * FULL_SKY)
    return integrate.trapezoid(integrand, masses, axis=0)


def draw(counts, edges):
    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    ax.stairs(counts, edges, linewidth=4, color="firebrick")
    ax.set(title="Cluster Number Counts", xlabel=r"Redshift $z$",
           ylabel=r"Sum of $dN/dz$ in bin")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bins", type=int, default=30, help="number of redshift bins")
    parser.add_argument("--output", help="save the figure here instead of showing it")
    args = parser.parse_args()

    cosmo = cosmology.setCosmology("cluster_counts", COSMOLOGY)
    counts, edges = np.histogram(REDSHIFTS, bins=args.bins,
                                 weights=counts_per_redshift(cosmo))
    fig = draw(counts, edges)
    if args.output:
        fig.savefig(args.output, dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    main()
