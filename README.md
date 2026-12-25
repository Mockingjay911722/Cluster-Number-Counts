# Cluster Number Counts

A calculation of how many galaxy clusters are expected at each redshift in a flat ΛCDM universe.

## Background and method

The number of clusters per unit redshift is an integral over cluster mass:

```math
\frac{dN}{dz} = \Omega \int \frac{c\,D(z)^2}{H(z)} \, \frac{dn}{dM}(M, z) \, S(M, z) \, dM
```

- **Volume**: D(z) is the comoving distance and H(z) the Hubble rate, both from [colossus](https://bdiemer.bitbucket.io/colossus/). Lengths are in Mpc/h, as in the mass function, so c/H(z) = c/(100 E(z)).
- **Halo mass function**: dn/dM follows the `watson13` model in colossus, for masses defined by M500c.
- **Selection function**: S(M, z) is the probability of detecting a cluster. It is one half at 10^14.8 M☉/h, with a scatter that grows from 0.25 at z = 0 to 0.40 at z = 2.
- **Solid angle**: Ω covers the full sky.

The cosmology is H0 = 70 km/s/Mpc, Ωm = 0.3, Ωb = 0.05, σ8 = 0.8 and ns = 0.96. The calculation covers redshifts from 0.001 to 2 and masses from 10^12 to 10^16 M☉/h.

### Recovering the cosmology

The inverse problem starts from the counts and asks which cosmology produced them. `mcmc_fit.py` integrates dN/dz over 15 redshift bins for the cosmology above, draws a Poisson count in each bin, and samples H0, Ωm and σ8 with [emcee](https://emcee.readthedocs.io). The likelihood is Poisson. H0 has a Gaussian prior of 70 ± 1 km/s/Mpc, and the three parameters are limited to 68 to 71, 0.25 to 0.35 and 0.7 to 0.9.

## Results

The histogram adds up dN/dz at the sampled redshifts in each bin. It shows the shape of the distribution on this sampling, not the absolute number of clusters per bin.

![dN/dz summed in 30 redshift bins](figures/cluster_number_counts.png)

The fit recovers the input cosmology. A test run with 10 walkers and 2000 steps, of which the first 600 were discarded, gives:

| Parameter | True value | Median and 68% range |
| --- | --- | --- |
| H0 [km/s/Mpc] | 70 | 70.0 (+0.7, −0.9) |
| Ωm | 0.3 | 0.306 ± 0.005 |
| σ8 | 0.8 | 0.793 ± 0.006 |

The simulated survey has 735 clusters. Its counts are one random draw, so the medians of Ωm and σ8 are not exactly at the true values; both are off by about 1.2 times the quoted uncertainty. A Fisher matrix estimate for the same bins gives the same widths, 0.0045 for Ωm and 0.0062 for σ8.

The width of H0 is close to that of its prior, so the counts say little about it. The ranges include only the Poisson noise of the counts. A real survey would also have uncertainties in the cluster masses and in the selection.

![Posterior distributions of H0, Ωm and σ8](figures/mcmc_fit.png)

## Installation and usage

```bash
pip install -r requirements.txt

python src/cluster_number_counts.py
```

The script opens a window with the figure. Add `--output figure.png` to save it instead, and `--bins` to change the number of redshift bins.

```bash
python src/mcmc_fit.py --seed 1
```

The fit takes 10 walkers and 5000 steps, which can take about an hour. Use `--steps` for a shorter run. It prints the median and the 68% range of each parameter and shows the posterior distributions.

## File structure

```text
src/cluster_number_counts.py    the calculation and the figure
src/mcmc_fit.py                 the MCMC fit of H0, Ωm and σ8
figures/                        the figures shown above
```

## Acknowledgement

The MCMC fit started from a tutorial script provided during the summer research project.

## License

© 2024-2026 Siquan Chen. All rights reserved. You can read the code here, but please ask before you use, change or share it. The [license](LICENSE) lists the exceptions, including earlier versions published under MIT.
