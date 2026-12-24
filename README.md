# Cluster Number Counts

A calculation of how many galaxy clusters are expected at each redshift in a flat ΛCDM universe.

## Background and method

The number of clusters per unit redshift is an integral over cluster mass:

```math
\frac{dN}{dz} = \Omega \int \frac{c\,D(z)^2}{H(z)} \, \frac{dn}{dM}(M, z) \, S(M, z) \, dM
```

- **Volume**: D(z) is the comoving distance and H(z) the Hubble rate, both from [colossus](https://bdiemer.bitbucket.io/colossus/).
- **Halo mass function**: dn/dM follows the `watson13` model in colossus, for masses defined by M500c.
- **Selection function**: S(M, z) is the probability of detecting a cluster. It is one half at 10^14.8 M☉/h, with a scatter that grows from 0.25 at z = 0 to 0.40 at z = 2.
- **Solid angle**: Ω covers the full sky.

The cosmology is H0 = 70 km/s/Mpc, Ωm = 0.3, Ωb = 0.05, σ8 = 0.8 and ns = 0.96. The calculation covers redshifts from 0.001 to 2 and masses from 10^12 to 10^16 M☉/h.

### Recovering the cosmology

The inverse problem starts from the counts and asks which cosmology produced them. `mcmc_fit.py` simulates counts in 15 redshift bins for the cosmology above, adds a little noise, and samples H0, Ωm and σ8 with [emcee](https://emcee.readthedocs.io). The likelihood is Poisson, multiplied by 0.5 as in the original script, which makes the error bars wider than those of a Poisson likelihood. H0 has a Gaussian prior of 70 ± 1 km/s/Mpc, and all three parameters are limited to narrow ranges: 68 to 71, 0.29 to 0.31 and 0.7 to 0.9.

## Results

The histogram adds up dN/dz at the sampled redshifts in each bin. It shows the shape of the distribution on this sampling, not the absolute number of clusters per bin.

![dN/dz summed in 30 redshift bins](figures/cluster_number_counts.png)

The fit recovers the input cosmology. A test run with 10 walkers and 2000 steps, of which the first 600 were discarded, gives:

| Parameter | True value | Median and 68% range |
| --- | --- | --- |
| H0 [km/s/Mpc] | 70 | 69.8 (+0.7, −0.8) |
| Ωm | 0.3 | 0.2999 ± 0.0009 |
| σ8 | 0.8 | 0.7998 ± 0.0017 |

The width of H0 is close to that of its prior, so the counts say little about it.

These ranges show that the method works, not how well a real survey would do. Two separate effects change their width:

- **Too narrow**: the simulated counts are sums of dN/dz at 100 redshifts, about 40,000 in total, while the integral over redshift gives about 1,050 clusters. The fit treats the larger number as real counts.
- **Too wide**: the factor of 0.5 in the likelihood widens the ranges by up to 1.4 times.

The first effect is larger, so overall the ranges are too narrow. With a standard Poisson likelihood for the integrated counts, they would be about 4 times wider for Ωm and 3 times wider for σ8.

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

The fit takes 10 walkers and 5000 steps, which can take about two hours. Use `--steps` for a shorter run. It prints the median and the 68% range of each parameter and shows the posterior distributions.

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
