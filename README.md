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

## Results

The histogram adds up dN/dz at the sampled redshifts in each bin. It shows the shape of the distribution on this sampling, not the absolute number of clusters per bin.

![dN/dz summed in 30 redshift bins](figures/cluster_number_counts.png)

## Installation and usage

```bash
pip install -r requirements.txt

python src/cluster_number_counts.py
```

The script opens a window with the figure. Add `--output figure.png` to save it instead, and `--bins` to change the number of redshift bins.

## File structure

```text
src/cluster_number_counts.py    the calculation and the figure
figures/                        the figure shown above
```

## License

[MIT](LICENSE)
