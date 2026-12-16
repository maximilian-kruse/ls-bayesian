# Low-Rank Laplace

The Gaussian approximation of the posterior from the dominant eigenpairs of the data-misfit Hessian
relative to the prior precision. The eigensolvers work matrix-free, and
{py:obj}`~ls_bayesian.lowrank.gaussian.LowRankGaussian` turns the eigenpairs into the covariance,
samples, the pointwise variance and the log-determinant ratio.

```{toctree}
:maxdepth: 1
:caption: Tutorials

/tutorials/lowrank/lowrank_gaussian
```

```{toctree}
:maxdepth: 1
:caption: Reference

/api/lowrank
```
