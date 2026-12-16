# SPDE Prior

Gaussian priors on dolfinx finite-element spaces, defined through a stochastic partial differential
equation. The {py:obj}`~ls_bayesian.spde_prior.builder.SPDEPriorBuilder` assembles an
{py:obj}`~ls_bayesian.spde_prior.spde_prior.SPDEPrior` from interchangeable component strategies.
It provides the covariance and precision actions, sampling, the potential and its derivatives, and
works with MPI.

```{toctree}
:maxdepth: 1
:caption: Tutorials

/tutorials/prior/builder
/tutorials/prior/components
```

```{toctree}
:maxdepth: 1
:caption: Reference

/api/spde_prior
```
