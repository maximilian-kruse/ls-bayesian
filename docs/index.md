# ls-bayesian

**A Minimal Toolbox for Large-Scale Bayesian Inverse Problems**

ls-bayesian is a modular Python toolbox for Bayesian inverse problems with parameters in function space, written in NumPy and SciPy. It provides the building blocks of the usual pipeline: a Gaussian prior, a posterior, a MAP estimate, a low-rank Laplace approximation and MCMC sampling. The subpackages never import each other. Each of them defines the interfaces it consumes as abstract base classes, and a small adapter in the application code connects them to your forward model.

## Key Features

- **SPDE priors** (`spde_prior`): Matérn-type Gaussian priors on [dolfinx](https://fenicsproject.org/) finite-element spaces, assembled from interchangeable strategies, with covariance and precision actions, sampling, and parallel (MPI) support.
- **Posterior** (`posterior`): the negative log posterior from a likelihood, a parameter-to-solution map and a prior, with cached forward and adjoint solves, the gradient, and Gauss-Newton Hessian-vector products.
- **Optimization** (`optimization`): MAP estimation with L-BFGS (SciPy or a custom implementation in an arbitrary inner product) and the truncated Newton-CG method, globalized by a line search or a trust region, all working in the Cameron-Martin geometry of the prior.
- **Low-rank Laplace approximation** (`lowrank`): dominant eigenpairs of the Gauss-Newton Hessian relative to the prior precision (Lanczos, randomized double-pass and single-pass solvers), giving the covariance, samples, pointwise variance and log-determinant of the Gaussian posterior approximation.
- **Function-space MCMC** (`mcmc`): pCN, MALA and HMC with an optional fixed preconditioner, Zarr storage of long chains, and diagnostics (autocorrelation, effective sample size, $\hat R$) that read chains block by block.
- **Strategy-based design**: line searches, globalizations, eigensolvers, orthonormalizations and preconditioners are components that you can exchange, and the algorithms are documented with the mathematics and the papers they follow.

:::{note}
**Requirements.** ls-bayesian requires Python 3.14 or newer. The `spde_prior` subpackage needs dolfinx, which is only available from conda-forge, so the environments are managed by pixi.
:::

## Installation

ls-bayesian is not distributed via pip. We use the [pixi](https://pixi.sh) package manager, which provides a lock file for a reproducible environment. Clone the repository and set up the default environment in the project root directory:

```bash
git clone https://github.com/maximilian-kruse/ls-bayesian.git
cd ls-bayesian
pixi install
```

The environments add the dependencies of the subpackages as needed:

| Environment | Contents |
| --- | --- |
| `default` | NumPy, SciPy and Beartype: `common`, `optimization`, `lowrank`, `posterior` |
| `prior` | `default` + dolfinx: `spde_prior` |
| `mcmc` | `default` + Zarr and ArviZ: `mcmc` |
| `dev` | Ruff and pre-commit |
| `examples` | `prior` + `mcmc` + Jupyter and plotting, to run the tutorial notebooks |
| `docs` | `examples` + Sphinx and its extensions, to build the documentation |
| `test` | `examples` + pytest and the notebook runner |

## Subpackages

::::{grid} 1 1 2 3
:gutter: 3

:::{grid-item-card} {octicon}`stack;1.4em;card-icon` SPDE Prior
:link: packages/spde_prior
:link-type: doc
:class-card: lsbayesian-card

Gaussian priors on finite-element spaces, defined through a stochastic PDE.
:::

:::{grid-item-card} {octicon}`graph;1.4em;card-icon` Posterior
:link: packages/posterior
:link-type: doc
:class-card: lsbayesian-card

The log posterior from a likelihood, a forward map and a prior, with adjoint derivatives.
:::

:::{grid-item-card} {octicon}`rocket;1.4em;card-icon` Optimization
:link: packages/optimization
:link-type: doc
:class-card: lsbayesian-card

MAP estimation with L-BFGS and Newton-CG, globalized by line search or trust region.
:::

:::{grid-item-card} {octicon}`versions;1.4em;card-icon` Low-Rank Laplace
:link: packages/lowrank
:link-type: doc
:class-card: lsbayesian-card

The Gaussian approximation of the posterior from the dominant Hessian eigenpairs.
:::

:::{grid-item-card} {octicon}`iterations;1.4em;card-icon` MCMC
:link: packages/mcmc
:link-type: doc
:class-card: lsbayesian-card

Function-space pCN, MALA and HMC with preconditioning, storage and diagnostics.
:::

::::

Each subpackage page lists its modules and the tutorials that demonstrate them. The tutorials are Jupyter notebooks, which are also available in the [examples folder](https://github.com/maximilian-kruse/ls-bayesian/tree/main/examples) of the repository.

## Development

Tasks are run with `pixi run`:

| Task | Command |
| --- | --- |
| Tests | `pixi run -e test pytest` |
| Lint | `pixi run -e dev lint` |
| Format | `pixi run -e dev format` |
| Build documentation | `pixi run -e docs docs` |
| Serve documentation locally | `pixi run -e docs docs-serve` |

Pre-commit hooks check formatting, linting, file hygiene and strip the outputs of the notebooks. Install them once with

```bash
pixi run -e dev pre-commit install
```

and run them on all files with `pixi run -e dev pre-commit run --all-files`.

## License

ls-bayesian is released under the [MIT License](https://github.com/maximilian-kruse/ls-bayesian/blob/main/LICENSE).

```{toctree}
:hidden:

packages/spde_prior
packages/posterior
packages/optimization
packages/lowrank
packages/mcmc
```
