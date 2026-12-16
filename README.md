![CI](https://img.shields.io/github/actions/workflow/status/maximilian-kruse/ls-bayesian/ci.yaml?label=CI)
![Docs](https://img.shields.io/github/actions/workflow/status/maximilian-kruse/ls-bayesian/docs.yaml?label=Docs)
![Python Version](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fmaximilian-kruse%2Fls-bayesian%2Fmain%2Fpyproject.toml)
![License](https://img.shields.io/github/license/maximilian-kruse/ls-bayesian)
![Beartype](https://github.com/beartype/beartype-assets/raw/main/badge/bear-ified.svg)
![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)

# ls-bayesian: A Minimal Toolbox for Large-Scale Bayesian Inverse Problems

ls-bayesian is a modular Python toolbox for Bayesian inverse problems with parameters in function space, written in NumPy and SciPy. It provides the building blocks of the usual pipeline: a Gaussian prior, a posterior, a MAP estimate, a low-rank Laplace approximation and MCMC sampling. The subpackages never import each other. Each of them defines the interfaces it consumes as abstract base classes, and a small adapter in the application code connects them to your forward model.

## Key Features
- **SPDE priors** (`spde_prior`): Matérn-type Gaussian priors on [dolfinx](https://fenicsproject.org/) finite-element spaces, assembled from interchangeable strategies, with covariance and precision actions, sampling, and parallel (MPI) support.
- **Posterior** (`posterior`): the negative log posterior from a likelihood, a parameter-to-solution map and a prior, with cached forward and adjoint solves, the gradient, and Gauss-Newton Hessian-vector products.
- **Optimization** (`optimization`): MAP estimation with L-BFGS (SciPy or a custom implementation in an arbitrary inner product) and the truncated Newton-CG method, globalized by a line search or a trust region, all working in the Cameron-Martin geometry of the prior.
- **Low-rank Laplace approximation** (`lowrank`): dominant eigenpairs of the Gauss-Newton Hessian relative to the prior precision (Lanczos, randomized double-pass and single-pass solvers), giving the covariance, samples, pointwise variance and log-determinant of the Gaussian posterior approximation.
- **Function-space MCMC** (`mcmc`): pCN, MALA and HMC with an optional fixed preconditioner, Zarr storage of long chains, and diagnostics (autocorrelation time, effective sample size, $\hat R$) that read chains block by block.
- **Strategy-based design**: line searches, globalizations, eigensolvers, orthonormalizations and preconditioners are components that you can exchange, and the algorithms are documented with the mathematics and the papers they follow.

> [!NOTE]
> ls-bayesian requires Python 3.14 or newer. The `spde_prior` subpackage needs dolfinx, which is only available from conda-forge, so the environments are managed by pixi.

## Getting Started

ls-bayesian uses the [pixi](https://pixi.sh) package manager, which provides a lock file for a reproducible environment:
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

For a first example, see the tutorial notebooks under [`examples`](examples), which also serve as integration tests:

| Subpackage | Notebooks |
| --- | --- |
| `prior` | [`builder`](examples/prior/builder.ipynb), [`components`](examples/prior/components.ipynb) |
| `posterior` | [`posterior`](examples/posterior/posterior.ipynb) |
| `optimization` | [`scipy_lbfgsb`](examples/optimization/scipy_lbfgsb.ipynb), [`custom_lbfgs`](examples/optimization/custom_lbfgs.ipynb), [`newton_cg`](examples/optimization/newton_cg.ipynb) |
| `lowrank` | [`lowrank_gaussian`](examples/lowrank/lowrank_gaussian.ipynb) |
| `mcmc` | [`pcn`](examples/mcmc/pcn.ipynb), [`mala`](examples/mcmc/mala.ipynb), [`hmc`](examples/mcmc/hmc.ipynb) |

## Development

Tools run in the pixi environments:
```bash
pixi run -e dev ruff check src tests
pixi run -e dev ruff format src tests
pixi run -e test pytest
pixi run -e dev pre-commit install
```
The documentation is built with Sphinx; the tutorial notebooks are executed during the build:
```bash
pixi run -e docs docs        # build into docs/_build/html
pixi run -e docs docs-serve  # serve at http://127.0.0.1:8000 and rebuild on changes
```
The tests of each subpackage live in `tests/<subpackage>`, split into `unit`, `integration` and, for MPI, `parallel`. The MPI tests are run with
```bash
pixi run -e test mpirun -n 2 python -m pytest tests/spde_prior/parallel -p no:cacheprovider
```

## License

ls-bayesian is released under the [MIT License](LICENSE).
