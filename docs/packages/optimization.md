# Optimization

MAP estimation in the inner product of the model. The optimizers are L-BFGS (SciPy, or a custom
implementation with exchangeable strategies) and the truncated Newton-CG method, which are made
safe by a line search or, for Newton-CG, a trust region.

```{toctree}
:maxdepth: 1
:caption: Tutorials

/tutorials/optimization/scipy_lbfgsb
/tutorials/optimization/custom_lbfgs
/tutorials/optimization/newton_cg
```

```{toctree}
:maxdepth: 1
:caption: Reference

/api/optimization
```
