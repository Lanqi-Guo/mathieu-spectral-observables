# Mathieu Spectral Observables

Python code for the numerical experiments in
*Second-Order Discrete-to-Continuum Convergence
of Spectral Observables for Mathieu Operators*,
by Lanqi Guo and Jack Thomas.

## Files

- `mathieu_numerics.py`: Numerical experiments for the
  free Laplacian and Mathieu operators, including
  convergence rates, kernel regularity, and Lorentzian
  width dependence.
- `mathieu_fig3_decay_sweep.py`: Empirical convergence
  orders for power-law kernels with decay exponents
  ranging from 0.6 to 2.

## Requirements

Python 3 with NumPy, SciPy, and Matplotlib.
Numba is optional and can accelerate observable evaluation.

## Usage

Run the main experiments:

```bash
python mathieu_numerics.py --full
```

Run the decay-exponent sweep:

```bash
python mathieu_fig3_decay_sweep.py --full
```

The `--quick` option provides a reduced test run.
Results and figures are saved in the
`mathieu_numerics/` directory.
