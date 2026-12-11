from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mathieu_numerics import (
    POWER, bloch_eigs_continuum, bloch_eigs_discrete,
    continuous_reference, evaluate_observable, midpoint_nodes,
)


def s_grid(quick=False):
    if quick:
        # Reduced grid for a quick check of the computation and plotting.
        return np.array([0.6, 0.8, 0.95, 1.0, 1.05, 1.2, 1.5, 2.0])
    # Sample the full range, with finer spacing near s=1.
    broad = np.arange(0.6, 2.0001, 0.1)
    medium = np.arange(0.85, 1.1501, 0.025)
    fine = np.arange(0.95, 1.0501, 0.005)
    return np.unique(np.round(np.r_[broad, medium, fine], 8))


def compute(lams, svals, nvals, m, q, energies):
    xi = midpoint_nodes(q)
    results = {}
    for lam in lams:
        print(f"[lambda={lam:g}] continuum fibers (M={m}, Q={q})", flush=True)
        ec = bloch_eigs_continuum(lam, m, xi)
        reference = np.stack([
            continuous_reference(ec, energies, m, POWER, float(s))
            for s in svals
        ])
        errors = np.empty((len(nvals), len(svals)), dtype=float)
        for i, n in enumerate(nvals):
            print(f"[lambda={lam:g}] discrete fibers N={n}", flush=True)
            ed = bloch_eigs_discrete(lam, int(n), xi)
            for j, s in enumerate(svals):
                v = evaluate_observable(ed, energies, POWER, float(s))
                errors[i, j] = np.max(np.abs(v - reference[j]))
            print(f"  errors at s=1: {errors[i, np.argmin(abs(svals - 1))]:.8g}", flush=True)
        with np.errstate(divide='raise', invalid='raise'):
            orders = np.log2(errors[:-1] / errors[1:])
        results[float(lam)] = (errors, orders)
    return results


def save_data(out_dir, lams, svals, nvals, results, m, q, energies):
    with open(out_dir / 'fig3_decay_sweep_data.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['lambda', 's', 'N_lower', 'N_upper',
                    'error_lower', 'error_upper', 'empirical_order'])
        for lam in lams:
            err, orders = results[float(lam)]
            for i, n in enumerate(nvals[:-1]):
                for j, s in enumerate(svals):
                    w.writerow([lam, float(s), int(n), int(nvals[i+1]),
                                float(err[i, j]), float(err[i+1, j]),
                                float(orders[i, j])])
    params = dict(lambda_values=list(lams), N_values=list(map(int, nvals)),
                  M=m, Q=q, E_min=float(energies[0]), E_max=float(energies[-1]),
                  number_of_energy_nodes=len(energies),
                  s_values=list(map(float, svals)),
                  quantity='max_{E in K_h} abs(O_{1/N,s}(E) - O_s(E))')
    (out_dir / 'fig3_decay_sweep_parameters.json').write_text(json.dumps(params, indent=2))


def make_figure(out_dir, lams, svals, nvals, results):
    # Plot the observed orders between the two finest grids.
    lower_n, upper_n = int(nvals[-2]), int(nvals[-1])
    fig, ax = plt.subplots(figsize=(9.0, 5.8))

    ax.plot(svals, np.minimum(2*svals-1, 2.0),
            'k--', lw=1.4, label=r'Reference $\min(2s-1,2)$')
    for lam in lams:
        _, orders = results[float(lam)]
        ax.plot(svals, orders[-1], 'o-', ms=3.5, lw=1.7,
                label=rf'$\lambda={lam:g}$')

    ax.axvline(1.0, color='gray', ls=':', lw=1.0)
    ax.set(xlabel=r'Decay exponent $s$',
           ylabel=rf'Empirical order $p_{{{lower_n}}}(s)$',
           title=rf'Effective convergence order ($N={lower_n}\to{upper_n}$)')
    ax.set_xlim(0.59, 2.01)
    ax.set_xticks([0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
    ax.grid(True, alpha=0.22)
    ax.legend(loc='lower right', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / 'fig3_decay_sweep.pdf', bbox_inches='tight')
    fig.savefig(out_dir / 'fig3_decay_sweep.png', dpi=200,
                bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--quick', action='store_true')
    mode.add_argument('--full', action='store_true')
    ap.add_argument('--out-dir', type=Path, default=Path('mathieu_numerics'))
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    quick = args.quick
    m, q = (40, 64) if quick else (128, 1536)
    nvals = np.array([16, 32, 64] if quick else [128, 256, 512])
    energies = np.linspace(-8., 50., 121 if quick else 581)
    svals = s_grid(quick)
    lams = (1., 4., 8.)
    results = compute(lams, svals, nvals, m, q, energies)
    save_data(out_dir, lams, svals, nvals, results, m, q, energies)
    make_figure(out_dir, lams, svals, nvals, results)
    print(f'[DONE] {len(svals)} s-values, files in: {out_dir.resolve()}', flush=True)


if __name__ == '__main__':
    main()
