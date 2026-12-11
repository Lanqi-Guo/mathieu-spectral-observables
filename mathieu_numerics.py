from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.interpolate import PchipInterpolator
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.optimize import brentq

try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

PI = np.pi

LORENTZ, COMPACT_C1, HAT, POWER = 0, 1, 2, 3


def kernel_lorentzian(x, eta=1.0):
    return (eta / PI) / (eta * eta + np.asarray(x) ** 2)


def kernel_cpt_c1(x):
    z = np.maximum(0.0, 1.0 - (np.asarray(x) / 4.0) ** 2)
    return (15.0 / 64.0) * z ** 2


def kernel_hat(x):
    return 0.25 * np.maximum(0.0, 1.0 - np.abs(np.asarray(x)) / 4.0)


def kernel_box(x):
    # Endpoint values do not affect the Bloch integrals.
    return 0.125 * (np.abs(np.asarray(x)) <= 4.0).astype(float)


def kernel_power(x, s):
    return (1.0 + np.asarray(x) ** 2) ** (-0.5 * s)


def midpoint_nodes(Q):
    return (np.arange(int(Q), dtype=float) + 0.5) * (PI / Q)


def _fourier_indices(N):
    # Fourier indices agree with I_N in the manuscript for odd and even N.
    return np.arange(-(N // 2), (N + 1) // 2, dtype=np.float64)


def bloch_eigs_continuum(lam, M, xi, num_bands=None):
    """Continuum Mathieu fiber eigenvalues via symmetric tridiagonal LAPACK."""
    xi = np.asarray(xi, dtype=float)
    n = np.arange(-M, M + 1, dtype=float)
    size = len(n)
    k = size if num_bands is None else min(int(num_bands), size)
    out = np.empty((len(xi), k))
    off = np.full(size - 1, float(lam))
    for r, x in enumerate(xi):
        diag = (x + 2.0 * PI * n) ** 2
        if k == size:
            out[r] = eigh_tridiagonal(
                diag, off, eigvals_only=True, check_finite=False,
                lapack_driver="sterf"
            )
        else:
            out[r] = eigh_tridiagonal(
                diag, off, eigvals_only=True, check_finite=False,
                select="i", select_range=(0, k - 1)
            )
    return out


def bloch_eigs_discrete(lam, N, xi, num_bands=None, batch_size=32):
    """Eigenvalues of the cyclic Hermitian Fourier matrix.

    Use the sine-squared dispersion. When k < N, compute the lowest k
    eigenvalues with a Hermitian subset solver, retaining the cyclic coupling.
    """ 
    if N < 3:
        raise ValueError("N >= 3 is required for the cyclic matrix formula.")
    xi = np.asarray(xi, dtype=float)
    n = _fourier_indices(N)
    assert len(n) == N
    k = N if num_bands is None else min(int(num_bands), N)
    out = np.empty((len(xi), k), dtype=float)
    base = np.zeros((N, N), dtype=float)
    idx = np.arange(N - 1)
    base[idx, idx + 1] = lam
    base[idx + 1, idx] = lam
    base[0, -1] += lam
    base[-1, 0] += lam
    diag_idx = np.arange(N)

    if k == N:
        for start in range(0, len(xi), batch_size):
            end = min(len(xi), start + batch_size)
            q = xi[start:end, None] + 2.0 * PI * n[None, :]
            diag = 4.0 * (N ** 2) * np.sin(q / (2.0 * N)) ** 2
            mat = np.broadcast_to(base, (end - start, N, N)).copy()
            mat[:, diag_idx, diag_idx] = diag
            out[start:end] = np.linalg.eigvalsh(mat)
    else:
        for r, x in enumerate(xi):
            q = x + 2.0 * PI * n
            mat = base.copy()
            mat[diag_idx, diag_idx] = 4.0 * (N ** 2) * np.sin(q / (2.0 * N)) ** 2
            out[r] = eigh(mat, eigvals_only=True,
                          subset_by_index=(0, k - 1), check_finite=False,
                          driver="evr")
    return out


if NUMBA_AVAILABLE:
    @njit(parallel=True, cache=True)
    def _observable_numba(eig, energy, kind, parameter):
        nq, nb = eig.shape
        out = np.empty(len(energy), dtype=np.float64)
        for ie in prange(len(energy)):
            val = 0.0
            for iq in range(nq):
                rowsum = 0.0
                for j in range(nb):
                    x = energy[ie] - eig[iq, j]
                    if kind == 0:
                        f = (parameter / np.pi) / (parameter ** 2 + x * x)
                    elif kind == 1:
                        u = max(0.0, 1.0 - (x / 4.0) ** 2)
                        f = 15.0 / 64.0 * u * u
                    elif kind == 2:
                        f = 0.25 * max(0.0, 1.0 - abs(x) / 4.0)
                    else:
                        f = (1.0 + x * x) ** (-0.5 * parameter)
                    rowsum += f
                val += rowsum
            out[ie] = val / nq
        return out


def evaluate_observable(eigs, energies, kind, parameter=1.0):
    """Half-zone normalized fiber trace, (1/pi) integral_0^pi."""
    energies = np.asarray(energies, dtype=np.float64).reshape(-1)
    eigs = np.ascontiguousarray(eigs, dtype=np.float64)
    if NUMBA_AVAILABLE:
        return _observable_numba(eigs, energies, int(kind), float(parameter))
    vals = np.zeros(len(energies))
    for a in range(0, len(energies), 16):
        E = energies[a:a + 16, None, None]
        for b in range(0, len(eigs), 48):
            x = E - eigs[None, b:b + 48, :]
            if kind == LORENTZ:
                z = kernel_lorentzian(x, parameter)
            elif kind == COMPACT_C1:
                z = kernel_cpt_c1(x)
            elif kind == HAT:
                z = kernel_hat(x)
            else:
                z = kernel_power(x, parameter)
            vals[a:a + len(E)] += z.sum(axis=(1, 2))
    return vals / len(eigs)


# Free-particle tail corrections for the continuum fiber truncation.
# Retaining Fourier modes -M,...,M corresponds to q_c=(2M+1)pi.
# Integrate the leading endpoint term analytically and apply quadrature
# to the remainder.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(96)


def free_tail_power(E_grid, M, s):
    if s <= 0.5:
        raise ValueError("The continuum free DOS tail needs s > 1/2.")
    E = np.asarray(E_grid, dtype=float).reshape(-1, 1)
    u_max = 1.0 / ((2 * M + 1) * PI)
    u = 0.5 * u_max * (_GL_NODES + 1.0)
    w = 0.5 * u_max * _GL_WEIGHTS
    u2 = u[None, :] ** 2
    denom = u2 ** 2 + (1.0 - E * u2) ** 2
    correction = np.expm1(-0.5 * s * np.log(denom))
    lead = u_max ** (2 * s - 1) / (2 * s - 1)
    rest = (correction * u[None, :] ** (2 * s - 2)) @ w
    return (lead + rest) / PI


def free_tail_lorentzian(E_grid, M, eta):
    E = np.asarray(E_grid, dtype=float).reshape(-1, 1)
    u_max = 1.0 / ((2 * M + 1) * PI)
    u = 0.5 * u_max * (_GL_NODES + 1.0)
    w = 0.5 * u_max * _GL_WEIGHTS
    u2 = u[None, :] ** 2
    integrand = u2 / ((1.0 - E * u2) ** 2 + (eta * u2) ** 2)
    return eta / (PI ** 2) * (integrand @ w)


def continuous_reference(eigs, energies, M, kind, param=1.0):
    v = evaluate_observable(eigs, energies, kind, param)
    if kind == POWER:
        v += free_tail_power(energies, M, param)
    elif kind == LORENTZ:
        v += free_tail_lorentzian(energies, M, param)
    return v


def _sample_band_edges(fibers_0pi):
    """Flatten sorted [lower0, upper0, lower1, upper1, ...] edges."""
    a, b = fibers_0pi
    return np.column_stack((np.minimum(a, b), np.maximum(a, b))).ravel()


def continuous_edges(lam, M, bands=8):
    return _sample_band_edges(bloch_eigs_continuum(lam, M,
                                  np.array([0.0, PI]), num_bands=bands))


def discrete_edges(lam, N, bands=8):
    return _sample_band_edges(bloch_eigs_discrete(lam, N,
                                  np.array([0.0, PI]), num_bands=bands))


def integrated_dos_monotone(xi_grid, bands, energies):
    """Compute the IDS from monotone Mathieu band functions on [0, pi].

    Use PCHIP interpolation and bracketed root finding to locate
    energy crossings.
    """
    xi_grid = np.asarray(xi_grid)
    bands = np.asarray(bands)
    energies = np.asarray(energies)
    ids = np.zeros(len(energies))
    for j in range(bands.shape[1]):
        mu = bands[:, j]
        inc = bool(mu[-1] > mu[0])
        lo, hi = float(np.min([mu[0], mu[-1]])), float(np.max([mu[0], mu[-1]]))
        if hi - lo <= 1e-11 * max(1, abs(lo), abs(hi)):
            raise RuntimeError(f"Band {j} looks flat; IDS crossing method invalid.")
        monotone_mu = mu if inc else -mu
        tol = 2e-9 * max(1.0, np.max(np.abs(mu)))
        if np.min(np.diff(monotone_mu)) < -tol:
            raise RuntimeError(f"Band {j} is not monotone on the half zone.")
        spline = PchipInterpolator(xi_grid, mu, extrapolate=False)
        ids += (energies >= hi).astype(float)
        for ei in np.where((energies > lo) & (energies < hi))[0]:
            v = float(energies[ei])
            if inc:
                t = int(np.searchsorted(mu, v, side="right") - 1)
            else:
                t = int(np.searchsorted(-mu, -v, side="right") - 1)
            t = min(max(t, 0), len(xi_grid) - 2)
            root = brentq(lambda xx: float(spline(xx) - v),
                          float(xi_grid[t]), float(xi_grid[t + 1]),
                          xtol=1e-13, rtol=1e-13)
            ids[ei] += (root if inc else PI - root) / PI
    return ids


def box_observable(xi_grid, bands, energies, half_width=4.0):
    energies = np.asarray(energies)
    hi = integrated_dos_monotone(xi_grid, bands, energies + half_width)
    lo = integrated_dos_monotone(xi_grid, bands, energies - half_width)
    return (hi - lo) / (2.0 * half_width)


def box_aligned_grid(base_energies, continuum_edges, discrete_edges_now,
                     window=(-8, 50), half_width=4):
    """Add energy samples near continuum and discrete band edges shifted by the box half-width."""
    left, right = window
    special = []
    for ce, de in zip(continuum_edges, discrete_edges_now):
        if not np.isfinite(ce) or not np.isfinite(de):
            continue
        width = max(abs(de - ce), 1e-9)
        for sign in (-1.0, 1.0):
            xc = ce + sign * half_width
            xd = de + sign * half_width
            for center in (xc, xd):
                for t in (-2, -1, -0.5, 0, 0.5, 1, 2):
                    x = center + t * width
                    if left <= x <= right:
                        special.append(x)
    return np.unique(np.r_[base_energies, special])


def run_exp1(out_dir, quick=False):
    Nvals = np.array([16, 32, 64, 128] if quick else
                     [16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    D2, D15 = [], []
    for N in Nvals:
        q_end = PI * N
        for s, target in ((2.0, D2), (1.5, D15)):
            def diff(q):
                e_d = 4.0 * N * N * np.sin(q / (2.0 * N)) ** 2
                return (1.0 + e_d ** 2) ** (-s / 2) - (1.0 + q ** 4) ** (-s / 2)

            pts = sorted(set(x for x in (0.0, 1.0, 10.0, 100.0, q_end) if x <= q_end))
            with warnings.catch_warnings():
                warnings.simplefilter("error", IntegrationWarning)
                bulk = sum(quad(diff, a, b, epsabs=1e-13, epsrel=2e-12, limit=400)[0]
                           for a, b in zip(pts[:-1], pts[1:]))
            # Use q=1/u to express the infinite tail as an integral over [0,1/q_end].
            def tail_u(u):
                if u <= 0:
                    return 0.0
                # Under q=1/u, the tail integrand is u^(2s-2)/(1+u^4)^(s/2).
                return u ** (2 * s - 2) * (1.0 + u ** 4) ** (-s / 2)
            tail = quad(tail_u, 0.0, 1.0 / q_end,
                        epsabs=1e-14, epsrel=1e-12)[0]
            target.append((bulk - tail) / PI)
    D2 = np.array(D2)
    D15 = np.array(D15)
    chosen = Nvals >= (32 if quick else 128)
    slope, intercept = np.polyfit(np.log(Nvals[chosen]), Nvals[chosen] ** 2 * D15[chosen], 1)
    print(f"[Exp 1] s=2, N={Nvals[-1]}: N^2 D_N={Nvals[-1]**2*D2[-1]:.9f}"
          f" (theory {1/(16*math.sqrt(2)):.9f})")
    print(f"[Exp 1] s=3/2 slope {slope:.9f}"
          f" (theory {1/(8*PI):.9f})")
    np.savetxt(out_dir / "exp1_free_calibration.csv",
               np.c_[Nvals, D2, D15, Nvals**2*D2, Nvals**2*D15],
               delimiter=",", header="N,D_s2,D_s1p5,N2D_s2,N2D_s1p5", comments="")
    return dict(N=Nvals, D2=D2, D15=D15, slope=slope, intercept=intercept)


def run_exp2_exp3(out_dir, lam, M, Q, Q_box, quick=False):
    Egrid = np.linspace(-8.0, 50.0, 581)
    Nvals = np.array([16, 32, 64] if quick else [16, 32, 64, 128, 256, 512])
    svals = [0.75, 1.0, 1.25, 1.5, 2.0]
    kernels = {"L1": (LORENTZ, 1.0), "Ocpt": (COMPACT_C1, 1.0),
               "Ohat": (HAT, 1.0)}
    edges_c = continuous_edges(lam, M, bands=8)
    edges_visible = edges_c[(edges_c >= -8) & (edges_c <= 50)]
    print("[Exp 2] continuum band edges:", np.round(edges_visible, 6))

    xi = midpoint_nodes(Q)
    eigc = bloch_eigs_continuum(lam, M, xi)
    ref_reg = {k: continuous_reference(eigc, Egrid, M, *v)
               for k, v in kernels.items()}
    ref_decay = {s: continuous_reference(eigc, Egrid, M, POWER, s)
                 for s in svals}

    xb = np.linspace(0, PI, Q_box)
    cb = bloch_eigs_continuum(lam, M, xb, num_bands=8)
    err_reg = {k: [] for k in [*kernels, "Obox"]}
    err_dec = {s: [] for s in svals}
    profiles = {}
    box_locations = []

    for N in Nvals:
        eigd = bloch_eigs_discrete(lam, N, xi)
        for key, (kind, par) in kernels.items():
            discrete = evaluate_observable(eigd, Egrid, kind, par)
            err_reg[key].append(float(np.max(np.abs(discrete - ref_reg[key]))))
            if key == "L1" and N in ([16, 32, 64] if quick else [16, 64, 256]):
                profiles[N] = discrete
        for s in svals:
            discrete = evaluate_observable(eigd, Egrid, POWER, s)
            err_dec[s].append(float(np.max(np.abs(discrete - ref_decay[s]))))

        # Compute the box observable from band occupations and sample the
        # error near continuum and discrete band edges.
        db = bloch_eigs_discrete(lam, N, xb, num_bands=8)
        ed = discrete_edges(lam, N, bands=8)
        E_box = box_aligned_grid(Egrid, edges_c, ed)
        vb = box_observable(xb, db, E_box)
        vc = box_observable(xb, cb, E_box)
        boxerr = np.abs(vb - vc)
        imax = int(np.argmax(boxerr))
        err_reg["Obox"].append(float(boxerr[imax]))
        box_locations.append(float(E_box[imax]))
        print(f"[Exp 2/3] N={N:4d}: box max {boxerr[imax]:.5e}"
              f" at E={E_box[imax]:.7f}; {len(E_box)} test energies")

    for k in err_reg:
        err_reg[k] = np.array(err_reg[k])
        p = np.log2(err_reg[k][:-1] / err_reg[k][1:])
        print(f"[Exp 3b] {k:4s}: consecutive orders {np.round(p,3)}")
    for s in svals:
        err_dec[s] = np.array(err_dec[s])
        p = np.log2(err_dec[s][:-1] / err_dec[s][1:])
        print(f"[Exp 3a] s={s:<4}: consecutive orders {np.round(p,3)}")

    cols = [Nvals, *[err_dec[s] for s in svals],
            *[err_reg[k] for k in ("L1", "Ocpt", "Ohat", "Obox")], box_locations]
    np.savetxt(out_dir / "exp3_errors.csv", np.array(cols).T, delimiter=",",
               header="N,s0p75,s1,s1p25,s1p5,s2,L1,Ocpt,Ohat,Obox,Obox_max_E", comments="")

    N_fixed = np.array([16, 32, 64] if quick else [32, 64, 128, 256, 512, 1024])
    E_fixed = np.array([0.0, 8.0])
    Qf = 72 if quick else 256
    Mf = max(48, M) if quick else max(256, M)
    xif = midpoint_nodes(Qf)
    cf = bloch_eigs_continuum(lam, Mf, xif)
    rf = continuous_reference(cf, E_fixed, Mf, POWER, 1.5)
    df = np.empty((len(N_fixed), len(E_fixed)))
    for k, N in enumerate(N_fixed):
        d = bloch_eigs_discrete(lam, int(N), xif)
        df[k] = evaluate_observable(d, E_fixed, POWER, 1.5) - rf
    for j, E in enumerate(E_fixed):
        if len(N_fixed) >= 4:
            sl, _ = np.polyfit(np.log(N_fixed[-4:]), N_fixed[-4:] ** 2*df[-4:,j], 1)
            print(f"[Exp 3a] E={E}: exploratory s=1.5 log slope {sl:.6f}")
    np.savetxt(out_dir / "exp3_fixed_energy.csv",
               np.c_[N_fixed, df], delimiter=",",
               header="N,D_s1p5_E0,D_s1p5_E8", comments="")
    return dict(Egrid=Egrid, N=Nvals, edges=edges_visible,
                continuum_L1=ref_reg["L1"], profiles=profiles,
                err_decay=err_dec, err_reg=err_reg,
                N_fixed=N_fixed, diff_fixed=df)


def run_exp4(out_dir, lam, M, quick=False, max_n=512, tolerance=0.015):
    edge_all = continuous_edges(lam, M, bands=8)
    E_edge = float(edge_all[2])  # Lower edge of the second band (about 16.9754)
    E_int = 25.0                # Interior point of the second band
    if not edge_all[2] < E_int < edge_all[3]:
        raise RuntimeError("Selected E_int is not in the second band.")

    N_shift = [32, 64] if quick else [64, 128, 256, 512]
    shift = []
    for N in N_shift:
        e_discrete = discrete_edges(lam, N, bands=8)[2]
        shift.append(N*N*(e_discrete - E_edge))
    print("[Exp 4] second band lower edge", E_edge)
    print("[Exp 4] band edge scaled shifts", list(zip(N_shift, np.round(shift, 8))))
    np.savetxt(out_dir / "exp4_edge_shift.csv",
               np.c_[N_shift, shift], delimiter=",", header="N,N2_delta_edge", comments="")

    eta_vals = np.array([1.0, .25] if quick else [1, .5, .25, .125, .0625, .03125])
    records = []
    for eta in eta_vals:
        Q = max(80, math.ceil(16 / eta)) if quick else max(1536, math.ceil(128 / eta))
        xi = midpoint_nodes(Q)
        nearby = [e for e in edge_all if -8 <= e <= 50]
        Eparts = [np.linspace(-8, 50, 161 if quick else 581), [E_edge, E_int]]
        for ed in nearby:
            Eparts.append(np.linspace(ed - 3*eta, ed + 3*eta, 15 if quick else 41))
        Eg = np.unique(np.concatenate(Eparts))
        idx_edge = int(np.argmin(abs(Eg - E_edge)))
        idx_int = int(np.argmin(abs(Eg - E_int)))
        ec = bloch_eigs_continuum(lam, M, xi)
        reference = continuous_reference(ec, Eg, M, LORENTZ, eta)

        gridN = [16, 32, 64] if quick else [64, 128, 256, 512]
        gridN = [n for n in gridN if n <= max_n]
        estimates = []
        passed = False
        for N in gridN:
            ed = bloch_eigs_discrete(lam, N, xi)
            diff = evaluate_observable(ed, Eg, LORENTZ, eta) - reference
            est = np.array([float(N*N*np.max(np.abs(diff))),
                            float(N*N*diff[idx_edge]),
                            float(N*N*diff[idx_int])])
            estimates.append((N, est))
            if len(estimates) >= 3:
                old = estimates[-2][1]
                new = est
                relmax = abs(new[0] - old[0]) / max(abs(new[0]), 1e-12)
                reledge = abs(new[1] - old[1]) / max(abs(new[1]), 1e-12)
                if max(relmax, reledge) < tolerance:
                    passed = True
                    break
        Nused, (cmax, cedge, cint) = estimates[-1]
        relmax = float("nan")
        reledge = float("nan")
        if len(estimates) >= 2:
            old = estimates[-2][1]
            relmax = abs(cmax - old[0]) / max(abs(cmax), 1e-12)
            reledge = abs(cedge - old[1]) / max(abs(cedge), 1e-12)
        if not passed:
            warnings.warn(f"eta={eta}: no certified N-asymptotic regime up to N={Nused}; "
                          f"reported values remain finite-N ESTIMATES", RuntimeWarning)
        print(f"[Exp 4] eta={eta:.5f}, Q={Q}, N={Nused}, "
              f"max={cmax:.6g}, edge={cedge:+.6g}, interior={cint:+.6g}, "
              f"d_max={relmax:.3%}, d_edge={reledge:.3%}, passed={passed}")
        records.append(dict(eta=float(eta), Q=int(Q), N=int(Nused),
                            Cmax=cmax, Cedge=cedge, Cint=cint,
                            relative_max=relmax, relative_edge=reledge,
                            converged=passed))

    with open(out_dir / "exp4_eta_estimates.json", "w") as f:
        json.dump(records, f, indent=2)
    if len(records) >= 4:
        eta_fit = np.array([a["eta"] for a in records[-4:]])
        cm_fit = np.array([a["Cmax"] for a in records[-4:]])
        ce_fit = np.array([abs(a["Cedge"]) for a in records[-4:]])
        pmax = -np.polyfit(np.log(eta_fit), np.log(cm_fit), 1)[0]
        pedge = -np.polyfit(np.log(eta_fit), np.log(ce_fit), 1)[0]
        print(f"[Exp 4] exploratory eta slopes: max {pmax:.3f}, edge {pedge:.3f}")
    return records


def run_diagnostics(out_dir, lam, M, Q, Q_box, quick=False):
    """Check numerical sensitivity to M, Q, and box-IDS resolution."""
    Et = np.array([-3.03898, 8.0, 16.975404, 25.0])
    q1 = midpoint_nodes(Q)
    q2 = midpoint_nodes(2*Q)
    M2 = 2*M
    c1 = bloch_eigs_continuum(lam, M, q1)
    c2 = bloch_eigs_continuum(lam, M2, q1)
    v1 = continuous_reference(c1, Et, M, POWER, 1.0)
    v2 = continuous_reference(c2, Et, M2, POWER, 1.0)
    deltaM = float(np.max(abs(v1-v2)))

    N_test = 32 if quick else 128
    d1 = bloch_eigs_discrete(lam, N_test, q1)
    d2 = bloch_eigs_discrete(lam, N_test, q2)
    diffQ = float(np.max(abs(evaluate_observable(d1, Et, HAT)
                             -evaluate_observable(d2, Et, HAT))))
    # Check sensitivity to the box-IDS grid resolution.
    x1 = np.linspace(0, PI, Q_box)
    x2 = np.linspace(0, PI, 2*Q_box-1)
    ed = discrete_edges(lam, N_test)
    ec = continuous_edges(lam, M)
    Etest = box_aligned_grid(np.array([0, 8, 25.0]), ec, ed)
    e1 = bloch_eigs_discrete(lam, N_test, x1, num_bands=8)
    e2 = bloch_eigs_discrete(lam, N_test, x2, num_bands=8)
    boxQ = float(np.max(abs(box_observable(x1, e1, Etest)
                             -box_observable(x2, e2, Etest))))
    report = dict(M=int(M), M2=int(M2), power_s1_M_diff=deltaM,
                  Q=int(Q), Q2=int(2*Q), hat_Q_diff=diffQ,
                  Q_box=int(Q_box), Q_box2=int(2*Q_box-1),
                  box_Q_diff=boxQ, N_test=int(N_test))
    print("[Diagnostics]", report)
    with open(out_dir / "diagnostics.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def _style_axes(ax):
    ax.grid(True, alpha=0.23)
    ax.tick_params(labelsize=9)


def make_figures(out_dir, exp1, exp23, exp4):
    # Figure 1: free Laplacian calibration.
    N = exp1["N"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7))
    a.semilogx(N, N*N*exp1["D2"], "o-", ms=4, label="Numerical")
    a.axhline(1/(16*math.sqrt(2)), color="black", ls="--", label=r"$1/(16\sqrt{2})$")
    a.set(xlabel=r"$N$", ylabel=r"$N^2[\mathcal{O}_{1/N}(0)-\mathcal{O}(0)]$", title=r"$s=2$")
    a.legend(fontsize=9); _style_axes(a)
    logN = np.log(N)
    b.plot(logN, N*N*exp1["D15"], "o", ms=4, label="Numerical")
    b.plot(logN, 1/(8*PI)*logN+exp1["intercept"], "k--",
           label=r"Slope $1/(8\pi)$; fitted intercept")
    b.set(xlabel=r"$\log N$", ylabel=r"$N^2[\mathcal{O}_{1/N}(0)-\mathcal{O}(0)]$", title=r"$s=3/2$")
    b.legend(fontsize=9); _style_axes(b)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_free_calibration.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Mathieu spectral profiles and scaled errors.
    E=exp23["Egrid"]
    fig,(a,b)=plt.subplots(2,1,figsize=(9,6),sharex=True)
    for edge in exp23["edges"]:
        a.axvline(edge, lw=.7, color="gray",alpha=.4)
        b.axvline(edge, lw=.7, color="gray",alpha=.4)
    a.plot(E,exp23["continuum_L1"],"k-",label="Continuum")
    for n, vals in exp23["profiles"].items():
        a.plot(E,vals,lw=1.1,label=f"Discrete N={n}")
        b.plot(E,n*n*(vals-exp23["continuum_L1"]),lw=1.1,label=f"N={n}")
    a.set_ylabel(r"$\mathcal{O}_{1/N}(E),\ \mathcal{O}(E)$")
    b.set(xlabel="Energy E",ylabel=r"$N^2[\mathcal{O}_{1/N}(E)-\mathcal{O}(E)]$")
    b.axhline(0,color="gray",ls=":",lw=.8)
    a.legend(ncol=2,fontsize=9);b.legend(ncol=3,fontsize=9)
    _style_axes(a);_style_axes(b);fig.tight_layout()
    fig.savefig(out_dir / "fig2_mathieu_profile.pdf",bbox_inches="tight")
    plt.close(fig)

    # Figure 3: errors for different decay exponents and kernel regularities.
    eps=1.0/exp23["N"]
    fig,(a,b)=plt.subplots(1,2,figsize=(12.4,4.35))
    for s, yy in exp23["err_decay"].items():
        a.loglog(eps,yy,"o-",ms=4,label=f"s={s:g}")
    a.loglog(eps, 0.12*eps**0.5, "k-.", lw=1,
         label=r"Slope $1/2$")
    a.loglog(eps,0.35*eps,"k:",lw=1,label=r"Slope 1")
    a.loglog(eps,0.8*eps**2,"k--",lw=1,label=r"Slope 2")
    a.set(xlabel=r"$\varepsilon=1/N$",ylabel=r"Sampled maximum error $e_N$",
          title=r"Power kernels $\langle x\rangle^{-s}$")
    a.legend(fontsize=8)
    labels={"L1":r"$L_1$ (analytic)","Ocpt":r"$O_{\rm cpt}$ ($C^1$)",
            "Ohat":r"$O_{\rm hat}$ (Lipschitz)",
            "Obox":r"$O_{\rm box}$ (discontinuous)"}
    for key, yy in exp23["err_reg"].items():
        b.loglog(eps,yy,"o-",ms=4,label=labels[key])
    b.loglog(eps,0.8*eps**2,"k--",lw=1,label="Slope 2")
    b.set(xlabel=r"$\varepsilon=1/N$",ylabel=r"Sampled maximum error $e_N$",
          title="Kernel regularity")
    b.legend(fontsize=8)

    for ax in (a,b):
        choose=[n for n in exp23["N"] if n in (16,64,256,512)]
        ax.set_xticks(1.0/np.array(choose))
        ax.set_xticklabels([f"1/{n}" for n in choose])
        ax.minorticks_off()
        _style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_sharpness.pdf",bbox_inches="tight")
    plt.close(fig)

    # Lorentzian-width figure: finite-N estimates of the error coefficients.
    eta=np.array([z["eta"] for z in exp4]);
    cmax=np.array([z["Cmax"] for z in exp4]);
    edge=np.abs(np.array([z["Cedge"] for z in exp4]));
    interior=np.abs(np.array([z["Cint"] for z in exp4]));
    fig, ax=plt.subplots(figsize=(6.5,4.5))
    ax.loglog(eta,cmax,"o-",label=r"$C_N^{\rm max}(\eta)$")
    ax.loglog(eta,edge,"s-",label=r"$|C_N^{\rm edge}(\eta)|$")
    ax.loglog(eta,interior,"^-",label=r"$|C_N^{\rm int}(\eta)|$")
    ax.loglog(eta,1.5*eta**-2,"k--",lw=1,label=r"Reference slope $-2$")
    ax.loglog(eta,1.5*eta**-1.5,"k:",lw=1,label=r"Reference slope $-3/2$")
    for result in exp4:
        if not result["converged"]:
            ax.plot(result["eta"],result["Cmax"],"o",markersize=10,
                    markerfacecolor="none",markeredgecolor="black")
    ax.set(xlabel=r"Lorentzian width $\eta$",
           ylabel=r"Finite-$N$ second-order coefficient estimate")
    ax.invert_xaxis()
    ax.legend(fontsize=8);_style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_eta_scaling.pdf",bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--quick",action="store_true",help="Small numerical smoke run")
    mode.add_argument("--full",action="store_true",help="Full experiments (default)")
    parser.add_argument("--out-dir",type=Path,default=Path("mathieu_numerics"))
    parser.add_argument("--skip-diagnostics",action="store_true")
    args=parser.parse_args()
    quick=args.quick
    out=args.out_dir
    out.mkdir(parents=True,exist_ok=True)
    lam=8.0
    M=40 if quick else 128
    Q=64 if quick else 1536
    Q_box=65 if quick else 1025
    t0=time.time()
    print(f"Starting {'QUICK' if quick else 'FULL'} run: lambda={lam}, M={M}, Q={Q}, "
          f"Q_box={Q_box}; numba={NUMBA_AVAILABLE}",flush=True)
    exp1=run_exp1(out,quick=quick)
    exp23=run_exp2_exp3(out,lam,M,Q,Q_box,quick=quick)
    exp4=run_exp4(out,lam,M,quick=quick,max_n=(64 if quick else 512))
    if not args.skip_diagnostics:
        run_diagnostics(out,lam,M,Q,Q_box,quick=quick)
    make_figures(out,exp1,exp23,exp4)
    print(f"All outputs saved to {out.resolve()} | elapsed {time.time()-t0:.1f}s",flush=True)


if __name__=="__main__":
    main()
