#!/usr/bin/env python3
"""Analysis of the electron_momentum estimator, with batch-level jackknife errors on every derived quantity.

Inputs (from one diagramc run, given by its output prefix):
  <prefix>_electron_momentum_batches.npy       batch means of the per-sector accumulator (rows = batches, sign last)
  <prefix>_electron_momentum_3d_batches.npy    batch means of the 3D grid, THE SAME ROWS (same samples per row)
  <prefix>_electron_momentum_batches.json      layout, bin edges, k_s, p
  <prefix>_input.json                          the model (A, B, C, phonon energy, dielectric response)
  <prefix>_gs_energy.dat, <prefix>_qp_weights.dat   optional: E0 for the virial check, Z_N for the comparison
The batch files are written by diagramc when measurements.momentum_export_batches > 0 (default 128 rows).

Every quantity F is a function of the normalised batch means (entries divided by the mean sign). Its error is the
delete-one-batch jackknife over the rows: replicates x_b = (B M - m_b)/(B - 1), F_b = F(x_b), and
sigma^2 = (B - 1)/B sum_b (F_b - <F_b>)^2. Correlations between cells, sectors and the sign are included; derived
quantities that combine the radial and the 3D data are consistent because the rows are the same samples.
(latex_notes/electron_momentum_histograms.tex, Sec. "Errors", Option 1.)

What is computed (q = k - p):
  scalars     Z_N^t, Nbar = sum N Z_N, <q^2> (exact) and its binned estimate, <q^2>_N / Z_N per sector;
  virial      E0 = omega Nbar - 3 <T>, <T> = <k^2>/2m (simple Froehlich: A = B, C = 0, one phonon branch, p = 0);
  qp_weights  Z_N^t (time average) against the boundary Z_N of qp_weights;
  first order the N = 1 shell shape W_1(j)/Z_1 against the exact first-order shells (Froehlich);
  soft phonon c of n_1 ~ c/q^2 from the lowest shells, c/Z_0 against alpha/(2 sqrt2 pi^2 sqrt(m omega));
  rho_bar(x)  the angle-averaged one-body density matrix (exact shell transform), N = 1 and N > 1 parts, the bin bound,
              and the tail 2 pi^2 c / x;
  3D          the axis marginals, rho~ along the axes (Re, Im), the cubic harmonics <K4>, <K6> per shell, and at p = 0 a
              chi^2 of 9 O_h-odd numbers (dipoles, the xyz octupole, the axis-exchange and off-diagonal quadrupoles);
              with --hotelling also its p-value from Hotelling's T^2 test (F distribution; needs scipy), which accounts
              for the covariance being estimated from the same B rows.

Usage:
  python momentum_analysis.py PREFIX [-o out.pdf] [--show] [--nfit 4] [--xmax X] [--full M] [--hotelling]
  python momentum_analysis.py --selftest
Writes <prefix>_momentum_analysis.txt (the summary, also printed) and <prefix>_momentum.pdf.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK = "#3a3a38"
MUTED = "#8a897f"


# --------------------------------------------------------------------------------------------------------------------
# jackknife over the batch rows

class Batches:
    """The two exported arrays (same rows) and their delete-one replicates, normalised by the sign column."""

    def __init__(self, A, A3=None):
        self.A, self.A3 = A, A3
        self.B = A.shape[0]
        if self.B < 2:
            raise ValueError("fewer than 2 batch rows")
        if A3 is not None and A3.shape[0] != self.B:
            raise ValueError("the two batch arrays have different numbers of rows")
        self.M = A.mean(0)
        self.M3 = None if A3 is None else A3.mean(0)

    @staticmethod
    def _norm(x):
        return x[..., :-1] / x[..., -1:]

    def mean(self):
        a = self._norm(self.M)
        a3 = None if self.A3 is None else self._norm(self.M3)
        return a, a3

    def replicate(self, b):
        B = self.B
        a = self._norm((B * self.M - self.A[b]) / (B - 1))
        a3 = None if self.A3 is None else self._norm((B * self.M3 - self.A3[b]) / (B - 1))
        return a, a3

    def jackknife(self, F, cov=False):
        """F(a, a3) -> scalar or 1D array. Returns (value at the mean, error[, covariance])."""
        value = np.asarray(F(*self.mean()), dtype=float)
        reps = np.array([np.asarray(F(*self.replicate(b)), dtype=float) for b in range(self.B)])
        d = reps - reps.mean(0)
        fac = (self.B - 1) / self.B
        err = np.sqrt(fac * (d ** 2).sum(0))
        if cov:
            dd = d.reshape(self.B, -1)
            return value, err, fac * dd.T @ dd
        return value, err


def hotelling_pvalue(t2, p, B):
    """One-sample Hotelling test. t2 = S^T C^-1 S with C the jackknife covariance of p linear sums over B rows (exactly
    Hotelling's T^2). Under a zero mean (rows independent, Gaussian), F = (B - p)/(p (B - 1)) T^2 ~ F(p, B - p).
    Returns (F, p-value); nan for B <= p."""
    from scipy import stats          # here: scipy is needed only with --hotelling and by the self-test
    if B <= p:
        return math.nan, math.nan
    F = (B - p) / (p * (B - 1)) * t2
    return F, float(stats.f.sf(F, p, B - p))


# --------------------------------------------------------------------------------------------------------------------
# input

def last_row(path):
    rows = [ln.split() for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    return [float(v) for v in rows[-1]]


def read_qp(path):
    out = {}
    for ln in Path(path).read_text().splitlines():
        if ln.lstrip().startswith("#") or not ln.strip():
            continue
        v = ln.split()
        if len(v) == 4:
            out[int(v[0])] = (float(v[2]), float(v[3]))
    return out


class Run:
    def __init__(self, prefix):
        self.prefix = prefix
        self.meta = json.loads(Path(prefix + "_electron_momentum_batches.json").read_text())
        A = np.load(prefix + "_electron_momentum_batches.npy")
        A3 = np.load(prefix + "_electron_momentum_3d_batches.npy")
        self.batches = Batches(A, A3)
        m = self.meta
        self.ss, self.n_max, self.nr, self.n3 = m["sector_size"], m["n_max"], m["n_bins_r"], m["n_bins_3d"]
        self.p = np.array(m["p"], dtype=float)
        self.redges = np.array(m["radial_edges"], dtype=float)
        self.aedges = np.array(m["axis_edges"], dtype=float)
        self.model = None
        try:
            j = json.loads(Path(prefix + "_input.json").read_text())
            self.model = j["config"]["model"]
        except (OSError, KeyError, ValueError):
            pass
        self.E0 = None
        try:
            self.E0 = last_row(prefix + "_gs_energy.dat")[:2]
        except (OSError, IndexError, ValueError):
            pass
        self.qp = None
        try:
            self.qp = read_qp(prefix + "_qp_weights.dat")
        except OSError:
            pass

    # the simple Froehlich model: A = B, C = 0, one branch; mass, omega, alpha (diel_response is eps*)
    def froehlich(self):
        mo = self.model
        if mo is None or abs(mo["A_LK"] - mo["B_LK"]) > 1e-12 or mo["C_LK"] != 0. or len(mo["ph_energy"]) != 1:
            return None
        m, w, eps = 1. / (2. * mo["A_LK"]), mo["ph_energy"][0], mo["diel_response"][0]
        return {"m": m, "omega": w, "alpha": math.sqrt(m / (2. * w)) / eps}

    # pieces of the normalised acc vector
    def Z(self, a):
        return a[[N * self.ss for N in range(self.n_max + 1)]]

    def radial(self, a):
        return np.array([a[N * self.ss + 10: N * self.ss + 10 + self.nr] for N in range(self.n_max + 1)])

    def q2(self, a, N=None):
        """<|k - p|^2 delta_N> (sector N, or all)."""
        Ns = range(self.n_max + 1) if N is None else [N]
        tot = 0.
        for n in Ns:
            b = n * self.ss
            k, kk, Zn = a[b + 1: b + 4], a[b + 4: b + 7].sum(), a[b]
            tot += kk - 2. * self.p @ k + (self.p @ self.p) * Zn
        return tot

    def cells(self, a3):
        return a3.reshape(self.n3, self.n3, self.n3)


# --------------------------------------------------------------------------------------------------------------------
# transforms and model functions

def shell_moment(lo, hi, n):
    """<r^n> of a uniform density in the shell [lo, hi)."""
    return 3. / (n + 3) * (hi ** (n + 3) - lo ** (n + 3)) / (hi ** 3 - lo ** 3)


def shell_phi(edges, x):
    """Phi_j(x): the angle-averaged transform of a uniform shell, normalised to Phi_j(0) = 1. Shape (len(x), shells);
    the last (unbounded) shell gets 0 at x > 0 (its weight goes into the bound)."""
    lo, hi = edges[:-1], edges[1:]
    x = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.zeros((x.size, lo.size))
    fin = np.isfinite(hi)
    g = lambda y: np.sin(y) - y * np.cos(y)
    for i, xv in enumerate(x):
        if xv == 0.:
            out[i, :] = 1.
            continue
        l, h = lo[fin], hi[fin]
        small = xv * h < 1e-2
        val = np.empty(l.size)
        # series for x r << 1: 1 - x^2 <r^2>/6 + x^4 <r^4>/120
        val[small] = 1. - xv ** 2 * shell_moment(l[small], h[small], 2) / 6. + xv ** 4 * shell_moment(l[small], h[small], 4) / 120.
        big = ~small
        val[big] = 3. * (g(h[big] * xv) - g(l[big] * xv)) / (xv ** 3 * (h[big] ** 3 - l[big] ** 3))
        out[i, fin] = val
    return out


def axis_phi(edges, x):
    """phi_i(x) = (e^{i e_{i+1} x} - e^{i e_i x}) / (i x (e_{i+1} - e_i)), complex, shape (len(x), bins); 0 for the
    unbounded outer bins at x != 0, 1 for every bin at x = 0."""
    lo, hi = edges[:-1], edges[1:]
    x = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.zeros((x.size, lo.size), dtype=complex)
    fin = np.isfinite(lo) & np.isfinite(hi)
    for i, xv in enumerate(x):
        if xv == 0.:
            out[i, :] = 1.
            continue
        d = hi[fin] - lo[fin]
        mid = 0.5 * (hi[fin] + lo[fin])
        # e^{i mid x} sinc(d x / 2): stable for small d x
        out[i, fin] = np.exp(1j * mid * xv) * np.sinc(d * xv / (2. * np.pi))
    return out


def first_order_shape(edges, m, w):
    """W_1^(1)(j) / (alpha/2): the first-order N = 1 shell weights, normalised to 1 over all shells."""
    v = edges / math.sqrt(2. * m * w)
    fin = np.isfinite(v)
    F = np.full(v.shape, math.pi / 4.)                  # F(infinity)
    F[fin] = v[fin] / (2. * (1. + v[fin] ** 2)) + np.arctan(v[fin]) / 2.
    return 4. / math.pi * np.diff(F)


def cubic_k4(u):
    return (u ** 4).sum(-1) - 0.6


def cubic_k6(u):
    return u[..., 0] ** 2 * u[..., 1] ** 2 * u[..., 2] ** 2 + cubic_k4(u) / 22. - 1. / 105.


# --------------------------------------------------------------------------------------------------------------------
# the analysis

def analyse(run, nfit=4, xmax=None, full=0, hotelling=False):
    B = run.batches
    out = {"lines": [], "plots": {}}
    L = out["lines"]
    pr = lambda s="": L.append(s)
    fr = run.froehlich()
    nr, n3 = run.nr, run.n3
    re = run.redges
    dr = np.diff(re)

    pr(f"electron_momentum analysis: {run.prefix}")
    pr(f"  rows (batches) B = {B.B}, samples per row = {run.meta['samples_per_row']}, ranks used = {run.meta['ranks_used']}, "
       f"k_s = {run.meta['k_scale']:.6g}, p = {run.p.tolist()}")
    if fr:
        pr(f"  simple Froehlich: m = {fr['m']:.6g}, omega = {fr['omega']:.6g}, alpha = {fr['alpha']:.6g}")
    else:
        pr("  not the simple Froehlich model (or no _input.json): virial and first-order tests skipped")
    pr()

    # --- scalars
    nsec = run.n_max + 1
    Zv, Ze = B.jackknife(lambda a, a3: run.Z(a))
    Nbar, Nbar_e = B.jackknife(lambda a, a3: np.arange(nsec) @ run.Z(a))
    q2, q2e = B.jackknife(lambda a, a3: run.q2(a))
    pr("scalars")
    pr(f"  Nbar = sum N Z_N^t = {Nbar:.6f} +- {Nbar_e:.6f}   (last sector N >= {run.n_max}: Z = {Zv[-1]:.3e})")
    pr(f"  <q^2> = {q2:.6f} +- {q2e:.6f}")

    def q2_binned(a, a3):
        rad = run.radial(a)[1:].sum(0)
        fin = np.isfinite(re[1:])
        return rad[fin] @ shell_moment(re[:-1][fin], re[1:][fin], 2)
    qb, qbe = B.jackknife(q2_binned)
    last_w, _ = B.jackknife(lambda a, a3: run.radial(a)[1:, -1].sum())
    pr(f"  <q^2> binned (uniform shells, last shell dropped) = {qb:.6f} +- {qbe:.6f}; last-shell weight {last_w:.2e}")
    with np.errstate(invalid="ignore", divide="ignore"):
        per, per_e = B.jackknife(lambda a, a3: np.array([run.q2(a, N) / run.Z(a)[N] for N in range(1, nsec)]))
    pr("  <q^2>_N / Z_N:  " + "  ".join(f"N={N}: {v:.4f}({e:.4f})" for N, v, e in zip(range(1, nsec), per, per_e) if Zv[N] > 0)[:400])
    sr = B.jackknife(lambda a, a3: np.array([run.Z(a).sum() - 1., run.radial(a)[1:].sum() - run.Z(a)[1:].sum(),
                                             a3.sum() - run.Z(a)[1:].sum()]))[0]
    pr(f"  sum rules (should be ~1e-15): sum Z - 1 = {sr[0]:.1e}, radial - Z_{{N>=1}} = {sr[1]:.1e}, 3D - Z_{{N>=1}} = {sr[2]:.1e}")
    pr()
    out["Z"] = (Zv, Ze)

    # --- virial
    if fr and run.E0 is not None and not run.p.any():
        w, m = fr["omega"], fr["m"]
        rhs, rhse = B.jackknife(lambda a, a3: w * (np.arange(nsec) @ run.Z(a)) - 3. * run.q2(a) / (2. * m))
        E0, E0e = run.E0
        pull = (E0 - rhs) / math.hypot(E0e, rhse)
        pr("virial  E0 = omega Nbar - 3 <k^2>/2m")
        pr(f"  gs_energy E0 = {E0:.6f} +- {E0e:.6f};  omega Nbar - 3<T> = {rhs:.6f} +- {rhse:.6f};  pull {pull:+.2f} "
           "(errors in quadrature: different estimators of the same run)")
        if Zv[-1] > 1e-3:
            pr(f"  WARNING: Z of the last sector {Zv[-1]:.2e}: Nbar is underestimated, raise momentum_n_max")
        pr()

    # --- qp_weights
    if run.qp:
        pr("Z_N^t (time average) against qp_weights Z_N (boundary)")
        pulls = []
        for N in range(nsec - 1):
            if N in run.qp and run.qp[N][1] > 0.:
                z, e = run.qp[N]
                pl = (Zv[N] - z) / math.hypot(Ze[N], e)
                pulls.append(pl)
                pr(f"  N = {N:2d}: {Zv[N]:.6f}({Ze[N]:.6f})  qp {z:.6f}({e:.6f})  pull {pl:+.2f}")
        if pulls:
            pr(f"  sum pull^2 = {np.sum(np.square(pulls)):.2f} over {len(pulls)} sectors (correlated: indicative)")
        out["qp"] = run.qp
        pr()

    # --- first-order shape and soft-phonon c
    shape_v, shape_e = B.jackknife(lambda a, a3: run.radial(a)[1] / run.Z(a)[1])
    out["shape"] = (shape_v, shape_e)
    if fr:
        fo = first_order_shape(re, fr["m"], fr["omega"])
        out["shape_first"] = fo
        dev = (shape_v - fo) / np.where(shape_e > 0, shape_e, np.inf)
        pr("first-order shape W_1(j)/Z_1 against the exact first-order shells")
        pr(f"  max |deviation|/err = {np.abs(dev).max():.1f} (bin {np.abs(dev).argmax()}); "
           f"weight-averaged |ratio - 1| = {np.sum(fo * np.abs(shape_v / np.where(fo > 0, fo, np.inf) - 1.)):.3f} "
           "(at alpha >~ 1 the deviation measures the higher orders)")
    rmid = 0.5 * (re[:nfit] + re[1:nfit + 1])

    def soft(a, a3):
        y = run.radial(a)[1, :nfit] / (4. * math.pi * dr[:nfit])
        slope, c = np.polyfit(rmid, y, 1)
        ygt = run.radial(a)[2:, 0].sum() / (4. * math.pi * dr[0])
        return np.array([c, c / run.Z(a)[0], ygt / c])
    (c, cz, gt), (ce, cze, gte) = B.jackknife(soft)
    out["c"] = (c, ce)
    pr(f"soft phonon: linear fit of W_1(j)/(4 pi dr) over the lowest {nfit} shells")
    pr(f"  c = {c:.6g} +- {ce:.2g};  c/Z_0 = {cz:.6g} +- {cze:.2g}", )
    if fr:
        c1 = fr["alpha"] / (2. * math.sqrt(2.) * math.pi ** 2 * math.sqrt(fr["m"] * fr["omega"]))
        pr(f"  first order alpha/(2 sqrt2 pi^2 sqrt(m omega)) = {c1:.6g};  (c/Z_0)/that = {cz / c1:.4f} +- {cze / c1:.4f} "
           "(conjecture: 1)")
    pr(f"  N > 1 at the origin, relative to c: {gt:.4f} +- {gte:.4f} (expected -> 0 with finer shells)")
    pr()

    # --- rho_bar(x)
    ks = run.meta["k_scale"]
    if xmax is None:
        xmax = min(nr / (4. * ks), 20. / ks)
    x = np.linspace(0., xmax, 121)
    Phi = shell_phi(re, x)

    def rhobar(a, a3):
        rad = run.radial(a)
        Z0 = run.Z(a)[0]
        r1 = rad[1] @ Phi.T
        rg = rad[2:].sum(0) @ Phi.T
        return np.concatenate([Z0 + r1 + rg, r1, rg])
    rv, re_ = B.jackknife(rhobar)
    nx = x.size
    bound = np.abs(x) / 2. * (B.mean()[0] is not None and run.radial(B.mean()[0])[1:, :-1].sum(0) @ dr[:-1]) + last_w
    out["rho"] = (x, rv[:nx], re_[:nx], rv[nx:2 * nx], re_[nx:2 * nx], rv[2 * nx:], re_[2 * nx:], bound, Zv[0])
    pr("rho_bar(x), angle-averaged one-body density matrix (exact shell transform)")
    for xi in np.linspace(0, nx - 1, 6).astype(int):
        tail = 2. * math.pi ** 2 * c / x[xi] if x[xi] > 0 else float("nan")
        pr(f"  x = {x[xi]:8.3f}: rho_bar = {rv[xi]:.5f}({re_[xi]:.5f})  rho_1 = {rv[nx + xi]:.5f}  rho_>1 = {rv[2 * nx + xi]:.5f}  "
           f"bin bound {bound[xi]:.1e}  tail 2pi^2 c/x = {tail:.4f}")
    pr()

    # --- 3D
    ae = run.aedges
    cen = np.array(run.meta.get("axis_centers", [])) if "axis_centers" in run.meta else None
    # cell centres in the bounded coordinate u (finite) and in q (finite for every cell)
    u_c = -1. + (2. * np.arange(n3) + 1.) / n3
    q_c = ks * u_c / (1. - np.abs(u_c))
    mx = lambda a3, ax: run.cells(a3).sum(axis=tuple(i for i in range(3) if i != ax))
    marg, marg_e = B.jackknife(lambda a, a3: np.concatenate([mx(a3, 0), mx(a3, 1), mx(a3, 2)]))
    out["marg"] = (q_c, marg.reshape(3, n3), marg_e.reshape(3, n3), ae)
    xa = np.linspace(0., min(xmax, n3 / (2. * ks)), 61)
    ph = axis_phi(ae, xa)

    def rho_axes(a, a3):
        Z0 = run.Z(a)[0]
        r = [Z0 + ph @ mx(a3, ax) for ax in range(3)]
        return np.concatenate([np.concatenate([v.real, v.imag]) for v in r])
    ra, ra_e = B.jackknife(rho_axes)
    ra, ra_e = ra.reshape(3, 2, xa.size), ra_e.reshape(3, 2, xa.size)
    out["rho_axes"] = (xa, ra, ra_e)
    pr("3D grid")
    pr(f"  rho~ along x, y, z at x = {xa[xa.size // 2]:.3f}: Re = " + ", ".join(f"{ra[i, 0, xa.size // 2]:.5f}({ra_e[i, 0, xa.size // 2]:.5f})" for i in range(3))
       + ";  Im = " + ", ".join(f"{ra[i, 1, xa.size // 2]:+.1e}({ra_e[i, 1, xa.size // 2]:.1e})" for i in range(3)))

    # cubic harmonics on 8 coarse shells of the cell centres |q_c|. The cubic grid alone gives <K4>, <K6> != 0 for an
    # isotropic n, so the reference is the isotropic n built from this run's own radial histogram (Monte Carlo through
    # the same cells): the differences measure the anisotropy, and n0 against it tests the two accumulators' consistency
    QX, QY, QZ = np.meshgrid(q_c, q_c, q_c, indexing="ij")
    Qn = np.sqrt(QX ** 2 + QY ** 2 + QZ ** 2)
    U = np.stack([QX, QY, QZ], -1) / Qn[..., None]
    K4, K6 = cubic_k4(U), cubic_k6(U)
    inner = np.ones((n3,) * 3, dtype=bool)
    inner[[0, -1], :, :] = inner[:, [0, -1], :] = inner[:, :, [0, -1]] = False
    n_sh = 8
    group = np.linspace(0, nr - 1, n_sh + 1).astype(int)          # coarse shells: groups of radial bins
    sh_edges = re[group]
    shells = np.clip(np.digitize(Qn, sh_edges[1:-1]), 0, n_sh - 1)

    def harm_of(W):
        res = []
        for s in range(n_sh):
            sel = inner & (shells == s)
            w0 = W[sel].sum()
            with np.errstate(invalid="ignore", divide="ignore"):
                res += [w0, (W[sel] * K4[sel]).sum() / w0, (W[sel] * K6[sel]).sum() / w0]
        return np.array(res)

    def iso_cells(radial_w, n_mc=2_000_000, seed=11):
        rng = np.random.default_rng(seed)
        fin = np.isfinite(re[1:])
        w = np.where(fin, np.maximum(radial_w, 0.), 0.)
        if w.sum() <= 0:
            return np.zeros((n3,) * 3)
        j = rng.choice(nr, size=n_mc, p=w / w.sum())
        lo, hi = re[j], re[j + 1]
        r = np.cbrt(lo ** 3 + rng.random(n_mc) * (hi ** 3 - lo ** 3))      # uniform in the shell volume
        v = rng.normal(size=(n_mc, 3))
        v *= (r / np.linalg.norm(v, axis=1))[:, None]
        uu = v / (np.abs(v) + ks)
        idx = np.clip(np.floor((uu + 1.) / 2. * n3).astype(int), 0, n3 - 1)
        H = np.zeros((n3,) * 3)
        np.add.at(H, (idx[:, 0], idx[:, 1], idx[:, 2]), 1.)
        return H / n_mc * w.sum()
    a_mean = B.mean()[0]
    hiso = harm_of(iso_cells(run.radial(a_mean)[1:].sum(0))).reshape(n_sh, 3)
    hv, he = B.jackknife(lambda a, a3: harm_of(run.cells(a3)))
    hv, he = hv.reshape(n_sh, 3), he.reshape(n_sh, 3)
    out["harm"] = (sh_edges, hv, he, hiso)
    pr("  cubic harmonics on 8 coarse shells of the cell centres, against the isotropic n of the radial histogram "
       "(same cells; the reference's Monte Carlo noise is ~1e-3 relative)")
    for s in range(n_sh):
        if not np.isfinite(hv[s, 1]):
            continue
        pr(f"    |q| in [{sh_edges[s]:.3g}, {sh_edges[s + 1]:.3g}): n0 = {hv[s, 0]:.4e}({he[s, 0]:.1e}) iso {hiso[s, 0]:.4e};  "
           f"<K4> - iso = {hv[s, 1] - hiso[s, 1]:+.5f}({he[s, 1]:.5f});  <K6> - iso = {hv[s, 2] - hiso[s, 2]:+.6f}({he[s, 2]:.6f})")

    # O_h-odd numbers at p = 0
    if not run.p.any():
        sg = np.sign(q_c)
        SX, SY, SZ = np.meshgrid(sg, sg, sg, indexing="ij")
        UX, UY, UZ = np.meshgrid(u_c, u_c, u_c, indexing="ij")
        tests = [("dipole x", SX), ("dipole y", SY), ("dipole z", SZ), ("octupole xyz", SX * SY * SZ),
                 ("quad x^2-y^2", UX ** 2 - UY ** 2), ("quad y^2-z^2", UY ** 2 - UZ ** 2),
                 ("quad xy", UX * UY), ("quad xz", UX * UZ), ("quad yz", UY * UZ)]
        sv, se, sc = B.jackknife(lambda a, a3: np.array([(run.cells(a3) * t).sum() for _, t in tests]), cov=True)
        chi2 = float(sv @ np.linalg.solve(sc, sv))
        out["sym"] = ([n for n, _ in tests], sv, se, chi2)
        pr(f"  O_h test at Gamma: 9 numbers that vanish by cubic symmetry, chi^2 = {chi2:.2f} for 9 dof "
           f"(B = {B.B} rows: the covariance itself has a ~{100 / math.sqrt(2 * (B.B - 1)):.0f}% error)")
        pr("    " + "  ".join(f"{n}: {v / e:+.2f}s" for n, v, e in zip(out["sym"][0], sv, se)))
        if hotelling:
            from scipy import stats
            F, p_F = hotelling_pvalue(chi2, len(tests), B.B)
            out["sym_hotelling"] = (F, p_F)
            pr(f"    Hotelling (covariance from the B rows): F({len(tests)}, {B.B - len(tests)}) = {F:.3f}, p = {p_F:.3f};  "
               f"plain chi^2_{len(tests)} p = {stats.chi2.sf(chi2, len(tests)):.3f}")
    else:
        pr("  symmetry tests: only implemented at p = 0 (O_h); at p != 0 use the little group")
    pr()

    if full > 0:
        full += 1 - full % 2                                   # odd: x = 0 on the grid
        xf = np.linspace(-xmax, xmax, full)
        phf = axis_phi(ae, xf)
        W = run.cells(B.mean()[1])
        rt = run.Z(B.mean()[0])[0] + np.einsum("ijk,ai,bj,ck->abc", W, phf, phf, phf, optimize=True)
        out["full"] = (xf, rt)
        pr(f"full transform on a {full}^3 grid: max |Im rho~| = {np.abs(rt.imag).max():.2e}; rho~(0) = {rt[full // 2, full // 2, full // 2].real:.6f}")
        pr()
    return out


# --------------------------------------------------------------------------------------------------------------------
# plots

def plot(run, res, path, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "text.color": INK, "font.size": 9})
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
    c0, c1, c2 = SERIES_COLORS[:3]

    # (a) Z_N
    a = ax[0, 0]
    Zv, Ze = res["Z"]
    N = np.arange(Zv.size)
    ok = Zv > 0
    a.errorbar(N[ok], Zv[ok], Ze[ok], fmt=SERIES_MARKERS[0], color=c0, ms=4, label="$Z_N^t$ (time average)")
    if "qp" in res:
        qn = sorted(k for k, v in res["qp"].items() if v[0] > 0)
        a.errorbar(np.array(qn) + 0.15, [res["qp"][k][0] for k in qn], [res["qp"][k][1] for k in qn],
                   fmt=SERIES_MARKERS[1], color=c1, ms=4, label="qp_weights $Z_N$")
    a.set_yscale("log"); a.set_xlabel("$N$"); a.set_ylabel("weight"); a.legend(frameon=False); a.set_title("phonon number")

    # (b) N = 1 shell shape
    a = ax[0, 1]
    re = run.redges
    rm = 0.5 * (re[:-2] + re[1:-1])
    sv, se = res["shape"]
    a.errorbar(rm, sv[:-1], se[:-1], fmt=SERIES_MARKERS[0], color=c0, ms=3, label="$W_1(j)/Z_1$")
    if "shape_first" in res:
        a.plot(rm, res["shape_first"][:-1], "-", color=c1, label="first order")
    a.set_xscale("log"); a.set_xlabel("$|k-p|$"); a.set_ylabel("shell weight"); a.legend(frameon=False)
    a.set_title("$N = 1$ shells")

    # (c) rho_bar
    a = ax[0, 2]
    x, rv, rerr, r1, r1e, rg, rge, bound, Z0 = res["rho"]
    a.errorbar(x[1:], rv[1:] - Z0, rerr[1:], color=c0, label=r"$\bar\rho - Z_0$")
    a.plot(x[1:], r1[1:], "-", color=c1, label=r"$\bar\rho_1$")
    a.plot(x[1:], rg[1:], "-", color=c2, label=r"$\bar\rho_{>1}$")
    c = res["c"][0]
    a.plot(x[1:], 2 * math.pi ** 2 * c / x[1:], "--", color=MUTED, label=r"$2\pi^2 c/x$")
    a.fill_between(x[1:], 1e-12, bound[1:], color=MUTED, alpha=0.2, label="bin bound")
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(bottom=max(1e-5, 0.5 * np.min(np.abs(rv[1:] - Z0)[rv[1:] - Z0 > 0], initial=1e-5)))
    a.set_xlabel("$x$"); a.legend(frameon=False, fontsize=7); a.set_title("one-body density matrix")

    # (d) marginals
    a = ax[1, 0]
    q_c, mv, me, ae = res["marg"]
    width = np.diff(ae)
    inner = np.isfinite(width)
    for i, lab in enumerate("xyz"):
        a.errorbar(q_c[inner] + 0.01 * i, mv[i][inner] / width[inner], me[i][inner] / width[inner],
                   fmt=SERIES_MARKERS[i], color=SERIES_COLORS[i], ms=3, label=f"$w_{lab}$")
    a.set_yscale("log"); a.set_xlabel("$q_a$"); a.set_ylabel("marginal density"); a.legend(frameon=False)
    a.set_title("axis marginals ($N \\geq 1$)")

    # (e) central slice of the 3D density in u coordinates
    a = ax[1, 1]
    n3 = run.n3
    W = run.cells(run.batches.mean()[1])
    sl = W[:, :, n3 // 2 - 1: n3 // 2 + 1].sum(2)
    im = a.imshow(np.log10(np.maximum(sl.T, 1e-12)), origin="lower", extent=[-1, 1, -1, 1], cmap="viridis")
    fig.colorbar(im, ax=a, label="log10 weight")
    a.set_xlabel("$u_x$"); a.set_ylabel("$u_y$"); a.set_title("central $q_z$ slab, bounded coordinates")

    # (f) symmetry pulls
    a = ax[1, 2]
    if "sym" in res:
        names, sv, se, chi2 = res["sym"]
        a.errorbar(np.arange(len(names)), sv / se, np.ones(len(names)), fmt="o", color=c0, ms=4)
        a.axhline(0, color=MUTED, lw=0.8)
        a.set_xticks(np.arange(len(names)), names, rotation=45, ha="right")
        a.set_ylabel("value / error")
        title = f"$O_h$-odd numbers, $\\chi^2 = {chi2:.1f}$ / 9"
        if "sym_hotelling" in res:
            title += f", $p_F = {res['sym_hotelling'][1]:.3f}$"
        a.set_title(title)
    else:
        x_, ra, ra_e = res["rho_axes"]
        for i, lab in enumerate("xyz"):
            a.plot(x_, ra[i, 0], color=SERIES_COLORS[i], label=f"Re, {lab}")
        a.legend(frameon=False); a.set_title(r"$\tilde\rho$ along the axes")
    fig.suptitle(Path(run.prefix).name, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    print(f"wrote {path}")
    if show:
        plt.show()


# --------------------------------------------------------------------------------------------------------------------
# self-test

def selftest():
    rng = np.random.default_rng(7)
    ok = True

    # 1. the jackknife of a linear F of the normalised means equals the delta-method a^T C a for a constant sign column
    B, n = 64, 5
    X = rng.normal(size=(B, n))
    A = np.hstack([X, np.ones((B, 1))])
    a_vec = rng.normal(size=n)
    v, e = Batches(A).jackknife(lambda x, _: a_vec @ x)
    C = np.cov(X, rowvar=False, ddof=1) / B
    ref = math.sqrt(a_vec @ C @ a_vec)
    good = abs(e - ref) < 1e-12 * ref and abs(v - a_vec @ X.mean(0)) < 1e-12
    print(f"  [{'PASS' if good else 'FAIL'}] linear F: jackknife error {e:.10g} = sqrt(a^T C a) {ref:.10g}")
    ok &= good

    # 2. axis transform of a histogrammed Gaussian against exp(-s^2 x^2 / 2), within the bin bound
    s, ks, n3 = 0.7, 0.8, 64
    u = np.linspace(-1, 1, n3 + 1)
    with np.errstate(divide="ignore"):
        edges = ks * u / (1 - np.abs(u))
    q = rng.normal(scale=s, size=400000)
    w = np.histogram(q, bins=np.concatenate([[-np.inf], edges[1:-1], [np.inf]]))[0] / q.size
    x = np.linspace(0, 3, 13)
    rt = axis_phi(edges, x) @ w
    width = np.diff(edges)
    fin = np.isfinite(width)
    bnd = np.abs(x) * (w[fin] @ width[fin]) + w[~fin].sum() + 3. / math.sqrt(q.size)
    dev = np.abs(rt - np.exp(-0.5 * s ** 2 * x ** 2))
    good = bool(np.all(dev <= bnd))
    print(f"  [{'PASS' if good else 'FAIL'}] axis transform of a Gaussian: max deviation {dev.max():.2e}, within the bin bound")
    ok &= good

    # 3. radial transform of a Gaussian (3D, shells) against exp(-s^2 x^2 / 2)
    nr = 64
    ur = np.arange(nr + 1) / nr
    with np.errstate(divide="ignore"):
        redges = ks * ur / (1 - ur)
    r = np.linalg.norm(rng.normal(scale=s, size=(400000, 3)), axis=1)
    wr = np.histogram(r, bins=np.concatenate([redges[:-1], [np.inf]]))[0] / r.size
    rb = shell_phi(redges, x) @ wr
    bnd = np.abs(x) / 2 * (wr[:-1] @ np.diff(redges)[:-1]) + wr[-1] + 3. / math.sqrt(r.size)
    dev = np.abs(rb - np.exp(-0.5 * s ** 2 * x ** 2))
    good = bool(np.all(dev <= bnd))
    print(f"  [{'PASS' if good else 'FAIL'}] radial shell transform of a Gaussian: max deviation {dev.max():.2e}, within the bin bound")
    ok &= good

    # 4. the first-order shells sum to 1
    fo = first_order_shape(redges, 1., 1.)
    good = abs(fo.sum() - 1.) < 1e-12
    print(f"  [{'PASS' if good else 'FAIL'}] first-order shells sum to 1 ({fo.sum():.15f})")
    ok &= good

    # 5. Hotelling p-values of the O_h-type chi^2 (jackknife covariance of p linear sums) are uniform under a zero mean
    try:
        from scipy import stats
    except ImportError:
        print("  [SKIP] Hotelling p-values: scipy not available")
        return ok
    n_sets, Bh, p = 2000, 40, 9
    L = rng.normal(size=(p, p)) / math.sqrt(p) + np.eye(p)                  # correlated columns
    pv, pchi = np.empty(n_sets), np.empty(n_sets)
    for i in range(n_sets):
        X = rng.normal(size=(Bh, p)) @ L.T
        v, _, c = Batches(np.hstack([X, np.ones((Bh, 1))])).jackknife(lambda x, _: x, cov=True)
        t2 = float(v @ np.linalg.solve(c, v))
        pv[i] = hotelling_pvalue(t2, p, Bh)[1]
        pchi[i] = stats.chi2.sf(t2, p)
    frac, tol = np.mean(pv < 0.05), 3 * math.sqrt(0.05 * 0.95 / n_sets)
    good = abs(frac - 0.05) < tol and abs(pv.mean() - 0.5) < 0.02
    print(f"  [{'PASS' if good else 'FAIL'}] Hotelling p-values uniform under a zero mean ({n_sets} sets of B = {Bh}): "
          f"P(p < 0.05) = {frac:.3f} (0.05 +- {tol:.3f}), mean p = {pv.mean():.3f};  plain chi^2: P(p < 0.05) = "
          f"{np.mean(pchi < 0.05):.3f}")
    ok &= good
    return ok


# --------------------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", nargs="?", help="the run's output prefix (the part before _electron_momentum_...)")
    ap.add_argument("-o", "--output", help="the pdf (default <prefix>_momentum.pdf)")
    ap.add_argument("--show", action="store_true", help="also open the figure")
    ap.add_argument("--nfit", type=int, default=4, help="shells in the fit of c (default 4)")
    ap.add_argument("--xmax", type=float, default=None, help="largest x of the transforms (default min(n_r/4k_s, 20/k_s))")
    ap.add_argument("--full", type=int, default=0, help="also the full 3D transform on an M^3 grid (mean only)")
    ap.add_argument("--hotelling", action="store_true",
                    help="also the Hotelling F-test p-value of the O_h chi^2 (needs scipy)")
    ap.add_argument("--selftest", action="store_true", help="run the self-test and exit")
    args = ap.parse_args()
    if args.selftest:
        print("momentum_analysis self-test")
        sys.exit(0 if selftest() else 1)
    if not args.prefix:
        ap.error("a prefix is required (or --selftest)")
    run = Run(args.prefix)
    res = analyse(run, nfit=args.nfit, xmax=args.xmax, full=args.full, hotelling=args.hotelling)
    text = "\n".join(res["lines"])
    print(text)
    Path(args.prefix + "_momentum_analysis.txt").write_text(text + "\n")
    print(f"wrote {args.prefix}_momentum_analysis.txt")
    plot(run, res, args.output or args.prefix + "_momentum.pdf", args.show)


if __name__ == "__main__":
    main()
