#!/usr/bin/env python3
"""Mixing diagnostics of diagramc chains from the time series written by bin/mixing_trace.

Inputs (one mixing_trace run, given by its output prefix):
  <prefix>_columns.json            column names and run settings (every, steps, ranks, ...)
  <prefix>_rank<r>.npy             one row every `every` steps: step, the monitored scalars (n_int, n_ext, Y2_tau,
                                   rms_w, rms_k, energy), the cumulative proposals/acceptances of every update.
                                   A file cut short (killed run) is read up to its last complete row.
  <prefix>_snapshots_rank<r>.jsonl optional: whole diagrams ("periodic", "n_int_max", "n_int_min")

What is computed, after discarding the rows with step < --burn (default: the first 10% of the run):
  per scalar   the chains' means, their spread, a plain (non-split) R-hat;
               the autocorrelation function rho(t), averaged over the chains, in two versions:
                 global   deviations from the mean over ALL chains: chains sitting at different values (a mode slower
                          than the run) leave a plateau, and tau_int then keeps growing with the window;
                 within   deviations from each chain's own mean: the decorrelation inside a chain;
               tau_int = 1 + 2 sum_{t=1}^{W} rho(t) with Sokal's automatic window (smallest W >= c tau_int(W),
               c = --sokal, default 5), in steps; ESS = total samples / tau_int (in rows);
               blocking: tau_block(b) = b var(block means)/var(x) for block lengths b = 2^k rows, which plateaus at
               tau_int once b >> tau_int (cross-check, also when the Sokal window does not close);
  correlations of n_int with the other scalars: of the raw series and of block means at the n_int tau_int
               (whether the scalars share the slow mode);
  acceptance   per update over the analysed window (summed over the chains), per time block (drift), and for
               add/rm of internal lines as a function of n_int (from the counters of consecutive rows);
  random walk  for the line count N = n_int + n_ext, which only add/rm_int_ph and add/rm_ext_ph change (by +-1;
               cyc_shift and swp_ph keep it): tau_RW = 2 sigma^2(N) / D, D = (r_add + r_rm)/2 from the accepted
               add/rm of both classes per step, the tau_int N would have as a confined diffusion on its own; tau_glob(N)
               / tau_RW >> 1 means it follows a slower hidden coordinate (latex_notes/mixing_diagnostics.tex).
               Checks sum(acc_add - acc_rm) = sum dN over both classes;
  snapshots    the n_int_max / n_int_min diagrams of every chain: lines, line lengths, |w|, rms k.

Usage:
  python mixing_analysis.py PREFIX [--burn STEPS] [--sokal 5] [-o out.pdf] [--show]
  python mixing_analysis.py --selftest
Writes <prefix>_mixing.txt (the summary, also printed) and <prefix>_mixing.pdf.
"""

import argparse
import ast
import glob
import json
import math
import os
import re
import sys

import numpy as np

# validated categorical palette, assigned in fixed order (never cycled), as in the other scripts
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK = "#3a3a38"
MUTED = "#8a897f"


# ---------------------------------------------------------------------------------------------------------------
# reading

def read_npy_rows(path):
    """A 2D float64 npy file; if the header promises more rows than the file holds (a killed run), the complete
    rows that are there."""
    with open(path, "rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"{path}: not an npy file")
        major, _minor = f.read(2)
        hlen = int.from_bytes(f.read(2 if major == 1 else 4), "little")
        header = ast.literal_eval(f.read(hlen).decode("latin1"))
        offset = f.tell()
    if header["descr"] != "<f8" or header["fortran_order"]:
        raise ValueError(f"{path}: expected little-endian float64 in C order")
    rows, cols = header["shape"]
    have = (os.path.getsize(path) - offset) // (8 * cols)
    rows = min(rows, have)
    data = np.fromfile(path, dtype="<f8", count=rows * cols, offset=offset)
    return data.reshape(rows, cols)


def load_run(prefix):
    side = json.load(open(prefix + "_columns.json"))
    files = sorted(glob.glob(prefix + "_rank*.npy"), key=lambda p: int(re.search(r"_rank(\d+)\.npy$", p).group(1)))
    if not files:
        raise FileNotFoundError(f"no {prefix}_rank*.npy")
    chains = [read_npy_rows(p) for p in files]
    for p, a in zip(files, chains):
        if a.shape[1] != len(side["columns"]):
            raise ValueError(f"{p}: {a.shape[1]} columns, the sidecar names {len(side['columns'])}")
    snaps = []
    for p in sorted(glob.glob(prefix + "_snapshots_rank*.jsonl")):
        with open(p) as f:
            snaps += [json.loads(line) for line in f if line.strip()]
    return side, chains, snaps


# ---------------------------------------------------------------------------------------------------------------
# autocorrelation

def autocov(x):
    """biased autocovariance (1/n sum) of a zero-mean series, all lags, via FFT"""
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    return np.fft.irfft(f * np.conj(f), 2 * n)[:n] / n


def acf(chains, center="global"):
    """rho(t) averaged over chains of equal length; center 'global' (mean of all chains) or 'within' (each own)"""
    mu = np.mean([c.mean() for c in chains])
    acc = None
    for c in chains:
        d = c - (mu if center == "global" else c.mean())
        g = autocov(d)
        acc = g if acc is None else acc + g
    acc /= len(chains)
    return acc / acc[0] if acc[0] > 0 else np.zeros_like(acc)


def sokal_tau(rho, c=5.0):
    """tau_int(W) = 1 + 2 sum_{t=1}^W rho(t), at the smallest W >= c tau_int(W). Returns (tau, W, closed, curve);
    closed False: the window never closed within the available lags (tau is then the value at the largest lag
    used, a lower bound if rho is still positive)."""
    curve = 1.0 + 2.0 * np.cumsum(rho[1:])
    W = np.arange(1, len(rho))
    lim = len(rho) // 2                                       # lags beyond n/2 are too noisy to use
    ok = np.nonzero(W[:lim] >= c * curve[:lim])[0]
    if len(ok):
        k = ok[0]
        return curve[k], W[k], True, curve
    k = max(lim - 1, 0)
    return curve[k], W[k], False, curve


def blocking(chains):
    """tau_block(b) = b var(block means)/var(x) for b = 1, 2, 4, ... rows, deviations from the global mean; returns
    (b, tau_block, n_blocks)"""
    mu = np.mean([c.mean() for c in chains])
    var = np.mean([np.mean((c - mu) ** 2) for c in chains])
    n = min(len(c) for c in chains)
    out_b, out_t, out_n = [], [], []
    b = 1
    while n // b >= 4:
        m = n // b
        means = np.concatenate([(c[:m * b] - mu).reshape(m, b).mean(axis=1) for c in chains])
        out_b.append(b)
        out_t.append(b * np.mean(means ** 2) / var if var > 0 else np.nan)
        out_n.append(len(means))
        b *= 2
    return np.array(out_b), np.array(out_t), np.array(out_n)


def rhat_plain(chains):
    """Gelman-Rubin R-hat, not split, not rank-normalised (the cluster's thermalization uses the improved version)"""
    n = min(len(c) for c in chains)
    x = np.array([c[:n] for c in chains])
    means = x.mean(axis=1)
    W = x.var(axis=1, ddof=1).mean()
    B = n * means.var(ddof=1)
    return math.sqrt(((n - 1) / n * W + B / n) / W) if W > 0 else float("nan")


def rw_tau(n_chains, r_up, r_down):
    """Random-walk benchmark for a count n moved by +-1 steps at rates r_up, r_down per step (accepted moves):
    D = (r_up + r_down)/2 per step, sigma^2 = the pooled variance about the global mean, and the integrated
    autocorrelation time of a confined diffusion (Ornstein-Uhlenbeck) with that variance and D,
    tau_RW = 2 sigma^2 / D (convention tau = 1 + 2 sum rho). Returns (tau_RW, sigma^2, D)."""
    mu = np.mean([c.mean() for c in n_chains])
    var = np.mean([np.mean((c - mu) ** 2) for c in n_chains])
    D = 0.5 * (r_up + r_down)
    return (2.0 * var / D if D > 0 else float("nan")), var, D


# ---------------------------------------------------------------------------------------------------------------
# analysis

def analyse(prefix, burn=None, c_sokal=5.0, out=print):
    side, chains, snaps = load_run(prefix)
    cols = side["columns"]
    every = int(side["every"])
    col = {name: i for i, name in enumerate(cols)}
    scalar_names = [n for n in cols[1:] if not (n.endswith("_prop") or n.endswith("_acc"))]
    updates = [n[:-5] for n in cols if n.endswith("_prop")]

    n_common = min(len(c) for c in chains)
    chains = [c[:n_common] for c in chains]
    last_step = chains[0][-1, 0]
    if burn is None:
        burn = 0.1 * last_step
    keep = chains[0][:, 0] >= burn
    if keep.sum() < 16:
        raise ValueError(f"only {keep.sum()} rows after the burn-in of {burn:.3g} steps")
    data = [c[keep] for c in chains]
    n_rows = len(data[0])
    R = {"every": every, "chains": len(data), "rows": n_rows, "burn": burn, "last": last_step, "scalars": {}}

    out(f"mixing analysis of {prefix}: {len(data)} chains, a row every {every} steps")
    out(f"  recorded up to step {last_step:.4g} (rows common to all chains: {n_common}); burn-in {burn:.4g} steps; "
        f"analysed {n_rows} rows = {n_rows * every:.4g} steps per chain")
    out("")
    out(f"  {'scalar':8s} {'mean':>12s} {'chain spread':>12s} {'R-hat':>7s} {'tau_glob':>10s} {'tau_within':>10s} "
        f"{'tau_block':>10s} {'ESS':>8s}   (tau in steps; ESS over all chains, from tau_glob)")
    for s in scalar_names:
        series = [d[:, col[s]] for d in data]
        means = np.array([x.mean() for x in series])
        rho_g, rho_w = acf(series, "global"), acf(series, "within")
        tg, Wg, closed_g, curve_g = sokal_tau(rho_g, c_sokal)
        tw, Ww, closed_w, curve_w = sokal_tau(rho_w, c_sokal)
        bb, tb, nb = blocking(series)
        good = nb >= 16                                      # enough blocks for a usable variance
        tblock = tb[good][-1] if good.any() else float("nan")
        ess = len(series) * n_rows / tg
        R["scalars"][s] = dict(mean=means.mean(), spread=means.std(ddof=1) if len(means) > 1 else 0.0,
                               rhat=rhat_plain(series) if len(series) > 1 else float("nan"),
                               rho_g=rho_g, rho_w=rho_w, tau_g=tg * every, closed_g=closed_g, tau_w=tw * every,
                               closed_w=closed_w, curve_g=curve_g, block_b=bb, block_tau=tb, block_n=nb,
                               tau_block=tblock * every, ess=ess)
        r = R["scalars"][s]
        mark = lambda closed: " " if closed else ">"
        out(f"  {s:8s} {r['mean']:12.6g} {r['spread']:12.4g} {r['rhat']:7.3f} {mark(closed_g)}{r['tau_g']:9.3g} "
            f"{mark(closed_w)}{r['tau_w']:9.3g} {r['tau_block']:10.3g} {ess:8.1f}")
    out("  ('>': the Sokal window did not close within half the series: a lower bound; the run is too short for this mode)")

    # correlations with n_int: raw series, and block means at the n_int tau_int (the slow components)
    out("")
    tau_n_rows = max(1, int(round(R["scalars"]["n_int"]["tau_g"] / every)))
    b_slow = min(tau_n_rows, max(1, n_rows // 8))
    out(f"  correlation with n_int: raw series, and block means of {b_slow} rows = {b_slow * every:.3g} steps")
    x_raw = np.concatenate([d[:, col["n_int"]] for d in data])
    m = n_rows // b_slow
    x_blk = np.concatenate([d[:m * b_slow, col["n_int"]].reshape(m, b_slow).mean(axis=1) for d in data])
    R["corr"] = {}
    for s in scalar_names:
        if s == "n_int":
            continue
        y_raw = np.concatenate([d[:, col[s]] for d in data])
        y_blk = np.concatenate([d[:m * b_slow, col[s]].reshape(m, b_slow).mean(axis=1) for d in data])
        c_raw = np.corrcoef(x_raw, y_raw)[0, 1]
        c_blk = np.corrcoef(x_blk, y_blk)[0, 1] if len(x_blk) > 2 else float("nan")
        R["corr"][s] = (c_raw, c_blk)
        out(f"    {s:8s} raw {c_raw:+.3f}   slow {c_blk:+.3f}")

    # acceptance from the cumulative counters
    out("")
    out("  acceptance over the analysed window, summed over the chains (the counters are cumulative)")
    R["acc"] = {}
    for u in updates:
        dp = sum(d[-1, col[u + "_prop"]] - d[0, col[u + "_prop"]] for d in data)
        da = sum(d[-1, col[u + "_acc"]] - d[0, col[u + "_acc"]] for d in data)
        if dp > 0:
            R["acc"][u] = da / dp
            out(f"    {u:16s} {100 * da / dp:6.2f}%   ({dp:.3g} proposals)")
    # per time block (drift)
    nblk = min(20, n_rows - 1)
    edges = np.linspace(0, n_rows - 1, nblk + 1).astype(int)
    R["acc_time"] = {"step": np.array([data[0][(edges[i] + edges[i + 1]) // 2, 0] for i in range(nblk)])}
    for u in R["acc"]:
        dp = np.array([sum(d[edges[i + 1], col[u + "_prop"]] - d[edges[i], col[u + "_prop"]] for d in data) for i in range(nblk)])
        da = np.array([sum(d[edges[i + 1], col[u + "_acc"]] - d[edges[i], col[u + "_acc"]] for d in data) for i in range(nblk)])
        R["acc_time"][u] = np.where(dp > 0, da / np.maximum(dp, 1), np.nan)
    # add/rm of internal lines against n_int (interval [row, row + 1] binned by n_int at its start)
    n0 = np.concatenate([d[:-1, col["n_int"]] for d in data])
    qs = np.quantile(n0, np.linspace(0, 1, 11))
    R["acc_nint"] = {"n_int": 0.5 * (qs[1:] + qs[:-1])}
    for u in ("add_int_ph", "rm_int_ph"):
        if u not in R["acc"]:
            continue
        dp = np.concatenate([np.diff(d[:, col[u + "_prop"]]) for d in data])
        da = np.concatenate([np.diff(d[:, col[u + "_acc"]]) for d in data])
        idx = np.clip(np.searchsorted(qs, n0, side="right") - 1, 0, 9)
        R["acc_nint"][u] = np.array([da[idx == k].sum() / max(dp[idx == k].sum(), 1) for k in range(10)])
    if "add_int_ph" in R["acc_nint"]:
        out("    add/rm_int_ph acceptance against n_int (deciles of n_int):")
        for k in range(10):
            out(f"      n_int ~ {R['acc_nint']['n_int'][k]:8.1f}   add {100 * R['acc_nint']['add_int_ph'][k]:6.2f}%   "
                f"rm {100 * R['acc_nint']['rm_int_ph'][k]:6.2f}%")

    # random-walk benchmark for the line count N = n_int + n_ext: only add/rm_int_ph and add/rm_ext_ph change it, by
    # +-1 (cyc_shift moves lines between the classes, swp_ph swaps internal lines: both keep N; n_int alone is not a
    # birth-death variable once cyc_shift is on)
    rw_moves = ("add_int_ph", "rm_int_ph", "add_ext_ph", "rm_ext_ph")
    if all(u + "_acc" in col for u in rw_moves) and "n_int" in col and "n_ext" in col:
        dacc = {u: sum(d[-1, col[u + "_acc"]] - d[0, col[u + "_acc"]] for d in data) for u in rw_moves}
        d_up = dacc["add_int_ph"] + dacc["add_ext_ph"]
        d_down = dacc["rm_int_ph"] + dacc["rm_ext_ph"]
        n_series = [d[:, col["n_int"]] + d[:, col["n_ext"]] for d in data]
        d_n = sum(x[-1] - x[0] for x in n_series)
        d_steps = sum(d[-1, 0] - d[0, 0] for d in data)
        tau_rw, var_n, D = rw_tau(n_series, d_up / d_steps, d_down / d_steps)
        tg, _, closed_g, _ = sokal_tau(acf(n_series, "global"), c_sokal)
        _, tb, nb = blocking(n_series)
        good = nb >= 16
        tblock = (tb[good][-1] if good.any() else float("nan")) * every
        R["rw"] = dict(tau=tau_rw, var=var_n, D=D, mean=np.mean([x.mean() for x in n_series]), tau_g=tg * every,
                       closed_g=closed_g, tau_block=tblock, ratio=tg * every / tau_rw, identity=(d_up - d_down == d_n))
        r = R["rw"]
        out("")
        out("  random-walk benchmark for N = n_int + n_ext (moved only by add/rm_int_ph and add/rm_ext_ph, +-1 per "
            "accepted move)")
        out(f"    identity  sum(acc_add - acc_rm, internal + external) = {d_up - d_down:.0f}, sum(Delta N) = {d_n:.0f}: "
            + ("exact" if r["identity"] else "VIOLATED - another update changes the line count, the benchmark does "
                                             "not apply"))
        out(f"    <N> = {r['mean']:.6g},  sigma^2(N) = {var_n:.4g},  D = {D:.4g} per step,  "
            f"tau_RW = 2 sigma^2 / D = {tau_rw:.4g} steps")
        out(f"    measured  tau_glob(N) = {'>' if not closed_g else ''}{r['tau_g']:.3g},  tau_block(N) = {tblock:.3g} steps")
        out(f"    tau_glob / tau_RW = {'>' if not closed_g else ''}{r['ratio']:.3g}   "
            "(~1: N is its own slow variable; >> 1: it follows a slower hidden coordinate)")

    # snapshots: the two ends of n_int
    R["snaps"] = {}
    ext = [s for s in snaps if s["trigger"] in ("n_int_max", "n_int_min")]
    if ext:
        out("")
        out("  snapshots: the diagrams with the largest and smallest n_int after the trace's snap_burn, over the chains")
        out(f"    {'trigger':10s} {'n':>3s} {'n_int':>8s} {'n_ext':>6s} {'<len>':>8s} {'median len':>10s} {'<|w|>':>8s} "
            f"{'rms_k':>8s} {'energy':>10s}")
        for trig in ("n_int_max", "n_int_min"):
            sel = [s for s in ext if s["trigger"] == trig]
            if not sel:
                continue
            lens = np.concatenate([np.array([l[1] - l[0] for l in s["internal"]]) for s in sel]) if sel else np.array([])
            ws = np.concatenate([np.linalg.norm(np.array([l[2:5] for l in s["internal"]]), axis=1) for s in sel if s["internal"]])
            R["snaps"][trig] = dict(lens=lens, ws=ws)
            out(f"    {trig:10s} {len(sel):3d} {np.mean([s['scalars']['n_int'] for s in sel]):8.1f} "
                f"{np.mean([s['scalars']['n_ext'] for s in sel]):6.1f} {lens.mean():8.4f} {np.median(lens):10.4f} "
                f"{ws.mean():8.4f} {np.mean([s['scalars']['rms_k'] for s in sel]):8.4f} "
                f"{np.mean([s['scalars']['energy'] for s in sel]):10.4f}")
    R["data"], R["col"], R["scalar_names"] = data, col, scalar_names
    return R


# ---------------------------------------------------------------------------------------------------------------
# figure

def plot(R, pdf, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    every, col, data = R["every"], R["col"], R["data"]
    names = R["scalar_names"]
    color = {s: SERIES_COLORS[i % len(SERIES_COLORS)] for i, s in enumerate(names)}
    marker = {s: SERIES_MARKERS[i % len(SERIES_MARKERS)] for i, s in enumerate(names)}
    fig, ax = plt.subplots(3, 2, figsize=(12, 13))

    # (a) n_int traces
    a = ax[0, 0]
    for k, d in enumerate(data):
        step = max(1, len(d) // 4000)
        a.plot(d[::step, 0], d[::step, col["n_int"]], lw=0.6, color=SERIES_COLORS[k % len(SERIES_COLORS)])
    a.set_xlabel("step"); a.set_ylabel("$n_{int}$"); a.set_title("(a) $n_{int}$ per chain (after the burn-in)")

    # (b) global ACF
    a = ax[0, 1]
    for s in names:
        rho = R["scalars"][s]["rho_g"]
        lags = np.arange(1, len(rho) // 2) * every
        a.plot(lags, rho[1:len(rho) // 2], color=color[s], lw=1.2, label=s, marker=marker[s], markevery=0.12, ms=4)
    a.set_xscale("log"); a.axhline(0, color=MUTED, lw=0.8)
    a.set_xlabel("lag (steps)"); a.set_ylabel(r"$\rho(t)$"); a.set_title("(b) autocorrelation, deviations from the global mean")
    a.legend(fontsize=8)

    # (c) tau_int(W) and blocking for every scalar
    a = ax[1, 0]
    for s in names:
        r = R["scalars"][s]
        W = np.arange(1, len(r["curve_g"]) + 1)
        lim = len(W) // 2
        a.plot(W[:lim] * every, r["curve_g"][:lim] * every, color=color[s], lw=1.0)
        good = r["block_n"] >= 16
        a.plot(r["block_b"][good] * every, r["block_tau"][good] * every, ls="none", marker=marker[s], ms=4, color=color[s],
               label=s)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("window W or block length (steps)"); a.set_ylabel(r"$\tau_{int}$ (steps)")
    a.set_title(r"(c) $\tau_{int}$: Sokal sum over W (lines), blocking (symbols)")
    a.legend(fontsize=7)

    # (d) acceptance against time
    a = ax[1, 1]
    for k, u in enumerate(u for u in R["acc"]):
        a.plot(R["acc_time"]["step"], 100 * R["acc_time"][u], color=SERIES_COLORS[k % len(SERIES_COLORS)],
               marker=SERIES_MARKERS[k % len(SERIES_MARKERS)], ms=4, lw=1, label=u)
    a.set_xlabel("step"); a.set_ylabel("acceptance (%)"); a.set_title("(d) acceptance per time block (all chains)")
    a.legend(fontsize=8)

    # (e) add/rm_int acceptance against n_int
    a = ax[2, 0]
    for k, u in enumerate(("add_int_ph", "rm_int_ph")):
        if u in R["acc_nint"]:
            a.plot(R["acc_nint"]["n_int"], 100 * R["acc_nint"][u], color=SERIES_COLORS[k], marker=SERIES_MARKERS[k], label=u)
    a.set_xlabel("$n_{int}$ (decile centres)"); a.set_ylabel("acceptance (%)")
    a.set_title("(e) add/rm of internal lines against $n_{int}$"); a.legend(fontsize=8)

    # (f) line lengths in the extreme snapshots
    a = ax[2, 1]
    if R["snaps"]:
        hi = max(np.quantile(v["lens"], 0.995) for v in R["snaps"].values() if len(v["lens"]))
        bins = np.linspace(0, hi, 50)
        for k, (trig, v) in enumerate(R["snaps"].items()):
            a.hist(v["lens"], bins=bins, histtype="step", lw=1.4, color=SERIES_COLORS[k], density=True,
                   label=f"{trig}: {len(v['lens'])} lines")
        a.set_yscale("log"); a.legend(fontsize=8)
    else:
        a.text(0.5, 0.5, "no n_int_max / n_int_min snapshots", ha="center", va="center", color=MUTED, transform=a.transAxes)
    a.set_xlabel(r"internal line length $\tau_{ann} - \tau_{cre}$"); a.set_ylabel("density")
    a.set_title("(f) line lengths in the extreme-$n_{int}$ diagrams")

    fig.tight_layout()
    fig.savefig(pdf)
    if show:
        plt.show()


# ---------------------------------------------------------------------------------------------------------------
# self-test

def selftest():
    rng = np.random.default_rng(11)
    ok = True

    # 1. AR(1): tau_int = (1 + phi)/(1 - phi), from the Sokal window and from blocking
    phi, n, nc = 0.95, 200_000, 8
    exact = (1 + phi) / (1 - phi)
    chains = []
    for _ in range(nc):
        e = rng.normal(size=n)
        x = np.empty(n)
        x[0] = e[0] / math.sqrt(1 - phi ** 2)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + e[i]
        chains.append(x)
    tau, W, closed, _ = sokal_tau(acf(chains, "global"))
    good = closed and abs(tau / exact - 1) < 0.05
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] AR(1) phi = {phi}: Sokal tau_int {tau:.2f} (window {W}) vs exact {exact:.2f}")
    b, tb, nb = blocking(chains)
    plateau = tb[(b >= 20 * exact) & (nb >= 16)]
    good = len(plateau) > 0 and abs(plateau[0] / exact - 1) < 0.1
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] AR(1) blocking at b >= 20 tau: {plateau[0] if len(plateau) else float('nan'):.2f} vs {exact:.2f}")

    # 2. chains offset from each other (a mode slower than the run): the global ACF keeps the plateau
    #    var(offsets)/(var(offsets) + var(x)), the within ACF decays as before
    offsets = np.linspace(-3.0, 3.0, nc)
    shifted = [c + o for c, o in zip(chains, offsets)]
    plateau = np.mean(offsets ** 2) / (np.mean(offsets ** 2) + 1 / (1 - phi ** 2))
    lag = 10 * int(exact)
    rg, rw = acf(shifted, "global"), acf(shifted, "within")
    good = abs(rg[lag] / plateau - 1) < 0.1 and abs(rw[lag]) < 0.05
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] offset chains: rho_global(10 tau) = {rg[lag]:.3f} vs plateau {plateau:.3f}, "
          f"rho_within = {rw[lag]:.3f}")

    # 3. random-walk benchmark: a Metropolis birth-death chain with +-1 proposals (probability 1/2 each per step) in a
    #    Gaussian target of variance s^2 - a count whose only slow variable is itself - has tau_int ~ 2 s^2 / D
    s, n_bd, steps = 10.0, 64, 200_000
    x = np.zeros(n_bd)
    trace = np.empty((steps, n_bd))
    up = down = 0
    for i in range(steps):
        dirn = np.where(rng.random(n_bd) < 0.5, 1.0, -1.0)
        prop = x + dirn
        acc = rng.random(n_bd) < np.exp(np.minimum(0.0, (x ** 2 - prop ** 2) / (2 * s * s)))
        up += int(np.sum(acc & (dirn > 0)))
        down += int(np.sum(acc & (dirn < 0)))
        x = np.where(acc, prop, x)
        trace[i] = x
    bd = [trace[steps // 10:, k] for k in range(n_bd)]       # discard the approach from 0
    tau_meas = sokal_tau(acf(bd, "global"))[0]
    tau_rw, var_bd, D_bd = rw_tau(bd, up / (steps * n_bd), down / (steps * n_bd))
    good = abs(tau_rw / tau_meas - 1) < 0.15
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] birth-death chain (sigma = {s:g}): tau_RW = 2 sigma^2/D = {tau_rw:.1f} "
          f"(sigma^2 {var_bd:.1f}, D {D_bd:.3f}) vs measured tau_int {tau_meas:.1f}")

    # 4. a truncated npy (header promising more rows) reads its complete rows
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "t.npy")
        a = rng.normal(size=(50, 7))
        np.save(p, np.zeros((80, 7)))                        # header for 80 rows
        with open(p, "r+b") as f:
            f.seek(-80 * 7 * 8, os.SEEK_END)
            f.write(a.tobytes())
            f.write(b"\x00" * 13)                            # a partial row at the end
            f.truncate()
        r = read_npy_rows(p)
        good = r.shape == (50, 7) and np.array_equal(r, a)
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] truncated npy: {r.shape[0]} complete rows read of a header for 80")
    print("all self-tests passed" if ok else "SOME SELF-TESTS FAILED")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", nargs="?", help="the mixing_trace output prefix (the part before _rank<r>.npy)")
    ap.add_argument("--burn", type=float, default=None, help="discard the rows before this step (default: 10%% of the run)")
    ap.add_argument("--sokal", type=float, default=5.0, help="Sokal window constant c (default 5)")
    ap.add_argument("-o", "--output", help="the pdf (default <prefix>_mixing.pdf)")
    ap.add_argument("--show", action="store_true", help="also open the figure")
    ap.add_argument("--selftest", action="store_true", help="run the self-test and exit")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    if not args.prefix:
        ap.error("PREFIX is required (or --selftest)")
    lines = []
    def out(s=""):
        print(s)
        lines.append(s)
    R = analyse(args.prefix, args.burn, args.sokal, out)
    with open(args.prefix + "_mixing.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    plot(R, args.output or args.prefix + "_mixing.pdf", args.show)


if __name__ == "__main__":
    main()
