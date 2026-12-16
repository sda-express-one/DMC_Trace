#!/usr/bin/env python3
"""Marginal distribution of one monitored scalar in mixing_trace runs: Gaussian test and run-to-run comparison.

Inputs: one or more mixing_trace runs, each given as LABEL=PREFIX[:BLOCK_STEPS]
  <prefix>_columns.json   column names and run settings (every, ...)
  <prefix>_rank<r>.npy    one row every `every` steps (see mixing_analysis.py)

What is computed, after discarding the rows with step < --burn (default 1e8), pooling all chains of a run:
  mean, standard deviation, skewness, excess kurtosis, and the quantiles q01 ... q99 standardized as (q - mean)/std,
  so they compare directly with the Gaussian values Phi^{-1}(q) (skewness = excess kurtosis = 0).
  Quantiles, two versions:
    raw          np.quantile (linear rule, Hyndman-Fan type 7) of the sorted sample, standardized with the sample std;
    dequantized  only for integer data (n_int, n_ext): every value k is read as a uniform density on [k - 1/2, k + 1/2]
                 (deterministic dequantization), so the CDF is piecewise linear, F(k - 1/2) = #(x < k)/n and
                 F(k + 1/2) = #(x <= k)/n, and Q(q) = k - 1/2 + (q n - #(x < k)) / #(x = k) in the bin with
                 #(x < k) <= q n < #(x <= k). Standardized with that density's std, sqrt(var + 1/12) (same mean).
                 The raw quantiles of integer data sit on integers: off by up to 1/2 unit, i.e. 0.5/std standardized,
                 and their bootstrap errors are lumpy. The Gaussian test then uses the dequantized ones.
  Errors: block bootstrap over non-overlapping blocks of BLOCK_STEPS (default 5e7) in every chain. The blocks must be
  longer than the scalar's tau_int (mixing_analysis.py); for a run whose tau is only a lower bound the errors are
  underestimates.
  Printed: the table of all runs with the Gaussian values, the deviations from the Gaussian in units of the error,
  the differences of every run from the first one (in sigma, errors added in quadrature), and the moments per chain
  (pooled chains at different means look wider and flatter than any single chain: a sign of an unmixed slow mode).

Usage:
  python trace_distribution.py on=runs/mix_a10p/a10p_on off=runs/mix_a10p/a10p_off:2e8 [--column n_int]
                               [--burn 1e8] [--nboot 2000] [--seed 1]
  python trace_distribution.py --selftest
"""

import argparse
import glob
import json
import re

import numpy as np
from scipy import stats

QS = np.array([.01, .05, .1, .25, .5, .75, .9, .95, .99])
QNAMES = [f"q{int(round(q * 100)):02d}" for q in QS]
# summary vector: 4 moments, raw quantiles, dequantized quantiles (nan for non-integer data)
NAMES = ["mean", "std", "skew", "exkurt"] + [f"r.{n}" for n in QNAMES] + [f"d.{n}" for n in QNAMES]
GAUSS = np.concatenate([[np.nan, np.nan, 0., 0.], stats.norm.ppf(QS), stats.norm.ppf(QS)])
NQ = len(QS)
RAW = slice(4, 4 + NQ)
DEQ = slice(4 + NQ, 4 + 2 * NQ)


def load_chains(prefix, column, burn):
    """the column of every rank file, rows with step >= burn"""
    meta = json.load(open(prefix + "_columns.json"))
    col = meta["columns"].index(column)
    files = sorted(glob.glob(prefix + "_rank*.npy"), key=lambda p: int(re.search(r"_rank(\d+)\.npy$", p).group(1)))
    if not files:
        raise SystemExit(f"no {prefix}_rank*.npy files")
    chains = []
    for f in files:
        a = np.load(f)
        chains.append(a[a[:, 0] >= burn, col])
    return chains, meta["every"]


def dequantized_quantiles(x, qs):
    """quantiles of integer data with every value k spread uniformly on [k - 1/2, k + 1/2] (piecewise-linear CDF)"""
    xi = np.rint(x).astype(np.int64)
    x0 = xi.min()
    c = np.bincount(xi - x0).astype(float)      # counts per integer value, zeros for absent values
    cum = np.cumsum(c)
    n = cum[-1]
    t = np.asarray(qs) * n
    i = np.minimum(np.searchsorted(cum, t, side="right"), len(c) - 1)   # bin with cum[i] - c[i] <= t < cum[i]
    return x0 + i - 0.5 + (t - (cum[i] - c[i])) / c[i]


def summary(x, integer):
    m, s = x.mean(), x.std()
    raw = (np.quantile(x, QS) - m) / s
    if integer:
        deq = (dequantized_quantiles(x, QS) - m) / np.sqrt(s * s + 1. / 12.)
    else:
        deq = np.full(NQ, np.nan)
    return np.concatenate([[m, s, stats.skew(x), stats.kurtosis(x)], raw, deq])


def block_bootstrap(chains, block_rows, nboot, rng):
    blocks = [c[i:i + block_rows] for c in chains for i in range(0, len(c) - block_rows + 1, block_rows)]
    if len(blocks) < 2:
        raise SystemExit(f"block of {block_rows} rows leaves fewer than 2 blocks: shorten it")
    pooled = np.concatenate(chains)
    integer = bool(np.all(pooled == np.rint(pooled)))
    est = summary(pooled, integer)
    bs = np.array([summary(np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]), integer)
                   for _ in range(nboot)])
    return est, bs.std(axis=0), len(blocks)


def selftest():
    rng = np.random.default_rng(7)
    ok = True
    # integers spread uniformly over 10 values: the dequantized density is exactly uniform on [-0.5, 9.5]
    x = np.repeat(np.arange(10.), 1000)
    q = dequantized_quantiles(x, QS)
    err = np.max(np.abs(q - (-0.5 + 10. * QS)))
    ok &= err < 1e-12
    print(f"  uniform integers: max |Q - exact| = {err:.1e} (must be < 1e-12)")
    # a gap: values 0 and 2 only, half each: Q(0.25) = 0, Q(0.75) = 2 (the empty bin 1 has no mass)
    q = dequantized_quantiles(np.array([0., 0., 2., 2.]), [.25, .75])
    ok &= np.allclose(q, [0., 2.])
    print(f"  gap at 1: Q(0.25), Q(0.75) = {q[0]:g}, {q[1]:g} (must be 0, 2)")
    # rounded Gaussian, sigma = 46, 1e6 samples: dequantized standardized quantiles match Phi^{-1}, raw ones do not
    x = np.rint(rng.normal(1055.3, 46., 1_000_000))
    v = summary(x, True)
    dz = np.max(np.abs(v[DEQ] - stats.norm.ppf(QS)))
    dr = np.max(np.abs(v[RAW] - stats.norm.ppf(QS)))
    ok &= dz < 0.01
    print(f"  rounded Gaussian (sigma 46): max |z - Phi^-1| dequantized {dz:.4f} (must be < 0.01), raw {dr:.4f}")
    print("selftest", "passed" if ok else "FAILED")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="LABEL=PREFIX[:BLOCK_STEPS]")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--column", default="n_int")
    ap.add_argument("--burn", type=float, default=1e8, help="steps discarded at the start (default 1e8)")
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(selftest())
    if not args.runs:
        ap.error("give at least one LABEL=PREFIX run")
    rng = np.random.default_rng(args.seed)

    res, per_chain = {}, {}
    for spec in args.runs:
        label, rest = spec.split("=", 1)
        prefix, _, blk = rest.partition(":")
        block_steps = float(blk) if blk else 5e7
        chains, every = load_chains(prefix, args.column, args.burn)
        block_rows = max(1, int(round(block_steps / every)))
        res[label] = block_bootstrap(chains, block_rows, args.nboot, rng)
        per_chain[label] = chains
        print(f"{label}: {prefix}, {len(chains)} chains x {len(chains[0])} rows, block {block_rows} rows = "
              f"{block_rows * every:.1e} steps, {res[label][2]} blocks")

    labels = list(res)
    ref = labels[0]
    integer = not np.isnan(res[ref][0][DEQ][0])
    print(f"\n{args.column}, burn-in {args.burn:.0e} steps; quantiles as (q - mean)/std; r. = raw"
          + (", d. = dequantized (std includes the 1/12)" if integer else "") + "\n")
    head = f"{'':7s}" + "".join(f"{l:>23s}" for l in labels) + f"{'gauss':>9s}"
    head += "".join(f"{l + '-' + ref + ' (sigma)':>26s}" for l in labels[1:])
    print(head)
    for i, n in enumerate(NAMES):
        if np.isnan(res[ref][0][i]):
            continue
        row = f"{n:7s}" + "".join(f"{res[l][0][i]:12.4f} +-{res[l][1][i]:8.4f}" for l in labels)
        row += f"{GAUSS[i]:9.3f}"
        for l in labels[1:]:
            d = res[l][0][i] - res[ref][0][i]
            row += f"{d:+17.4f} ({d / np.hypot(res[l][1][i], res[ref][1][i]):+5.1f})"
        print(row)

    print("\ndeviation from the Gaussian in sigma (skew, exkurt, standardized quantiles), chi2 indicative only"
          " (the quantiles are correlated):")
    versions = [("dequantized", DEQ), ("raw", RAW)] if integer else [("raw", RAW)]
    for vname, sl in versions:
        idx = [2, 3] + list(range(sl.start, sl.stop))
        print(f"  quantiles {vname}:")
        for l in labels:
            e, s, _ = res[l]
            z = [(e[i] - GAUSS[i]) / s[i] for i in idx]
            print(f"    {l:8s} " + " ".join(f"{NAMES[i].split('.')[-1]}:{zi:+.1f}" for i, zi in zip(idx, z))
                  + f"   chi2 = {np.sum(np.square(z)):.1f} / {len(z)}")

    print("\nper chain: mean std skew exkurt")
    for l in labels:
        for r, c in enumerate(per_chain[l]):
            print(f"  {l:8s} r{r}: {c.mean():12.4f} {c.std():10.4f} {stats.skew(c):+.3f} {stats.kurtosis(c):+.3f}")


if __name__ == "__main__":
    main()
