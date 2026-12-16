#!/usr/bin/env python3
"""Marginal distribution of one monitored scalar in mixing_trace runs: Gaussian test and run-to-run comparison.

Inputs: one or more mixing_trace runs, each given as LABEL=PREFIX[:BLOCK_STEPS]
  <prefix>_columns.json   column names and run settings (every, ...)
  <prefix>_rank<r>.npy    one row every `every` steps (see mixing_analysis.py)

What is computed, after discarding the rows with step < --burn (default 1e8), pooling all chains of a run:
  mean, standard deviation, skewness, excess kurtosis, and the quantiles q01 ... q99 standardized as (q - mean)/std,
  so they compare directly with the Gaussian values Phi^{-1}(q) (skewness = excess kurtosis = 0).
  Errors: block bootstrap over non-overlapping blocks of BLOCK_STEPS (default 5e7) in every chain. The blocks must be
  longer than the scalar's tau_int (mixing_analysis.py); for a run whose tau is only a lower bound the errors are
  underestimates.
  Printed: the table of all runs with the Gaussian values, the deviations from the Gaussian in units of the error,
  the differences of every run from the first one (in sigma, errors added in quadrature), and the moments per chain
  (pooled chains at different means look wider and flatter than any single chain: a sign of an unmixed slow mode).

Usage:
  python trace_distribution.py on=runs/mix_a10p/a10p_on off=runs/mix_a10p/a10p_off:2e8 [--column n_int]
                               [--burn 1e8] [--nboot 2000] [--seed 1]
"""

import argparse
import glob
import json
import re

import numpy as np
from scipy import stats

QS = np.array([.01, .05, .1, .25, .5, .75, .9, .95, .99])
NAMES = ["mean", "std", "skew", "exkurt"] + [f"q{int(round(q * 100)):02d}" for q in QS]
GAUSS = np.concatenate([[np.nan, np.nan, 0., 0.], stats.norm.ppf(QS)])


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


def summary(x):
    m, s = x.mean(), x.std()
    return np.concatenate([[m, s, stats.skew(x), stats.kurtosis(x)], (np.quantile(x, QS) - m) / s])


def block_bootstrap(chains, block_rows, nboot, rng):
    blocks = [c[i:i + block_rows] for c in chains for i in range(0, len(c) - block_rows + 1, block_rows)]
    if len(blocks) < 2:
        raise SystemExit(f"block of {block_rows} rows leaves fewer than 2 blocks: shorten it")
    est = summary(np.concatenate(chains))
    bs = np.array([summary(np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]))
                   for _ in range(nboot)])
    return est, bs.std(axis=0), len(blocks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="LABEL=PREFIX[:BLOCK_STEPS]")
    ap.add_argument("--column", default="n_int")
    ap.add_argument("--burn", type=float, default=1e8, help="steps discarded at the start (default 1e8)")
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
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
    print(f"\n{args.column}, burn-in {args.burn:.0e} steps; quantiles as (q - mean)/std\n")
    head = f"{'':7s}" + "".join(f"{l:>23s}" for l in labels) + f"{'gauss':>9s}"
    head += "".join(f"{l + '-' + ref + ' (sigma)':>26s}" for l in labels[1:])
    print(head)
    for i, n in enumerate(NAMES):
        row = f"{n:7s}" + "".join(f"{res[l][0][i]:12.4f} +-{res[l][1][i]:8.4f}" for l in labels)
        row += f"{GAUSS[i]:9.3f}"
        for l in labels[1:]:
            d = res[l][0][i] - res[ref][0][i]
            row += f"{d:+17.4f} ({d / np.hypot(res[l][1][i], res[ref][1][i]):+5.1f})"
        print(row)

    print("\ndeviation from the Gaussian in sigma (skew, exkurt, standardized quantiles):")
    for l in labels:
        e, s, _ = res[l]
        z = [(e[i] - GAUSS[i]) / s[i] for i in range(2, len(NAMES))]
        print(f"  {l:8s} " + " ".join(f"{NAMES[i + 2]}:{zi:+.1f}" for i, zi in enumerate(z))
              + f"   chi2 = {np.sum(np.square(z)):.1f} / {len(z)} (correlated: indicative only)")

    print("\nper chain: mean std skew exkurt")
    for l in labels:
        for r, c in enumerate(per_chain[l]):
            print(f"  {l:8s} r{r}: {c.mean():12.4f} {c.std():10.4f} {stats.skew(c):+.3f} {stats.kurtosis(c):+.3f}")


if __name__ == "__main__":
    main()
