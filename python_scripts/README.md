# Python scripts

These scripts read the output files of `diagramc`.

They need `numpy` and `matplotlib`, and `plot_green.py` also needs `scipy` (as does
`momentum_analysis.py --hotelling`). Those packages are installed in the conda environment `env00`:

```
conda_enable
conda activate env00
python python_scripts/<script>.py ...
conda_disable            # removes conda from the shell completely
```

Without activating the environment you can also call its interpreter directly:
`~/miniconda3/envs/env00/bin/python python_scripts/<script>.py ...`.

Both scripts save the figure next to the (first) input as `<stem>.pdf` unless `-o` is given. `--show` also opens
an interactive window. The colors come from the same fixed palette in both scripts, and each series also gets its
own marker shape, so series can be told apart without color.

| Script | Input | Shows |
|---|---|---|
| `plot_rhat.py` | `<prefix>_rhat.dat` | the thermalization history: R̂ and ESS per monitored scalar |
| `plot_green.py` | `<prefix>_green_trace.dat`, `_green_func.dat`, `_green_laguerre.dat` (+ `_cov.dat`) | G(p, τ), the Laguerre coefficients, and a tail fit for E₀ and Z |
| `momentum_analysis.py` | `<prefix>_electron_momentum_batches.npy`, `_3d_batches.npy`, `_batches.json` (+ `_input.json`, `_gs_energy.dat`, `_qp_weights.dat`) | n(k) checks and derived quantities, each with a batch-level jackknife error |
| `mixing_analysis.py` | `<prefix>_rank<r>.npy`, `_columns.json` (+ `_snapshots_rank<r>.jsonl`) from `bin/mixing_trace` | autocorrelation and τ_int of the monitored scalars, acceptance per update, the extreme-n_int diagrams |
| `trace_distribution.py` | `<prefix>_rank<r>.npy`, `_columns.json` of one or more `bin/mixing_trace` runs | the marginal distribution of one scalar (default n_int): Gaussian test and run-to-run comparison, block-bootstrap errors (text only) |

---

## `plot_rhat.py`: thermalization history

```
python plot_rhat.py RUN_rhat.dat [MORE_rhat.dat ...] [-o out.pdf] [--scalars sign energy]
                    [--x steps|checkpoint] [--rmax 1.05] [--show]
```

It reads `<prefix>_rhat.dat`, which `diagramc` appends to at every R̂ checkpoint during thermalization. So the file
can be plotted while the run is still going. The file has one numeric row per checkpoint:
`checkpoint steps batches <s>_rbulk <s>_rfold <s>_essb <s>_esst ... pass consecutive`. The header gives `rhat_max`,
the number of consecutive passes required, and the required ESS.

**Figure**

- **Top panel:** R̂ against steps per chain, for each monitored scalar. Bulk R̂ is solid with filled markers, folded
  R̂ dashed with open markers, and the `rhat_max` threshold is drawn as a line.
- **Bottom panel:** bulk ESS (solid) and tail ESS (dashed) on a log scale, with the required ESS drawn as a line.
- **Shading** marks the checkpoints that passed.
- **Top axis:** the number of batch means per chain in each checkpoint's window. The ESS scales with it.
- **Constant scalars** are drawn in gray and labelled "constant". An example is the sign in a run without negative
  diagrams: it has R̂ = 1 and ESS = number of draws by construction, which says nothing about convergence.

**Options**

| Option | Meaning |
|---|---|
| `--scalars` | plot only these scalars, e.g. `sign energy` |
| `--x` | x axis: `steps` (default) or `checkpoint` |
| `--rmax` | cap of the R̂ axis. The default is 1.020, raised when `rmax` is larger; points above the cap are drawn on the edge with their value. `0` removes the cap |
| `-o` | output file. Only allowed with a single input; several inputs give one PDF each |

---

## `plot_green.py`: Green function

```
python plot_green.py FILE [FILE ...] [-o out.pdf] [--comp trace G_00 G_xx] [--L 10 20]
                     [--fit TMIN TMAX] [--tmax T] [--linear] [--show]
```

Several files are overlaid on the same axes, for example the histogram and the Laguerre estimate from the same run.
The script recognises the file type from the first header line:

| File | Content |
|---|---|
| `_green_trace.dat` | histogram of tr G(p, τ): `tau_centre hits trace err` |
| `_green_func.dat` | histogram of the matrix G: `G_00 … G_22` (band basis), `trace`, `G_xx … G_zz` (orbital basis), each followed by its error |
| `_green_laguerre.dat` | Laguerre coefficients g_l (block 0) and tr G rebuilt at the bin centres (block 1) |
| `_green_laguerre_cov.dat` | jackknife covariance of the g_l. It is found automatically next to the Laguerre file and is optional (older runs don't have it) |

All files hold tr G (or G_nm) itself, with the e^{μτ} sampling factor already removed. A single pole therefore
decays as Z e^{−E₀τ}.

**Laguerre curves.** These are rebuilt on a 400-point τ grid from the coefficients:

    G(τ) = e^{−μτ} Σ_{l≤L} g_l φ_l(τ),   φ_l(τ) = √s e^{−sτ/2} L_l(sτ)

- Errors: e^{−μτ} √diag(B C Bᵀ), with B_jl = φ_l(τ_j) and C the covariance of the coefficients.
- `--L` draws one curve per truncation L ≤ l_max. The default is l_max.
- Without the `_cov` file the curve has no error band.

**Figure**

- **Top panel:** G(τ) on a log axis (`--linear` for a linear one).
  - Histograms are drawn as error-bar markers; Laguerre curves as a line with a ±1σ band.
  - The axes cover only the significant points, those with err < |G|. Beyond the last one the run has almost no
    samples, and e^{−μτ} only amplifies the noise.
  - `--tmax` sets the right end of the τ axis by hand.
- **Second panel,** when a Laguerre file is given: |g_l| on a log axis.
  - Open markers show g_l < 0.
  - The dotted line is 2σ_l. Coefficients below it are compatible with zero, which guides the choice of truncation L.
  - The `--L` values are marked as vertical lines.

**Fit (`--fit TMIN TMAX`)**

The script fits G = Z e^{−E₀τ} on the window for every series, and prints E₀, Z and χ²/dof:

- **Histogram bins** are treated as independent (`scipy.optimize.curve_fit` with absolute errors).
- **Laguerre curves** use the full covariance of the grid points. All the points share the same g_l, so they are
  strongly correlated, and their covariance has low rank. The fit is a generalized least squares with an
  eigen-truncated pseudo-inverse: it keeps the eigenvalues above 1e-10 of the largest, and dof = kept rank − 2.
- **Laguerre files without `_cov`** are fitted on the file's own rebuilt points, with their diagonal errors. The
  script then warns that the errors and χ² are too optimistic.

Choose the window inside the sampled region: the part where the points still have small relative errors. The
sampling density falls like e^{−(E₀−μ)τ}.

**Options**

| Option | Meaning |
|---|---|
| `--comp` | `green_func` components to plot, e.g. `trace G_00 G_xx`; default `trace`. Ignored for the other two file types |
| `--L` | Laguerre truncations, one curve each; default l_max |
| `--fit TMIN TMAX` | fit window for Z e^{−E₀τ} |
| `--tmax` | right end of the τ axis |
| `--linear` | linear G axis |

At most 8 series fit in one plot, one per palette color. Beyond that the script stops; split the plot.

**Examples**

```
# histogram vs Laguerre at several truncations, with the tail fit
python plot_green.py out/run_green_trace.dat out/run_green_laguerre.dat --L 10 20 40 --fit 3 15

# matrix elements in the band and orbital bases
python plot_green.py out/run_green_func.dat --comp G_00 G_11 G_xx G_zz
```

---

## `momentum_analysis.py`: electron momentum distribution

```
python momentum_analysis.py PREFIX [-o out.pdf] [--show] [--nfit 4] [--xmax X] [--full M] [--hotelling]
python momentum_analysis.py --selftest
```

It reads the batch means that `diagramc` exports for `electron_momentum` when `measurements.momentum_export_batches`
is above 0 (default 128 rows). There are two arrays with **the same rows**: the per-sector accumulator and the 3D
grid, each with the mean sign as its last column. A JSON sidecar holds the layout and the bin edges. Runs made before
the export existed don't have these files.

Every derived quantity gets the delete-one-batch jackknife over the rows. So its error includes the correlations
between cells, sectors and the sign, which the per-entry errors in the `.dat` files leave out
(`latex_notes/electron_momentum_histograms.tex`, Sec. "Errors").

It writes the summary to `<prefix>_momentum_analysis.txt` (also printed) and the figure to `<prefix>_momentum.pdf`.

| Block | Content |
|---|---|
| scalars | Z_N^t, N̄ = Σ N Z_N, ⟨q²⟩ (exact) and its binned value, ⟨q²⟩_N/Z_N, the three sum rules |
| virial | E₀ = ωN̄ − 3⟨k²⟩/2m against `gs_energy`. Simple Fröhlich only: A = B, C = 0, one branch, p = 0 |
| qp_weights | the time-averaged Z_N^t against the boundary Z_N, with pulls |
| first order | the N = 1 shell shape W₁(j)/Z₁ against the exact first-order shells (simple Fröhlich) |
| soft phonon | c of n₁ ≈ c/q² from a linear fit over the lowest `--nfit` shells; c/Z₀ against α/(2√2π²√(mω)) |
| ρ̄(x) | the angle-averaged one-body density matrix and its N = 1 and N > 1 parts, with the bin bound and the 2π²c/x tail |
| 3D | the axis marginals; ρ̃ along the axes (Re and Im); the cubic harmonics on 8 coarse shells against an isotropic reference built from the run's own radial histogram; at p = 0, a χ² of 9 numbers that cubic symmetry sets to zero |

| Option | Meaning |
|---|---|
| `--nfit` | shells in the fit of c (default 4) |
| `--xmax` | largest x of the transforms (default min(n_r/4k_s, 20/k_s)) |
| `--full M` | also the full 3D transform on an M³ grid (mean only; M is made odd so that x = 0 is on the grid) |
| `--hotelling` | also the p-value of the cubic-symmetry χ² from Hotelling's T² test, with the plain χ²₉ p-value next to it; needs scipy (see below) |
| `--selftest` | checks the jackknife, the transforms and (with scipy) the Hotelling p-values on synthetic data, then exits |

The χ² uses a covariance estimated from the same B rows, so the χ²₉ distribution makes it look too significant.
For these linear sums the χ² is exactly Hotelling's T², and F = (B − 9)/(9(B − 1))·T² follows F(9, B − 9) when
the true values are zero. `--hotelling` reports that p-value. Example: AlAs at B = 99 gives χ² = 19.6, plain p = 0.020,
Hotelling p = 0.048. The figure's symmetry panel then shows p_F in its title. Only this option and the self-test
import scipy.


---

## `mixing_analysis.py`: autocorrelation and acceptance of the chains

```
python mixing_analysis.py PREFIX [--burn STEPS] [--sokal 5] [-o out.pdf] [--show]
python mixing_analysis.py --selftest
```

It reads the time series written by `bin/mixing_trace` (built with `make trace`; usage at the top of
`tests/tools/mixing_trace.cpp`). That tool runs the chains exactly as `diagramc` builds them, without thermalization,
and every `every` steps records the monitored scalars (n_int, n_ext, Y²/τ, rms_w, rms_k, energy) and the cumulative
counters of every update. A file cut short by a killed run is read up to its last complete row.

The rows before `--burn` (default: the first 10% of the run) are discarded. It writes the summary to
`<prefix>_mixing.txt` (also printed) and the figure to `<prefix>_mixing.pdf`.

| Block | Content |
|---|---|
| per scalar | the chains' means and spread, a plain R̂, τ_int in steps (three estimates, below) and the ESS over all chains |
| correlations | of n_int with each other scalar: of the raw series, and of block means at the n_int τ_int (the slow components) |
| acceptance | per update over the analysed window, per time block, and add/rm of internal lines against n_int |
| random walk | τ_RW = 2σ²/D for the line count N = n_int + n_ext from the add/rm rates, against its measured τ_int (below) |
| snapshots | the largest- and smallest-n_int diagrams of every chain: lines, line lengths, \|w\|, rms_k, energy |

The three τ_int estimates:

- **`tau_glob`:** ρ(t) from the deviations from the mean over **all** chains, with Sokal's automatic window (the
  smallest W ≥ c·τ_int(W), c = `--sokal`). Chains that sit at different values for the whole run leave a plateau in
  this ρ(t), and the window then does not close within half the series. The summary marks that with `>`: a lower
  bound, the run is too short for this mode.
- **`tau_within`:** the same with each chain's own mean, so only the decorrelation inside a chain. When it is much
  smaller than `tau_glob`, the chains are stuck in different places.
- **`tau_block`:** blocking, τ_block(b) = b·var(block means)/var(x) at the longest block length with at least 16
  blocks. It plateaus at τ_int once the blocks are much longer than τ_int.

ESS = (total rows) / τ_int, with τ_int in rows.

**Random-walk benchmark.** It is done on the total line count N = n_int + n_ext. Only `add/rm_int_ph` and
`add/rm_ext_ph` change N, each by ±1. `cyc_shift` moves lines between the two classes and `swp_ph` swaps internal
lines, so both keep N; n_int alone is not a birth–death variable once `cyc_shift` is on.
- The accepted add and rm rates per step, summed over both classes, give a diffusion constant D = (r_add + r_rm)/2.
- A confined diffusion with the observed variance σ² of N would have τ_RW = 2σ²/D (an Ornstein–Uhlenbeck process).
- The script prints the measured τ_glob(N) and τ_block(N) next to it.
- The ratio τ_glob/τ_RW near 1 means N is slow on its own. Much larger than 1 means N follows a slower hidden
  coordinate y. A higher acceptance of the same ±1 moves would then not help, because it speeds up only the fast
  fluctuations of N about the value set by y. What helps is a move that relaxes y. That can be a new add/rm proposal
  if add/rm are what changes y; the benchmark does not say which moves do. A test move that changes the suspected y
  and not N decides. At α = 10 `scl_momenta` keeps every line, rescales only momenta, and shortened τ(n_int) about
  20-fold: momenta are part of y there.
- The script first checks the identity Σ(accepted add − accepted rm) = Σ ΔN over both classes. It proves that no other
  update changes N.

Derivation, caveats and the α = 10 results: `latex_notes/mixing_diagnostics.tex`.

| Panel | Shows |
|---|---|
| (a) | n_int per chain against the step |
| (b) | ρ(t) of every scalar (global mean), log lag axis |
| (c) | τ_int(W) of the Sokal sum (lines) and the blocking estimate (symbols): converged where they flatten |
| (d) | acceptance of every update per time block |
| (e) | acceptance of add/rm of internal lines against n_int (deciles) |
| (f) | the internal line lengths in the n_int_max and n_int_min snapshots |

`--selftest` checks τ_int on AR(1) chains (exact τ_int = (1 + φ)/(1 − φ)), the plateau of the global ρ(t) for chains
offset from each other, τ_RW on a birth–death chain, and the reading of a truncated npy file.

---

## `trace_distribution.py`: marginal distribution of a monitored scalar

```
python trace_distribution.py LABEL=PREFIX[:BLOCK_STEPS] [LABEL=PREFIX[:BLOCK_STEPS] ...] [--column n_int]
                             [--burn 1e8] [--nboot 2000] [--seed 1]
python trace_distribution.py --selftest
```

It reads the same `bin/mixing_trace` files as `mixing_analysis.py`, drops the rows before `--burn`, and pools the
chains of each run. Per run it prints the mean, the standard deviation, the skewness, the excess kurtosis and the
quantiles q01 … q99 as (q − mean)/std, next to the Gaussian values Φ⁻¹(q). The quantiles come in two versions:

- **`r.` raw:** `np.quantile` of the sorted sample (linear rule, Hyndman–Fan type 7), standardized with the sample std.
- **`d.` dequantized,** only when the column holds integers (n_int, n_ext): each value k is read as a uniform density
  on [k − ½, k + ½]. The CDF is then piecewise linear, F(k − ½) = #(x < k)/n and F(k + ½) = #(x ≤ k)/n, and
  Q(q) = k − ½ + (qn − #(x < k))/#(x = k) in the bin where #(x < k) ≤ qn < #(x ≤ k). It is standardized with that
  density's std, √(var + 1/12). Raw quantiles of integer data sit on integers, up to ½ unit (0.5/std standardized)
  away from the continuous value, and their bootstrap errors jump in whole units. For n_int at α = 10 (std ≈ 46) that
  is up to 0.011, as large as the errors themselves. The dequantized version has neither problem.

Then:

- the deviation of each quantity from the Gaussian in units of its error, with an indicative χ² (the quantiles are
  correlated, so χ²/dof is only a rough summary), for the dequantized and the raw quantiles;
- the difference of every run from the first one listed, in σ (errors added in quadrature);
- mean, std, skewness and kurtosis per chain. Pooled chains sitting at different means look wider and flatter than
  any single chain: a sign of an unmixed slow mode, not of a different distribution.

**Errors.** Block bootstrap over non-overlapping blocks of `BLOCK_STEPS` (default 5e7) in each chain. The blocks must
be longer than τ_int of the scalar (from `mixing_analysis.py`). When τ_int is only a lower bound (`>`), the errors are
underestimates. Example (α = 10 at p = (1, 0, 0), with and without `scl_momenta`):

```
python trace_distribution.py on=runs/mix_a10p/a10p_on off=runs/mix_a10p/a10p_off:1.8e8
```

`--selftest` checks the dequantized quantiles on uniform integers (exact), on a gap with no counts, and on a rounded
Gaussian with σ = 46 (standardized quantiles within 0.01 of Φ⁻¹; the raw ones are off by up to 0.008).
