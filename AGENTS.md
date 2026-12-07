# AGENTS.md — quick instructions for coding agents

Machine-specific details (CPU layout and run pinning, Python interpreter, cluster access) are in `AGENTS.local.md`
(git-ignored). Read it if it exists.

## What this is
- DMC_Trace: diagrammatic Monte Carlo for the Fröhlich polaron. It handles Luttinger–Kohn three-band bands
  (A, B, C) and simple parabolic bands.
- C++23, MPI, Eigen, simplemc, nlohmann/json and fmt.
- One binary, `bin/diagramc`, with one Markov chain per MPI rank.
- Atomic units: Hartree, Bohr, ħ = 1. The band energy is E(k) = k² × (eigenvalue of the LK matrix).

## Layout
- `src/` and `include/` mirror each other:
  - `diagram/`: the diagram data structures;
  - `updates/`: the MC moves;
  - `measurements/`: the estimators;
  - `io/`: input, checkpoint, npy;
  - `comp_method/`;
  - `utils/`.
- `src/main.cpp`: the run driver, plus estimator registration and output.
- `inputs/`: `default.json` (generated, never edited by hand), `README.md` (documents every key) and
  `job_template.slurm`.
- `tests/`: `test_*.cpp`, each its own executable, with shared helpers in `test_common.hpp`. `tools/` holds the
  benchmarks.
- `python_scripts/`: analysis and plotting, documented in their README.
- `latex_notes/` and `markdown_notes/` hold derivations and design notes; `runs/` holds local run directories. All
  three are git-ignored.

## Build and test
- `make` builds the release with `-Werror`; `make debug` adds ASan and UBSan.
- `make -C tests run` builds and runs every test and exits non-zero on a failure. Run it after every C++ change.
- `make -C tests bench` builds the micro-benchmarks.
- Library paths and the compiler are set in `config.mk`, with overrides in `config.local.mk` (git-ignored). Override
  `MPICXX`, never `CXX`.

## Running
- `cd runs/<dir> && mpirun -n N ../../bin/diagramc input.json`.
  - On a path that does not exist, diagramc writes the default input there and exits.
  - Outputs are `<output.prefix>_*.dat`, plus checkpoints.
- **Long or multi-core runs:** build and prepare everything, report the launch command, and wait for the user's
  explicit go. Short test runs are fine.

## Rules for code changes
- **New or changed input key:** all four steps are needed; `test_run_input` fails until they are done.
  1. Field, `save_at` and `try_load_at` in `include/io/run_input.hpp`.
  2. Validation and the print line in `src/io/run_input.cpp`.
  3. Regenerate the defaults: `rm inputs/default.json && bin/diagramc inputs/default.json`.
  4. Document the key in `inputs/README.md`.
- **Estimators:**
  - A new variant is a separate measurement, with its own name and its own output files.
  - Never change the format of an existing output file: scripts and older runs depend on it.
  - Register an estimator in `measurement_names` (`include/io/run_input.hpp`) and in `src/main.cpp`.
- **Jackknife:** always `simplemc::jackknife<simplemc::varalg::welford>`. The default `varalg::standard` gives wrong
  errors when err/value ≲ 1e-4.
- **Fixed-τ mode** must keep working. It means `tau_fixed`, μ = 0, and no `chg_tau`, `str_diagram` or `scl_diagram`
  updates (they change the diagram length). Never
  assume μ < 0, and never assume τ varies.
- **`Vertex::vertexStrength()`** does not depend on the masses. In an update's `accept()`, refresh it only on the
  vertices whose phonon momentum w changed.
- **Style:**
  - match the surrounding code: brace initialisation, `const` wherever possible;
  - comments state the physics and the invariants;
  - keep the build free of warnings.

## Python, notes, git
- The Python scripts need numpy, matplotlib and scipy. Use the interpreter given in `AGENTS.local.md`, and never
  pip-install into a new venv.
- LaTeX notes are built with `latexmk -pdf`. Markdown notes become HTML with `pandoc -s --toc`.
- Git: single developer, linear history on `main`. Commit only when asked.
