// diagramc <input.json>
//
// One Markov chain per MPI rank: the input is read (io/run_input.hpp), each rank builds its own diagram, the
// chains are thermalized under R-hat control (the ranks are the chains: measurements/thermalization_control.hpp),
// then the production run measures the active estimators, the ranks are combined and the root writes
//     <prefix>_<estimator>.dat   one per active estimator (its write())
//     <prefix>_green_laguerre_cov.dat  the jackknife covariance of the Laguerre coefficients (green_laguerre write())
//     <prefix>_gs_energy_channels.dat  one energy per symmetry channel of p (vacuum sector; gs_energy_channels write())
//     <prefix>_eff_mass_lk.dat     velocity and inverse-mass tensor, any A, B, C (trace; A_P + 2B_P at p = 0)
//     <prefix>_lk_params.dat       A_P, B_P, C_P of the polaron triplet at p = 0 (vacuum sector, matrix-resolved)
//     <prefix>_electron_momentum.dat, _electron_momentum_3d.dat  n(k) per phonon sector and in 3D (electron_momentum write());
//                                      the bin scale k_s comes from rms_k of the thermalization (or measurements.momentum_scale)
//     <prefix>_<estimator>_chains.dat  gs_energy, gs_energy_channels, eff_mass, eff_mass_uniaxial, eff_mass_lk, lk_params, avg_sign, statistics: every chain's own value
//                                      and error
//     <prefix>_thermalization.dat  the R-hat checkpoints, per scalar (appended live)
//     <prefix>_rhat.dat            the same, one numeric row per checkpoint for plotting
//     <prefix>_run.dat           input, run parameters, update statistics, sign, thermalization outcome
//     <prefix>_input.json        the input actually used (every key, defaults filled in)
// Without an argument, or with a file that does not exist, the root writes the default input to that path
// (input.json without an argument) and the program exits.
//
// Checkpoint/restart (io/checkpoint.hpp): with checkpoint.enabled every rank writes
// <prefix>_checkpoints/rank<r>.msgpack after the thermalization, every checkpoint.interval seconds of production and at
// its end. A job with checkpoint.restart = true and the same number of ranks continues from those files: no
// thermalization, another params.max_steps of production (per job) within its own time budget, and the estimators keep
// accumulating, so the outputs cover all jobs.
//
// Wall time: params.max_time is the budget of the WHOLE job (default 84600 s = 23 h 30 min, input::defaultParams).
// The thermalization is ended collectively at the first R-hat checkpoint past it; the production gets what is left
// (skipped, exit code 3, if less than a minute). <prefix>_run.dat records the budget and why each phase ended.
//
// Starts: even ranks from the bare propagator, odd ranks from a random diagram (start.random_start), so that the
// chains approach the target from both sides. If R-hat does not pass before the thermalization cap, production
// runs anyway, with a warning and "thermalized: no" in <prefix>_run.dat.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <exception>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <mpi.h>
#include <simplemc/mc/json.hpp>
#include <simplemc/mc/kernels.hpp>
#include <simplemc/mc/measurement_set.hpp>
#include <simplemc/mc/progress_printer.hpp>
#include <simplemc/mc/run.hpp>
#include <simplemc/mc/simulation_stats.hpp>
#include <simplemc/mc/utils.hpp>
#include <simplemc/mpi/all_reduce.hpp>
#include <simplemc/mpi/broadcast.hpp>
#include <simplemc/mpi/communicator.hpp>
#include <simplemc/mpi/environment.hpp>
#include <simplemc/random/seed_rng.hpp>
#include <simplemc/random/xoshiro256.hpp>
#include "diagram/diagram_builder.hpp"
#include "diagram/diagram_config.hpp"
#include "diagram/diagram_io.hpp"
#include "diagram/phonon_manager.hpp"
#include "diagram/vertex_manager.hpp"
#include "io/checkpoint.hpp"
#include "io/run_input.hpp"
#include "measurements/convergence_monitor.hpp"
#include "measurements/electron_momentum.hpp"
#include "measurements/avg_sign.hpp"
#include "measurements/eff_mass.hpp"
#include "measurements/eff_mass_uniaxial.hpp"
#include "measurements/eff_mass_lk.hpp"
#include "measurements/lk_params.hpp"
#include "measurements/green_func.hpp"
#include "measurements/green_trace.hpp"
#include "measurements/green_laguerre.hpp"
#include "measurements/gs_energy.hpp"
#include "measurements/gs_energy_channels.hpp"
#include "measurements/qp_weights.hpp"
#include "measurements/statistics.hpp"
#include "measurements/thermalization_control.hpp"
#include "updates/dmc_update_set.hpp"

namespace {
    // The chain's state. Members in construction order (the managers and the config point at the members before
    // them); never moved, since the updates and the estimators keep pointers to cfg.
    struct Chain {
        simplemc::xoshiro256ss rng;
        VertexPointerManager internal;
        VertexPointerManager external;
        PhononModeManager modes;
        diagram_cfg cfg;

        Chain(const run_input & in, int rank)
            : rng(),
              internal(2 * in.diagram.max_internal_lines, &rng),
              external(2 * in.diagram.max_external_lines, &rng),
              modes(static_cast<int>(in.model.ph_energy.size()), in.phononModes(), &rng),
              cfg(in.diagram.p, in.diagram.tau_max, in.diagram.mu, &internal, &external, &modes)
        {
            simplemc::seed_rng(rng, rank, in.rng.seed);
        }

        Chain(const Chain &) = delete;
        Chain & operator=(const Chain &) = delete;
    };

    // the starting diagram: even ranks the bare propagator, odd ranks a random one (if start.random_start)
    void start(Chain & c, const run_input & in, int rank){
        const double tau_D {in.diagram.tau_D_start};
        if (in.start.random_start && rank % 2 == 1) {
            simplemc::xoshiro256ss builder;
            simplemc::seed_rng(builder, rank, in.rng.seed ^ 0x5bd1e9955bd1e995ULL);
            const numerical::SanitizeReport rep {diagram_builder::randomDiagram(c.cfg, builder, in.diagram.p, tau_D,
                                                                                in.randomDiagramSpec())};
            const double trace {c.cfg.diagram_head->right_component.trace()};
            if (!rep.clean() || !std::isfinite(trace) || trace == 0.) {
                throw std::runtime_error("rank " + std::to_string(rank) + ": no usable random start diagram (narrow the start ranges)");
            }
        }
        else {
            diagram_builder::reset(c.cfg, tau_D);
            diagram_builder::assignMomenta(c.cfg, in.diagram.p);
            if (!diagram_builder::finalize(c.cfg).clean()) {
                throw std::runtime_error("rank " + std::to_string(rank) + ": the bare propagator is not a clean diagram");
            }
        }
    }

    simplemc::progress_printer progress(const char * label, std::uint64_t max_steps, double max_time, bool root){
        // budgets: 0 disables one. The step budget is shown when there is one (production runs are capped by steps;
        // a time limit is then only a safeguard), else the time budget. One line per 5%, no '\r' redraws: the output
        // usually goes to a log file (and under mpirun stdout is a pty even then, so isatty cannot tell).
        const std::uint64_t steps {max_steps == std::numeric_limits<std::uint64_t>::max() ? 0 : max_steps};
        const double time {steps > 0 ? 0. : max_time};
        return simplemc::progress_printer {simplemc::progress_line {.prefix = label, .max_steps = steps, .max_time = time,
                                                                     .show_bar = steps > 0 || time > 0.},
                                           false, root, 0.05};
    }

    std::string outPath(const run_input & in, const std::string & what){ return in.output.prefix + "_" + what; }

    // Per-chain results (collective, before the ranks are merged): every rank's own summary() - value and jackknife
    // error of each quantity in m.summaryNames() - and its sample counters are gathered on the root, which writes
    // <prefix>_<name>_chains.dat: one line per rank, preceded by the mean over the chains with its standard error
    // and the chi^2/dof of the chains around their error-weighted mean (~1 if they agree, >> 1 for a stuck chain).
    template <typename M>
    void writeChains(const simplemc::mpi::communicator & comm, const M & m, const std::string & name, const run_input & in){
        std::vector<double> mine {m.summary()};
        mine.push_back(static_cast<double>(m.n_measured));
        mine.push_back(static_cast<double>(m.n_negative));
        const int n {static_cast<int>(mine.size())};
        const bool root {comm.rank() == 0};
        std::vector<double> all(root ? static_cast<std::size_t>(n * comm.size()) : 0);
        MPI_Gather(mine.data(), n, MPI_DOUBLE, root ? all.data() : nullptr, n, MPI_DOUBLE, 0, comm);
        if (!root) { return; }

        const std::vector<std::string> names {m.summaryNames()};
        const auto R {static_cast<std::size_t>(comm.size())};
        const auto row {[&](std::size_t r){ return all.data() + r * static_cast<std::size_t>(n); }};
        const std::string path {outPath(in, name + "_chains.dat")};
        std::FILE * f {std::fopen(path.c_str(), "w")};
        if (f == nullptr) { throw std::runtime_error("cannot open " + path); }
        std::fprintf(f, "# %s, per chain (one chain per MPI rank; each with its own delete-one-batch jackknife)\n", name.c_str());
        std::fprintf(f, "# p = %.10f %.10f %.10f   tau_fixed = %d   chains = %zu\n", in.diagram.p[0], in.diagram.p[1],
                     in.diagram.p[2], in.diagram.tau_fixed ? 1 : 0, R);
        for (std::size_t q {0}; q < names.size(); ++q) {
            // chains with a finite value and a positive error only
            double s {0.}, s2 {0.}, sw {0.}, swv {0.};
            std::size_t k {0};
            for (std::size_t r {0}; r < R; ++r) {
                const double v {row(r)[2*q]}, e {row(r)[2*q + 1]};
                if (!std::isfinite(v) || !std::isfinite(e) || e <= 0.) { continue; }
                s += v; s2 += v * v; sw += 1. / (e * e); swv += v / (e * e); ++k;
            }
            if (k < 2) {
                std::fprintf(f, "# %s: fewer than 2 chains with a result\n", names[q].c_str());
                continue;
            }
            const double kk {static_cast<double>(k)};
            const double mean {s / kk};
            const double sem {std::sqrt(std::max(s2 / kk - mean * mean, 0.) * kk / (kk - 1.) / kk)};
            const double wmean {swv / sw};
            double chi2 {0.};
            for (std::size_t r {0}; r < R; ++r) {
                const double v {row(r)[2*q]}, e {row(r)[2*q + 1]};
                if (std::isfinite(v) && std::isfinite(e) && e > 0.) { chi2 += (v - wmean) * (v - wmean) / (e * e); }
            }
            std::fprintf(f, "# %s: mean over %zu chains = %.10e +- %.3e (spread / sqrt(chains))   weighted mean = %.10e   "
                            "chi2/dof = %.3f\n", names[q].c_str(), k, mean, sem, wmean, chi2 / (kk - 1.));
        }
        std::fprintf(f, "# columns: rank");
        for (const auto & nm : names) { std::fprintf(f, " %s err", nm.c_str()); }
        std::fprintf(f, " n_measured n_negative\n");
        for (std::size_t r {0}; r < R; ++r) {
            std::fprintf(f, "%zu", r);
            for (std::size_t q {0}; q < names.size(); ++q) { std::fprintf(f, " %.10e %.3e", row(r)[2*q], row(r)[2*q + 1]); }
            std::fprintf(f, " %.0f %.0f\n", row(r)[2*names.size()], row(r)[2*names.size() + 1]);
        }
        std::fclose(f);
    }

    int run(int argc, char ** argv, const simplemc::mpi::communicator & comm){
        const double t0 {MPI_Wtime()};      // start of the job: params.max_time is the budget of the whole job
        const int rank {comm.rank()};
        const bool root {rank == 0};
        const std::filesystem::path path {argc > 1 ? argv[1] : "input.json"};

        // 1. input: written with the defaults if missing
        int have_input {root && std::filesystem::exists(path) ? 1 : 0};
        simplemc::mpi::broadcast(have_input, 0, comm);
        if (have_input == 0) {
            if (root) {
                input::writeDefault(path);
                std::printf("diagramc: wrote the default input to %s - edit it and run again\n", path.string().c_str());
            }
            return 0;
        }
        simplemc::simulation_params params {input::defaultParams()};     // keys missing from the file keep these
        run_input in;
        input::load(path, params, in);
        input::applyGlobals(in);
        if (root) {
            const std::filesystem::path dir {std::filesystem::path(in.output.prefix).parent_path()};
            if (!dir.empty()) { std::filesystem::create_directories(dir); }
            input::write(outPath(in, "input.json"), params, in);
            std::printf("diagramc: %d chain(s), input %s\n", comm.size(), path.string().c_str());
            input::print(in, stdout);
        }

        // 2. chain, start (or the checkpointed diagram), updates
        Chain chain(in, rank);
        diagram_cfg & cfg {chain.cfg};
        const bool restart {in.checkpoint.restart};
        const std::filesystem::path ckpt {checkpoint::path(in.output.prefix, rank)};
        // read from: ckpt, or the old flat layout if only that exists (the next save goes to ckpt)
        const std::filesystem::path ckpt_in {!std::filesystem::exists(ckpt) && std::filesystem::exists(checkpoint::legacyPath(in.output.prefix, rank))
                                             ? checkpoint::legacyPath(in.output.prefix, rank) : ckpt};
        checkpoint::Meta meta;          // this chain's: carried across jobs
        if (restart) {
            // every rank needs its own file, written by a job with the same number of ranks and an input whose
            // model, diagram and estimator settings are unchanged (collective checks: all ranks fail together)
            int ok {std::filesystem::exists(ckpt_in) ? 1 : 0};
            simplemc::mpi::all_reduce_in_place(ok, MPI_MIN, comm);
            if (ok == 0) {
                throw std::runtime_error("checkpoint.restart: missing checkpoint file(s) " + checkpoint::directory(in.output.prefix).string() + "/rank*.msgpack "
                                         "(rank " + std::to_string(rank) + ": " + (std::filesystem::exists(ckpt_in) ? "found" : "missing") + ")");
            }
            DiagramState saved;
            checkpoint::readHeader(ckpt_in, meta, saved);
            std::string why;
            if (meta.format != 1) { why = "unknown checkpoint format"; }
            else if (meta.n_ranks != comm.size()) {
                why = "written by " + std::to_string(meta.n_ranks) + " ranks, this job has " + std::to_string(comm.size());
            }
            else if (meta.rank != rank) { why = "the file belongs to rank " + std::to_string(meta.rank); }
            else if (meta.fingerprint != input::fingerprint(in)) {
                why = "the input's model, diagram or measurement settings differ from the checkpointed run's";
            }
            ok = why.empty() ? 1 : 0;
            simplemc::mpi::all_reduce_in_place(ok, MPI_MIN, comm);
            if (ok == 0) {
                throw std::runtime_error("checkpoint.restart: cannot continue" + (why.empty() ? std::string {" (another rank failed)"} : ": " + why));
            }
            const numerical::SanitizeReport rep {restoreDiagram(cfg, saved)};
            const double trace {cfg.diagram_head->right_component.trace()};
            if (!rep.clean() || !std::isfinite(trace) || trace == 0.) {
                throw std::runtime_error("checkpoint.restart: the restored diagram is not clean (rank " + std::to_string(rank) + ")");
            }
            cfg.n_negative = meta.n_negative;
            ++meta.jobs;
        }
        else {
            start(chain, in, rank);
        }
        dmc_update_set us {makeUpdateSet(&cfg, &chain.rng, in.update_weights)};
        simplemc::metropolis_kernel kernel {us};

        // 3. thermalization under R-hat control, ended also (collectively, by the root's clock) by the wall-time budget;
        //    skipped on a restart (the checkpointed chain is past it; its outcome comes from the checkpoint)
        const double budget {params.max_time};
        bool thermalized {meta.thermalized}, therm_timed_out {meta.therm_timed_out};
        std::uint64_t therm_steps {meta.therm_steps};
        double therm_time {meta.therm_time};
        double rms_k_therm {std::numeric_limits<double>::quiet_NaN()};    // mean rms_k of the final window, over the ranks
        if (in.thermalization.enabled && !restart) {
            simplemc::measurement_set therm {simplemc::measurement {convergence_monitor {&cfg, in.monitorOptions()}, "convergence"}};
            convergence_monitor & mon {therm.get<0>().value()};
            thermalization_control ctl {comm, mon.names(), mon.maxWindowBatches(), in.controlOptions()};
            // right after a merge each split chain holds maxWindowBatches/4 draws: a required ESS close to the draws makes
            // passing a matter of batch length (about 1/(1 - r) times the intended information) and lets every merge
            // reset the consecutive count
            const thermalization_control::Options copt {in.controlOptions()};
            const double r {thermalization_control::requiredEssFraction(copt, comm.size(), mon.maxWindowBatches())};
            if (root && r > in.thermalization.max_ess_fraction) {
                const double split {2. * comm.size()};
                const bool floor_sets {std::max(copt.min_bulk_ess_per_split_chain, copt.min_tail_ess_per_split_chain) * split
                                       >= std::max(copt.min_bulk_ess, copt.min_tail_ess)};
                const double draws {split * static_cast<double>(static_cast<double>(mon.maxWindowBatches()) / 4)};
                char cost[96];
                if (r < 1.) { std::snprintf(cost, sizeof cost, "passing needs ~%.1fx the intended information", 1. / (1. - r)); }
                else { std::snprintf(cost, sizeof cost, "thermalization may never pass"); }
                std::printf("diagramc: WARNING - the required ESS (%s) is %.0f%% of the %.0f draws in the window after a merge, "
                            "above max_ess_fraction = %.2f: %s. Use monitor_n_batches >= %zu%s\n",
                            floor_sets ? "set by the per-split-chain floor" : "set by the total", 100. * r, draws,
                            in.thermalization.max_ess_fraction, cost,
                            thermalization_control::batchesForFraction(copt, comm.size(), in.thermalization.max_ess_fraction),
                            floor_sets ? "" : ", or more ranks");
            }
            ctl.setDeadline(t0 + budget);
            if (root) { ctl.openLog(outPath(in, "thermalization.dat"), outPath(in, "rhat.dat")); }     // appended live
            const simplemc::simulation_params tp {in.thermalizationParams()};
            simplemc::progress_printer printer {progress("[thermalization]", tp.max_steps, 0., root)};
            const simplemc::simulation_ctx ctx {simplemc::run(chain.rng, kernel, therm, tp, simplemc::run_callbacks {
                .on_cycle = [&](const simplemc::simulation_ctx & c){ printer(c); },
                .on_checkpoint = [&](const simplemc::simulation_ctx & c){
                    const std::size_t seen {ctl.history().size()};      // the root's: a new record = an evaluation here
                    ctl.checkpoint(mon, c.steps_done);
                    const int every {in.thermalization.live_every};
                    if (root && every > 0 && ctl.history().size() > seen) {
                        const auto & rec {ctl.history().back()};
                        if (rec.checkpoint % every == 0 || rec.decision != 0) {
                            ctl.printRecord(stdout, rec);
                            std::fflush(stdout);
                        }
                    }
                },
                .stop_when = [&](const simplemc::simulation_ctx &){ return ctl.stopped(); }})};
            {
                // the scale of electron_momentum's bins: the monitor's rms_k over the last window (all of the run if it
                // has no window yet), averaged over the ranks (collective: every rank uses the same k_s)
                const auto & names {mon.names()};
                const auto ik {static_cast<std::size_t>(std::find(names.begin(), names.end(), "rms_k") - names.begin())};
                std::size_t B {0};
                const std::vector<double> w {mon.window(B)};
                double m {0.};
                if (B > 0) {
                    for (std::size_t b {0}; b < B; ++b) { m += w[ik * B + b]; }
                    m /= static_cast<double>(B);
                }
                else if (mon.acc.count() > 0) { m = mon.acc.mean()(static_cast<Eigen::Index>(ik)); }
                simplemc::mpi::all_reduce_in_place(m, MPI_SUM, comm);
                rms_k_therm = m / comm.size();
            }
            thermalized = ctl.thermalized();
            therm_timed_out = ctl.timedOut();
            therm_steps = ctx.steps_done;
            therm_time = ctx.runtime;
            if (root) {
                ctl.closeLog();     // the status line
                if (thermalized) {
                    std::printf("\ndiagramc: thermalized after %llu steps per chain\n", static_cast<unsigned long long>(therm_steps));
                }
                else {
                    std::printf("\ndiagramc: WARNING - R-hat did not pass within %llu steps per chain (%s); production runs anyway "
                                "if time is left (see %s)\n", static_cast<unsigned long long>(therm_steps),
                                therm_timed_out ? "wall-time budget reached" : "step cap reached", outPath(in, "thermalization.dat").c_str());
                }
            }
            us.reset_counters();
            cfg.n_negative = 0;
        }
        if (!restart) {
            meta.n_ranks = comm.size();
            meta.rank = rank;
            meta.thermalization_enabled = in.thermalization.enabled;
            meta.thermalized = thermalized;
            meta.therm_timed_out = therm_timed_out;
            meta.therm_steps = therm_steps;
            meta.therm_time = therm_time;
            meta.fingerprint = input::fingerprint(in);
        }

        // 4. production: every estimator is built (fixed types), the input selects the active ones. Built after the
        //    start, so that eff_mass* capture the final tau_D of fixed-length runs.
        const auto & d {in.diagram};
        const std::size_t nb {in.measurements.n_batches};
        // electron_momentum's k_s: the input's momentum_scale, else from rms_k of the thermalization, shifted to k - p
        // (only a scale: <|k - p|^2> ~ <k^2> - p^2, floored at a tenth of rms_k). On a restart the checkpoint restores
        // the original k_s. An inactive estimator gets the smallest layout (no 3D memory).
        const bool em_active {in.measurements_active.at("electron_momentum")};
        double k_scale {in.measurements.momentum_scale};
        if (!(k_scale > 0.)) {
            const double m {rms_k_therm}, p2 {d.p[0]*d.p[0] + d.p[1]*d.p[1] + d.p[2]*d.p[2]};
            k_scale = std::isfinite(m) && m > 0. ? std::sqrt(std::max(m * m - p2, 0.01 * m * m)) : 1.;
            if (em_active && !restart && !(std::isfinite(m) && m > 0.)) {
                throw std::runtime_error("electron_momentum: no k_s - set measurements.momentum_scale > 0 or enable the thermalization");
            }
        }
        if (root && em_active && !restart) { std::printf("diagramc: electron_momentum k_s = %.6g\n", k_scale); }
        // eff_mass_lk and lk_params share one derivative walk per configuration
        const auto lk_cache {std::make_shared<lk_derivatives::product_cache>()};
        simplemc::measurement_set ms {
            simplemc::measurement {gs_energy_measurement {&cfg, d.p, d.tau_min, d.tau_fixed, nb, in.measurements.sign_free}, "gs_energy"},
            simplemc::measurement {gs_energy_channels_measurement {&cfg, d.p, d.tau_min, d.tau_fixed, nb}, "gs_energy_channels"},
            simplemc::measurement {qp_weights_measurement {&cfg, d.p, d.tau_min, d.tau_fixed, nb, in.measurements.sign_free}, "qp_weights"},
            simplemc::measurement {eff_mass_measurement {&cfg, d.p, d.tau_min, d.tau_fixed, nb}, "eff_mass"},
            simplemc::measurement {eff_mass_uniaxial_measurement {&cfg, d.p, d.tau_min, d.tau_fixed, nb}, "eff_mass_uniaxial"},
            simplemc::measurement {eff_mass_lk_measurement {&cfg, d.p, d.tau_min, d.tau_fixed, nb, lk_cache}, "eff_mass_lk"},
            simplemc::measurement {lk_params_measurement {&cfg, d.tau_min, d.tau_fixed, nb, lk_cache}, "lk_params"},
            simplemc::measurement {green_func_measurement {&cfg, d.p, in.measurements.green_n_bins, in.measurements.boundary_phonons, nb},
                                   "green_func"},
            simplemc::measurement {green_trace_measurement {&cfg, d.p, in.measurements.green_n_bins, in.measurements.boundary_phonons,
                                                            in.measurements.split_sign, nb}, "green_trace"},
            simplemc::measurement {green_laguerre_measurement {&cfg, d.p, in.measurements.laguerre_l_max, in.measurements.laguerre_scale,
                                                               in.measurements.green_n_bins, in.measurements.boundary_phonons, nb},
                                   "green_laguerre"},
            simplemc::measurement {avg_sign_measurement {&cfg, d.tau_min, d.tau_fixed, nb}, "avg_sign"},
            simplemc::measurement {statistics_measurement {&cfg, in.measurements.statistics_tau_cutoff,
                                                           in.measurements.statistics_split_sign, nb}, "statistics"},
            simplemc::measurement {electron_momentum_measurement {&cfg, d.p, d.tau_min, d.tau_fixed, em_active ? nb : 2, k_scale,
                                                                  em_active ? in.measurements.momentum_n_bins_3d : 2,
                                                                  em_active ? in.measurements.momentum_n_bins_r : 2,
                                                                  em_active ? in.measurements.momentum_n_max : 1,
                                                                  em_active ? in.measurements.momentum_n_batches_3d : 2},
                                   "electron_momentum"}};
        simplemc::simulation_stats stats;
        if (restart) {
            // the rest of the chain's state: rng, update counters, estimators' data, production stats so far; then the
            // input's update weights and estimator selection, which may change between jobs
            checkpoint::load(ckpt_in, chain.rng, us, ms, stats);
            for (const auto & [name, w] : in.update_weights) { us.set_weight(name, w); }
        }
        for (const auto & [name, active] : in.measurements_active) { ms.set_active(name, active); }

        // checkpoints: the state of this rank's chain; written before the ranks are combined (the collect below
        // merges them in place)
        const auto save_checkpoint {[&](const char * phase, const simplemc::simulation_stats & st){
            meta.phase = phase;
            meta.n_negative = cfg.n_negative;
            checkpoint::save(ckpt, chain.rng, us, ms, st, cfg, meta);
        }};
        if (in.checkpoint.enabled && !restart) { save_checkpoint("thermalized", stats); }

        // the production gets what is left of the budget, the same value on every rank (the root's clock); it has no
        // collectives until the end, so ranks may stop at different step counts (the final collect merges them), and
        // checkpoints are written per rank, every checkpoint.interval seconds
        double remaining {budget - (MPI_Wtime() - t0)};
        simplemc::mpi::broadcast(remaining, 0, comm);
        constexpr double min_production_time {60.};
        const bool produce {remaining >= min_production_time};
        simplemc::simulation_params prod {params};
        prod.max_time = std::max(remaining, 0.);
        if (in.checkpoint.enabled) { prod.checkpoint_after_time = in.checkpoint.interval; }
        std::uint64_t prod_steps {0};
        if (produce) {
            simplemc::progress_printer printer {progress("[production]", prod.max_steps, prod.max_time, root)};
            const simplemc::simulation_ctx ctx {simplemc::run(chain.rng, kernel, ms, prod, simplemc::run_callbacks {
                .on_step = [&](const simplemc::simulation_ctx &){ cfg.countSign(); },
                .on_cycle = [&](const simplemc::simulation_ctx & c){ printer(c); },
                .on_checkpoint = [&](const simplemc::simulation_ctx & c){ save_checkpoint("production", stats + c); }})};
            prod_steps = ctx.steps_done;
            stats += ctx;
            if (root) { std::printf("\n"); }
            if (in.checkpoint.enabled) { save_checkpoint("production", stats); }
        }
        else if (root) {
            std::printf("diagramc: WARNING - only %.0f s of the %.0f s wall-time budget left after thermalization: production "
                        "skipped\n", std::max(remaining, 0.), budget);
        }
        const char * prod_end {!produce ? "skipped (budget used up)"
                               : prod_steps >= prod.max_steps ? "max_steps reached" : "wall-time budget reached"};

        // 5. combine the ranks (collective: every rank, the same active estimators) and write
        std::uint64_t n_negative {cfg.n_negative};
        simplemc::mpi::all_reduce_in_place(n_negative, MPI_SUM, comm);
        simplemc_mpi_collect(comm, us);
        simplemc_mpi_collect(comm, stats);
        // per-chain files first: the collect below merges the ranks' batches in place
        if (produce) {
            if (in.measurements_active.at("gs_energy")) {
                writeChains(comm, *ms.get<gs_energy_measurement>("gs_energy"), "gs_energy", in);
            }
            if (in.measurements_active.at("gs_energy_channels")) {
                writeChains(comm, *ms.get<gs_energy_channels_measurement>("gs_energy_channels"), "gs_energy_channels", in);
            }
            if (in.measurements_active.at("eff_mass")) {
                writeChains(comm, *ms.get<eff_mass_measurement>("eff_mass"), "eff_mass", in);
            }
            if (in.measurements_active.at("eff_mass_uniaxial")) {
                writeChains(comm, *ms.get<eff_mass_uniaxial_measurement>("eff_mass_uniaxial"), "eff_mass_uniaxial", in);
            }
            if (in.measurements_active.at("eff_mass_lk")) {
                writeChains(comm, *ms.get<eff_mass_lk_measurement>("eff_mass_lk"), "eff_mass_lk", in);
            }
            if (in.measurements_active.at("lk_params")) {
                writeChains(comm, *ms.get<lk_params_measurement>("lk_params"), "lk_params", in);
            }
            if (in.measurements_active.at("avg_sign")) {
                writeChains(comm, *ms.get<avg_sign_measurement>("avg_sign"), "avg_sign", in);
            }
            if (in.measurements_active.at("statistics")) {
                writeChains(comm, *ms.get<statistics_measurement>("statistics"), "statistics", in);
            }
        }
        int failed {0};
        // electron_momentum's batch means for post-processing: before the collect below, which merges acc in place
        if (produce && in.measurements_active.at("electron_momentum") && in.measurements.momentum_export_batches > 0) {
            try {
                const std::size_t rows {ms.get<electron_momentum_measurement>("electron_momentum")->exportBatches(
                    comm, in.output.prefix, in.measurements.momentum_export_batches)};
                if (root) { std::printf("diagramc: electron_momentum batch means exported (%zu rows)\n", rows); }
            }
            catch (const std::exception & e) {
                ++failed;
                if (root) { std::fprintf(stderr, "diagramc: electron_momentum batches not exported: %s\n", e.what()); }
            }
        }
        ms.for_each([&](auto & m){
            if (!produce || !m.is_active()) { return; }
            try {
                simplemc_mpi_collect(comm, m.value());
                if (root) { m.value().write(outPath(in, m.name() + ".dat")); }
            }
            catch (const std::exception & e) {     // e.g. fewer than 2 batches: the others are still written
                ++failed;
                if (root) { std::fprintf(stderr, "diagramc: %s not written: %s\n", m.name().c_str(), e.what()); }
            }
        });

        if (root) {
            const std::string run_path {outPath(in, "run.dat")};
            std::FILE * f {std::fopen(run_path.c_str(), "w")};
            if (f == nullptr) { throw std::runtime_error("cannot open " + run_path); }
            std::fprintf(f, "# diagramc run: %d chain(s), input %s\n", comm.size(), path.string().c_str());
            input::print(in, f);
            if (restart) {
                std::fprintf(f, "\n# restarted from the checkpoints %s/rank*.msgpack: job %d of these chains "
                                "(the thermalization below is the original job's)", checkpoint::directory(in.output.prefix).c_str(), meta.jobs);
            }
            std::fprintf(f, "\n# thermalized: %s, %llu steps per chain, %.1f s\n",
                         !meta.thermalization_enabled && !in.thermalization.enabled ? "not checked (thermalization disabled)"
                         : thermalized ? "yes (R-hat passed)" : therm_timed_out ? "NO (wall-time budget reached)" : "NO (step cap reached)",
                         static_cast<unsigned long long>(therm_steps), therm_time);
            if (em_active) {
                std::fprintf(f, "# electron_momentum: k_s = %.10g (%s)\n", ms.get<electron_momentum_measurement>("electron_momentum")->k_scale,
                             in.measurements.momentum_scale > 0. ? "measurements.momentum_scale"
                             : restart ? "from the checkpoint" : "rms_k of the thermalization");
            }
            std::fprintf(f, "# wall-time budget = %.0f s for the whole job; production limit = %.0f s; production: %s; "
                            "%llu production steps per chain in this job\n",
                         budget, prod.max_time, prod_end, static_cast<unsigned long long>(prod_steps));
            std::fprintf(f, "\n# production parameters (max_time: what was left of the budget)\n");
            simplemc::print(prod, f);
            std::fprintf(f, "\n# production, summed over the chains%s\n", restart ? " and over all jobs" : "");
            simplemc::print(stats, f);
            std::fprintf(f, "Negative-sign steps = %llu (fraction %.6g)\n", static_cast<unsigned long long>(n_negative),
                         stats.cumulative_steps > 0 ? static_cast<double>(n_negative) / static_cast<double>(stats.cumulative_steps) : 0.);
            std::fprintf(f, "\n# updates, summed over the chains\n");
            simplemc::print(us.stats(), f);
            std::fclose(f);

            // headline results
            if (in.measurements_active.at("gs_energy")) {
                if (const auto * e {ms.get<gs_energy_measurement>("gs_energy")}; e != nullptr && e->acc.batches().size() >= 2) {
                    const auto r {e->normalised()};
                    std::printf("E0 = %.10Lg +- %.3Lg\n", r.energy, r.energy_error);
                }
            }
            if (in.measurements_active.at("gs_energy_channels")) {
                if (const auto * e {ms.get<gs_energy_channels_measurement>("gs_energy_channels")}; e != nullptr && e->acc.batches().size() >= 2) {
                    const auto r {e->normalised()};
                    for (int c {0}; c < e->nChannels(); ++c) {
                        const auto i {static_cast<std::size_t>(c)};
                        std::printf("E[channel %d, dim %d] = %.10Lg +- %.3Lg   (share %.4Lg)\n", c, e->channels[i].dim,
                                    r.energy[i], r.energy_error[i], r.share[i]);
                    }
                }
            }
            if (in.measurements_active.at("eff_mass")) {
                if (const auto * e {ms.get<eff_mass_measurement>("eff_mass")}; e != nullptr && e->acc.batches().size() >= 2) {
                    const auto r {e->normalised()};
                    std::printf("m*/m = %.8Lg +- %.3Lg\n", r.mass_ratio, r.mass_ratio_error);
                }
            }
            if (in.measurements_active.at("eff_mass_uniaxial")) {
                if (const auto * e {ms.get<eff_mass_uniaxial_measurement>("eff_mass_uniaxial")}; e != nullptr && e->acc.batches().size() >= 2) {
                    const auto r {e->normalised()};
                    std::printf("m*_par/m_par = %.8Lg +- %.3Lg   m*_perp/m_perp = %.8Lg +- %.3Lg\n",
                                r.mass_ratio_par, r.mass_ratio_par_error, r.mass_ratio_perp, r.mass_ratio_perp_error);
                }
            }
            if (in.measurements_active.at("eff_mass_lk")) {
                if (const auto * e {ms.get<eff_mass_lk_measurement>("eff_mass_lk")}; e != nullptr && e->acc.batches().size() >= 2) {
                    const auto r {e->normalised()};
                    std::printf("eff_mass_lk: tr(1/m*)/3 = %.8Lg +- %.3Lg   A_P + 2B_P = %.8Lg +- %.3Lg\n",
                                r.inv_mass_iso, r.inv_mass_iso_error, r.ApB2, r.ApB2_error);
                }
            }
            if (in.measurements_active.at("lk_params")) {
                if (const auto * e {ms.get<lk_params_measurement>("lk_params")}; e != nullptr && e->acc.batches().size() >= 2) {
                    const auto r {e->normalised()};
                    std::printf("lk_params: A_P = %.8g +- %.3g   B_P = %.8g +- %.3g   C_P = %.8g +- %.3g%s\n",
                                r.A, r.A_error, r.B, r.B_error, r.C, r.C_error,
                                r.regression ? "" : "   (fixed tau_D: biased by c/tau)");
                }
            }
            if (in.measurements_active.at("avg_sign")) {
                if (const auto * e {ms.get<avg_sign_measurement>("avg_sign")}; e != nullptr && e->acc.batches().size() >= 2) {
                    const auto r {e->normalised()};
                    std::printf("<s> = %.8Lg +- %.3Lg\n", r.sign, r.sign_error);
                }
            }
            if (em_active) {
                if (const auto * e {ms.get<electron_momentum_measurement>("electron_momentum")}; e != nullptr && e->acc.batches().size() >= 2) {
                    const auto r {e->normalised()};
                    std::printf("electron_momentum: Z_0^t = %.8g +- %.3g   k_s = %.6g\n", r.Z[0], r.Z_error[0], e->k_scale);
                }
            }
            if (in.measurements_active.at("statistics")) {
                if (const auto * e {ms.get<statistics_measurement>("statistics")}; e != nullptr && e->acc.batches().size() >= 2) {
                    const auto r {e->normalised()};
                    std::printf("<n_int> = %.8g +- %.3g   <n_ext> = %.8g +- %.3g   (signed: %.8g +- %.3g   %.8g +- %.3g)\n",
                                r.value[0], r.error[0], r.value[1], r.error[1], r.value[3], r.error[3], r.value[4], r.error[4]);
                }
            }
            std::printf("diagramc: %llu steps in %.1f s (summed over the chains); results in %s_*\n",
                        static_cast<unsigned long long>(stats.cumulative_steps), stats.cumulative_time, in.output.prefix.c_str());
        }
        return !produce ? 3 : failed == 0 ? 0 : 2;
    }
}

int main(int argc, char ** argv){
    simplemc::mpi::environment env {argc, argv};
    const simplemc::mpi::communicator comm;
    try {
        return run(argc, argv, comm);
    }
    catch (const std::exception & e) {
        // input errors are raised identically on every rank; the root's message is enough there, but an error on
        // a single rank (e.g. its start diagram) must be visible too
        std::fprintf(stderr, "diagramc (rank %d): %s\n", comm.rank(), e.what());
        MPI_Abort(comm, 1);
    }
    return 1;
}
