// mixing_trace: time series of a diagramc chain, for autocorrelation and acceptance diagnostics.
//
//     mpirun -n N mixing_trace input.json <out_prefix> <steps> <every> <max_hours> [snap_every] [snap_burn]
//
// Every rank runs one chain exactly as diagramc builds it (Chain, startChain, makeUpdateSet with the input's
// weights, simplemc::metropolis_kernel), but without thermalization or estimators: the chain is recorded from step 0,
// so the approach to equilibrium stays visible and the analysis chooses what to discard.
//
// Every `every` steps one row is appended to <out_prefix>_rank<r>.npy (float64, C order):
//     step, then the convergence_monitor scalars (n_int, n_ext, Y2_tau, rms_w, rms_k, energy: the quantities of the
//     R-hat test, energy = the gs_energy estimate X of the current diagram), then for every update in the set's
//     order the cumulative number of proposals and acceptances (<name>_prop, <name>_acc), so the acceptance over any
//     stretch of the run is a difference of two rows.
// The header is written for the planned number of rows and rewritten with the actual one at the end; the rows are
// flushed every 100, so a killed run leaves a file numpy cannot load directly but whose data, after the header, are
// complete rows (python_scripts/mixing_analysis.py reads both).
//
// Snapshots of whole diagrams (diagram/diagram_io.hpp: tau_D, the lines in slot order [t_cre, t_ann, wx, wy, wz,
// mode], the segment momenta), one JSON object per line in <out_prefix>_snapshots_rank<r>.jsonl:
//     "periodic"   every snap_every steps (default 1e8), step 0 included;
//     "n_int_max", "n_int_min"   the diagrams with the largest and the smallest n_int seen at the recorded steps
//                after snap_burn (default steps / 10), written at the end: the two ends of the slow mode.
// <out_prefix>_columns.json (root) names the columns and records the run's settings. At the end the root prints the
// update table summed over the chains, as in <prefix>_run.dat.
//
// Steps are kernel steps (one proposed update each). The ranks do not synchronise until the end, where every rank
// stops at `steps` or at max_hours (each by its own clock), then the update counters are combined.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <mpi.h>
#include <nlohmann/json.hpp>
#include <simplemc/mc/kernels.hpp>
#include <simplemc/mc/update_stats.hpp>
#include <simplemc/mpi/communicator.hpp>
#include <simplemc/mpi/environment.hpp>
#include "diagram/chain.hpp"
#include "diagram/diagram_io.hpp"
#include "io/npy.hpp"
#include "io/run_input.hpp"
#include "measurements/convergence_monitor.hpp"
#include "updates/dmc_update_set.hpp"

namespace {
    // a step count written as an integer or in exponent form (5e9); min_value 0 or 1
    std::uint64_t parseCount(const char * s, const char * what, double min_value = 1.){
        const double v {std::stod(s)};
        if (!(v >= min_value) || v > 1e18 || v != std::floor(v)) {
            throw std::invalid_argument(std::string {what} + ": an integer >= " + std::to_string(static_cast<int>(min_value)));
        }
        return static_cast<std::uint64_t>(v);
    }

    // the size of an npy header for the given shape (npy::writeHeader into a scratch stream)
    long headerSize(std::size_t rows, std::size_t cols){
        char * buf {nullptr};
        std::size_t len {0};
        std::FILE * m {open_memstream(&buf, &len)};
        if (m == nullptr) { return -1; }
        const bool ok {npy::writeHeader(m, rows, cols)};
        std::fclose(m);
        std::free(buf);
        return ok ? static_cast<long>(len) : -1;
    }

    nlohmann::json linesJson(const std::vector<LineState> & lines){
        nlohmann::json out = nlohmann::json::array();
        for (const LineState & l : lines) { out.push_back({l.t_cre, l.t_ann, l.w[0], l.w[1], l.w[2], l.mode}); }
        return out;
    }

    struct Snapshot {
        std::uint64_t step {0};
        std::vector<double> scalars;
        DiagramState state;
    };

    nlohmann::json snapshotJson(int rank, const char * trigger, const Snapshot & s, const std::vector<std::string> & names){
        nlohmann::json sc = nlohmann::json::object();
        for (std::size_t i {0}; i < names.size(); ++i) { sc[names[i]] = s.scalars[i]; }
        nlohmann::json k = nlohmann::json::array();
        for (const auto & v : s.state.k) { k.push_back({v[0], v[1], v[2]}); }
        return {{"rank", rank}, {"step", s.step}, {"trigger", trigger}, {"scalars", sc}, {"tau_D", s.state.tau_D},
                {"internal", linesJson(s.state.internal)}, {"external", linesJson(s.state.external)}, {"k", k}};
    }

    int run(int argc, char ** argv, const simplemc::mpi::communicator & comm){
        const int rank {comm.rank()};
        const bool root {rank == 0};
        if (argc < 6) {
            if (root) {
                std::fprintf(stderr, "usage: mixing_trace input.json <out_prefix> <steps> <every> <max_hours> [snap_every] [snap_burn]\n");
            }
            return 2;
        }
        const std::string input_path {argv[1]}, prefix {argv[2]};
        const std::uint64_t steps {parseCount(argv[3], "steps")};
        const std::uint64_t every {parseCount(argv[4], "every")};
        const double max_hours {std::stod(argv[5])};
        const std::uint64_t snap_every {argc > 6 ? parseCount(argv[6], "snap_every") : 100'000'000ULL};
        const std::uint64_t snap_burn {argc > 7 ? parseCount(argv[7], "snap_burn", 0.) : steps / 10};
        if (every > steps || snap_every % every != 0 || !(max_hours > 0.)) {
            throw std::invalid_argument("need every <= steps, snap_every a multiple of every, max_hours > 0");
        }

        simplemc::simulation_params params {input::defaultParams()};
        run_input in;
        input::load(input_path, params, in);
        input::applyGlobals(in);

        Chain chain(in, rank);
        startChain(chain, in, rank);
        dmc_update_set us {makeUpdateSet(&chain.cfg, &chain.rng, in.update_weights)};
        simplemc::metropolis_kernel kernel {us};
        kernel.prepare();

        // the monitored scalars, energy included, sign left out (C = 0 here; the scalars() order is fixed)
        const convergence_monitor mon {&chain.cfg, convergence_monitor::Options {.tau_D = false, .sign = false, .energy = true,
                                                                                .orbital = false, .n_batches = 8}};
        std::vector<std::string> columns {"step"};
        columns.insert(columns.end(), mon.names().begin(), mon.names().end());
        const std::vector<simplemc::update_stats> st0 {us.stats()};
        for (const auto & s : st0) { columns.push_back(s.name + "_prop"); columns.push_back(s.name + "_acc"); }
        const std::size_t cols {columns.size()};
        const std::size_t n_scalars {mon.names().size()};
        const std::size_t rows_planned {static_cast<std::size_t>(steps / every) + 1};      // step 0 included

        if (root) {
            const nlohmann::json side {{"columns", columns}, {"every", every}, {"steps", steps}, {"max_hours", max_hours},
                                       {"snap_every", snap_every}, {"snap_burn", snap_burn}, {"ranks", comm.size()},
                                       {"input", input_path}, {"seed", in.rng.seed}};
            std::ofstream(prefix + "_columns.json") << side.dump(2) << '\n';
            std::printf("mixing_trace: %d chain(s), %llu steps, a row every %llu steps (%zu columns), max %.2f h\n", comm.size(),
                        static_cast<unsigned long long>(steps), static_cast<unsigned long long>(every), cols, max_hours);
            input::print(in, stdout);
            std::fflush(stdout);
        }

        const std::string npy_path {prefix + "_rank" + std::to_string(rank) + ".npy"};
        std::FILE * f {std::fopen(npy_path.c_str(), "wb")};
        if (f == nullptr) { throw std::runtime_error("cannot open " + npy_path); }
        if (!npy::writeHeader(f, rows_planned, cols)) { throw std::runtime_error("cannot write " + npy_path); }
        const long data_offset {std::ftell(f)};
        std::ofstream snaps(prefix + "_snapshots_rank" + std::to_string(rank) + ".jsonl");

        const auto t0 {std::chrono::steady_clock::now()};
        const auto hours {[&]{ return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 3600.; }};
        std::vector<double> row(cols);
        std::optional<Snapshot> best_max, best_min;
        std::size_t rows {0};
        std::uint64_t step {0};
        int last_percent {-1};
        for (;;) {
            // record the current diagram
            const std::vector<double> sc {mon.scalars()};
            row[0] = static_cast<double>(step);
            for (std::size_t i {0}; i < n_scalars; ++i) { row[1 + i] = sc[i]; }
            const std::vector<simplemc::update_stats> st {us.stats()};
            for (std::size_t u {0}; u < st.size(); ++u) {
                row[1 + n_scalars + 2 * u] = static_cast<double>(st[u].nprops);
                row[2 + n_scalars + 2 * u] = static_cast<double>(st[u].naccs);
            }
            if (std::fwrite(row.data(), sizeof(double), cols, f) != cols) { throw std::runtime_error("write failed: " + npy_path); }
            ++rows;
            if (rows % 100 == 0) { std::fflush(f); }

            if (step % snap_every == 0) {
                snaps << snapshotJson(rank, "periodic", Snapshot {step, sc, captureDiagram(chain.cfg)}, mon.names()).dump() << '\n';
                snaps.flush();
            }
            if (step >= snap_burn) {            // sc[0] = n_int
                if (!best_max || sc[0] > best_max->scalars[0]) { best_max = Snapshot {step, sc, captureDiagram(chain.cfg)}; }
                if (!best_min || sc[0] < best_min->scalars[0]) { best_min = Snapshot {step, sc, captureDiagram(chain.cfg)}; }
            }

            const int percent {static_cast<int>(100. * static_cast<double>(step) / static_cast<double>(steps))};
            if (root && percent != last_percent) {
                last_percent = percent;
                std::printf("[trace] %3d%%  step %.3e  %.2f h  n_int %.0f  n_ext %.0f  energy %.4f\n", percent,
                            static_cast<double>(step), hours(), sc[0], sc[1], sc[n_scalars - 1]);
                std::fflush(stdout);
            }
            if (step + every > steps || hours() >= max_hours) { break; }

            for (std::uint64_t i {0}; i < every; ++i) { kernel.step(chain.rng); }
            step += every;
        }

        // the actual row count into the header (same padded length; otherwise the planned shape stays and the reader
        // falls back to the file size)
        if (headerSize(rows, cols) == data_offset) {
            std::fseek(f, 0, SEEK_SET);
            npy::writeHeader(f, rows, cols);
        }
        else {
            std::fprintf(stderr, "mixing_trace (rank %d): header length changed, shape left at the planned %zu rows\n", rank, rows_planned);
        }
        std::fclose(f);
        if (best_max) { snaps << snapshotJson(rank, "n_int_max", *best_max, mon.names()).dump() << '\n'; }
        if (best_min) { snaps << snapshotJson(rank, "n_int_min", *best_min, mon.names()).dump() << '\n'; }
        snaps.close();

        // update table over all chains (collective: every rank gets here after its own loop)
        simplemc_mpi_collect(comm, us);
        if (root) {
            std::printf("\nmixing_trace: rank 0 recorded %zu rows (%llu steps) in %.2f h\n\n# updates, summed over the chains\n", rows,
                        static_cast<unsigned long long>(step), hours());
            simplemc::print(us.stats(), stdout);
        }
        return 0;
    }
}

int main(int argc, char ** argv){
    simplemc::mpi::environment env {argc, argv};
    const simplemc::mpi::communicator comm;
    try {
        return run(argc, argv, comm);
    }
    catch (const std::exception & e) {
        std::fprintf(stderr, "mixing_trace (rank %d): %s\n", comm.rank(), e.what());
        MPI_Abort(comm, 1);
    }
    return 1;
}
