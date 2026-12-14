#ifndef LK_PARAMS_HPP
#define LK_PARAMS_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <Eigen/Core>
#include <simplemc/accs/batch_acc.hpp>
#include <simplemc/accs/jackknife.hpp>
#include <simplemc/mpi/mpi_fwd.hpp>
#include <simplemc/serialize/concepts.hpp>
#include "diagram/diagram_config.hpp"
#include "measurements/lk_derivatives.hpp"

// The renormalised Luttinger-Kohn parameters A_P, B_P, C_P of the polaron triplet at p = 0, separately: the
// matrix-resolved estimator of latex_notes/eff_mass_lk_estimator.tex, Sec. 6. (The trace estimator eff_mass_lk only
// gives A_P + 2 B_P at p = 0.)
//
// In the vacuum sector (no external line) the diagrams' orbital matrices sum to the orbital Green function G_ij(p, tau).
// For large tau only the ground triplet survives, with an LK effective Hamiltonian H_P(d) = d_a d_b K^P_ab / 2, and
//     F_ab,ij(tau) = d_a d_b G_ij(0, tau) / g_0(tau) = -tau (K^P_ab)_ij + c_ab,ij + O(e^{-gap tau}),
// g_0 = tr G / 3, c the p dependence of the residue (same tensor structure as K^P). K^P has the entries
// (K_aa)_aa = 2 A_P, (K_aa)_ii = 2 B_P (i != a), (K_ab)_ab = C_P (a != b): with the cubic averages
//     2 A_P = (1/3) sum_a K_aa,aa,   2 B_P = (1/6) sum_{a != i} K_aa,ii,   C_P = (1/6) sum_{a != b} K_ab,ab,
// and every other component of F vanishes by symmetry (24 of the 36: reported as checks).
//
// Per sample, P the orbital product and P_ab its second derivatives (lk_derivatives.hpp), delta_0 the vacuum indicator
// and d = delta_0 s:
//     [6 ab + ij]       n_ab,ij = 3 delta_0 sym(P_ab)_ij / |tr P|    (ab, ij: xx yy zz xy xz yz; sym in ij as qp_weights)
//     [36 + 6 ab + ij]  tau n_ab,ij
//     [72] d   [73] d tau   [74] d tau^2   [75] delta_0
// Samples with external lines enter as zeros (they still count for the vacuum fraction): with external lines the
// orbital indices label the boundary electron, not the polaron state (note, Sec. 7).
//   - tau_fixed: F = <n> / <d>, and K = -F / tau_D, biased by c / tau_D. Two runs at tau_1 < tau_2 remove the offset:
//     K = -(F(tau_2) - F(tau_1)) / (tau_2 - tau_1); the reduced F_A, F_B, F_C are written for this (2A_P = -dF_A/dtau,
//     2B_P = -dF_B/dtau, C_P = -dF_C/dtau).
//   - varying tau_D: K and c from the moment equations <n> = c <d> - K <d tau>, <tau n> = c <d tau> - K <d tau^2>
//     (every sampled tau_D >= tau_min must be asymptotic), in one run.
// Valid at p = 0 only (input::validate). Statistics, several ranks, checkpoints as in eff_mass_measurement.
// Output: <prefix>_lk_params.dat (write()) and, through summary(), <prefix>_lk_params_chains.dat.
//
// all_sectors = true (registered as lk_params_full): the same sample in every sector, external lines included, d = s
// for every sample (the normalisation is tr T / 3 over all sectors) and [75] still the vacuum indicator. There the
// orbital indices label the boundary electron, and the note (Sec. 7) argues that the result is
//     A + 2B exact (the trace part: no offset, exponential corrections only),
//     (A - B)_full = (lambda_E / lambda_A) (A_P - B_P),   C_full = (lambda_T / lambda_A) C_P,
// the Ham-type reduction factors of the boundary electron's orbital operator in the triplet: the test of the argument
// is the comparison with the vacuum estimator in the same run. Needs unrestricted external lines (input::validate).
// Output: <prefix>_lk_params_full.dat and <prefix>_lk_params_full_chains.dat, same layout as the vacuum files.
struct lk_params_measurement {
    using acc_type = simplemc::batch_acc_dynamic<double>;

    diagram_cfg * const cfg {nullptr};
    const double tau_min {0.};          // -1 (unused) when tau_fixed
    const bool tau_fixed {false};
    const double tau_length {-1.};
    const bool all_sectors {false};     // false: vacuum sector only (lk_params); true: every sector (lk_params_full)

    std::shared_ptr<lk_derivatives::product_cache> cache;    // shared derivative walk, or nullptr
    acc_type acc;
    std::uint64_t n_measured {0};       // configurations accumulated
    std::uint64_t n_vacuum {0};         // ... of which in the vacuum sector
    std::uint64_t n_negative {0};       // ... samples with sign -1 (vacuum samples only, unless all_sectors)

    static constexpr int n_sample {76};

    struct result {
        std::array<double, 36> F {}, F_error {};        // [6 ab + ij]
        std::array<double, 36> K {}, K_error {};        // -F/tau_D (fixed) or the regression slope (varying)
        std::array<double, 36> c {}, c_error {};        // regression offset (varying tau_D only)
        double A {0.}, A_error {0.}, B {0.}, B_error {0.}, C {0.}, C_error {0.};             // from K
        double cA {0.}, cA_error {0.}, cB {0.}, cB_error {0.}, cC {0.}, cC_error {0.};       // from c
        double FA {0.}, FA_error {0.}, FB {0.}, FB_error {0.}, FC {0.}, FC_error {0.};       // reduced F
        double ApB2 {0.}, ApB2_error {0.};
        double vacuum {0.}, vacuum_error {0.};          // fraction of samples in the vacuum sector
        double vacuum_sign {0.}, vacuum_sign_error {0.}; // <s> in the vacuum sector, or over all sectors (all_sectors)
        bool regression {false};
    };

    // cache: shared with eff_mass_lk so that the derivative walk runs once per configuration (nullptr: own walk)
    lk_params_measurement(diagram_cfg * cfg, double tau_min, bool tau_fixed = false, std::size_t n_batches = 256,
                          std::shared_ptr<lk_derivatives::product_cache> cache = nullptr, bool all_sectors = false);

    // the per-sample vector; false if the trace is zero or not finite
    bool sample(Eigen::VectorXd & out) const;
    void measure();

    Eigen::VectorXd ratios(const Eigen::VectorXd & x) const;
    auto jackknifeRatios() const {
        return simplemc::jackknife<simplemc::varalg::welford>([this](const Eigen::VectorXd & x){ return ratios(x); }, acc);
    }
    result normalised() const;

    // the component kinds of [6 ab + ij]: 0 A, 1 B, 2 C, -1 zero by cubic symmetry
    static int kind(int ab, int ij);

    static std::vector<std::string> summaryNames();
    std::vector<double> summary() const;

    void write(const std::string & path) const;

    friend void simplemc_mpi_collect(const simplemc::mpi::communicator & comm, lk_params_measurement & m);

    template <simplemc::serializer S>
    friend void simplemc_save(S s, const lk_params_measurement & m){
        s.save_at("acc", m.acc);
        s.save_at("n_measured", m.n_measured);
        s.save_at("n_vacuum", m.n_vacuum);
        s.save_at("n_negative", m.n_negative);
        if (m.all_sectors) { s.save_at("all_sectors", true); }   // absent in vacuum-sector checkpoints (format unchanged)
    }
    template <simplemc::serializer S>
    friend void simplemc_load(const S & s, lk_params_measurement & m){
        bool saved_all {false};
        s.try_load_at("all_sectors", saved_all);
        if (saved_all != m.all_sectors) {
            throw std::runtime_error("lk_params: the checkpoint was written in the other sector mode (vacuum vs all sectors)");
        }
        s.load_at("acc", m.acc);
        s.load_at("n_measured", m.n_measured);
        s.load_at("n_vacuum", m.n_vacuum);
        s.load_at("n_negative", m.n_negative);
    }
};

#endif // !LK_PARAMS_HPP
