#ifndef EFF_MASS_LK_HPP
#define EFF_MASS_LK_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <Eigen/Core>
#include <simplemc/accs/batch_acc.hpp>
#include <simplemc/accs/jackknife.hpp>
#include <simplemc/mpi/mpi_fwd.hpp>
#include <simplemc/serialize/concepts.hpp>
#include "diagram/diagram_config.hpp"
#include "measurements/lk_derivatives.hpp"

// Group velocity and inverse-mass tensor of the lowest state at p, for the full LK model (any A, B, C), from the
// sampling at p alone: the trace estimator of latex_notes/eff_mass_lk_estimator.tex, Sec. 5. It generalises eff_mass
// (A = B, C = 0) and eff_mass_uniaxial (C = 0), and reduces to them there.
//
// Shifting p -> p + d shifts every segment's momentum (external lines included) and leaves the couplings and phonon
// propagators unchanged, so a diagram's weight is W(p + d) = W_ph tr P(d) (lk_derivatives.hpp). With the logarithmic
// derivatives of one diagram, w_a = tr P_a / tr P and w_ab = tr P_ab / tr P, and <.> the signed average,
//     d_a ln Z = <w_a>,   d_a d_b ln Z = <w_ab> - <w_a><w_b>,
// and for tau_D >> 1 / gap
//     v_a = -<w_a> / tau,      (1/m*)_ab = d^2 E_0 / dp_a dp_b = -[<w_ab> - <w_a><w_b>] / tau.
// (1/m*) is d^2 E / dp^2: 2A at zero coupling along a band of energy A p^2 (it is NOT m/m*, unlike eff_mass).
// At p = 0 the ground state is the triplet, and the trace only sees the mean of its three inverse masses:
//     -<w_ab> / tau = (2/3) (A_P + 2 B_P) delta_ab      (trace rule; A_P, B_P, C_P separately: lk_params)
// The same averaging happens at p != 0 wherever the lowest branch is a degenerate pair (e.g. along (100), (111)).
//
// Per sample, s = sign(tr P), every entry carrying s (s w = tr P_. / |tr P|):
//     [0..2]   s w_a / tau          [3..8]   s w_ab / tau       (xx yy zz xy xz yz)
//     [9..14]  s w_ab               [15..20] tau s w_ab
//     [21] s   [22] s tau   [23] s tau^2
//   - tau_fixed: (1/m*)_ab = -[<w_ab/tau> - tau_D <w_a/tau><w_b/tau>], exact at any p;
//   - varying tau_D: -<w_ab/tau> without the <w_a><w_b> term, valid at p = 0 only (input::validate refuses p != 0),
//     and the in-run regression of <w_ab> on tau, <w_ab>(tau) = c_ab - tau (1/m*)_ab, from the moment equations
//         <s w_ab> = c <s> - M <s tau>,   <tau s w_ab> = c <s tau> - M <s tau^2>,
//     which removes the O(1/tau) offset c (the trace's analogue of the residue's p dependence) within one run.
//     With fixed tau_D the moments are degenerate and the regression is not reported.
//
// tau_min / tau_fixed, statistics, several ranks and checkpoints as in eff_mass_measurement.
// Output: <prefix>_eff_mass_lk.dat (write()) and, through summary(), <prefix>_eff_mass_lk_chains.dat.
struct eff_mass_lk_measurement {
    using acc_type = simplemc::batch_acc_dynamic<double>;

    diagram_cfg * const cfg {nullptr};
    const std::array<double, 3> p;
    const double tau_min {0.};          // -1 (unused) when tau_fixed
    const bool tau_fixed {false};
    const double tau_length {-1.};      // the fixed tau_D when tau_fixed (from the diagram at construction), else -1

    std::shared_ptr<lk_derivatives::product_cache> cache;    // shared derivative walk, or nullptr
    acc_type acc;
    std::uint64_t n_measured {0};
    std::uint64_t n_negative {0};

    struct result {
        Eigen::Matrix3d inv_mass {Eigen::Matrix3d::Zero()};        // (1/m*)_ab = d^2 E / dp_a dp_b
        Eigen::Matrix3d inv_mass_error {Eigen::Matrix3d::Zero()};
        Eigen::Vector3d eigenvalues {Eigen::Vector3d::Zero()};     // of inv_mass, ascending
        Eigen::Vector3d eigenvalues_error {Eigen::Vector3d::Zero()};
        long double inv_mass_iso {0.L}, inv_mass_iso_error {0.L};  // tr(1/m*) / 3
        long double ApB2 {0.L}, ApB2_error {0.L};                  // (3/2) inv_mass_iso: A_P + 2 B_P at p = 0
        Eigen::Vector3d velocity {Eigen::Vector3d::Zero()};
        Eigen::Vector3d velocity_error {Eigen::Vector3d::Zero()};
        bool regression {false};                                   // varying tau_D only
        Eigen::Matrix3d reg_inv_mass {Eigen::Matrix3d::Zero()};    // the slope M of <w_ab>(tau)
        Eigen::Matrix3d reg_inv_mass_error {Eigen::Matrix3d::Zero()};
        Eigen::Matrix3d reg_offset {Eigen::Matrix3d::Zero()};      // its intercept c
        Eigen::Matrix3d reg_offset_error {Eigen::Matrix3d::Zero()};
        long double reg_ApB2 {0.L}, reg_ApB2_error {0.L};
    };

    // cache: shared with lk_params so that the derivative walk runs once per configuration (nullptr: own walk)
    eff_mass_lk_measurement(diagram_cfg * cfg, std::array<double, 3> p, double tau_min, bool tau_fixed = false,
                            std::size_t n_batches = 256, std::shared_ptr<lk_derivatives::product_cache> cache = nullptr);

    // the per-sample vector (24 entries, see above); false if the trace is zero or not finite
    bool sample(Eigen::VectorXd & out) const;
    void measure();

    // [inv_mass (9, row-major), iso, ApB2, velocity (3), eigenvalues (3), reg_inv_mass (9), reg_offset (9), reg_ApB2]
    Eigen::VectorXd ratios(const Eigen::VectorXd & x) const;
    auto jackknifeRatios() const {
        return simplemc::jackknife<simplemc::varalg::welford>([this](const Eigen::VectorXd & x){ return ratios(x); }, acc);
    }
    result normalised() const;

    static std::vector<std::string> summaryNames();
    std::vector<double> summary() const;

    void write(const std::string & path) const;

    friend void simplemc_mpi_collect(const simplemc::mpi::communicator & comm, eff_mass_lk_measurement & m);

    template <simplemc::serializer S>
    friend void simplemc_save(S s, const eff_mass_lk_measurement & m){
        s.save_at("acc", m.acc);
        s.save_at("n_measured", m.n_measured);
        s.save_at("n_negative", m.n_negative);
    }
    template <simplemc::serializer S>
    friend void simplemc_load(const S & s, eff_mass_lk_measurement & m){
        s.load_at("acc", m.acc);
        s.load_at("n_measured", m.n_measured);
        s.load_at("n_negative", m.n_negative);
    }
};

#endif // !EFF_MASS_LK_HPP
