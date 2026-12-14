#include "measurements/lk_params.hpp"
#include <mpi.h>
#include <simplemc/mpi/all_reduce.hpp>
#include <simplemc/mpi/communicator.hpp>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>
#include "comp_method/weight_computation.hpp"
#include "measurements/lk_derivatives.hpp"

namespace {
    using lk_derivatives::pairs;
    constexpr int i_d {72};
    constexpr int i_vac {75};

    // mean over the components of one kind
    double reduce(const Eigen::VectorXd & v, int offset, int which){
        double sum {0.};
        int n {0};
        for (int ab {0}; ab < 6; ++ab) {
            for (int ij {0}; ij < 6; ++ij) {
                if (lk_params_measurement::kind(ab, ij) == which) { sum += v(offset + 6*ab + ij); ++n; }
            }
        }
        return sum / n;
    }
}

int lk_params_measurement::kind(int ab, int ij){
    if (ab == ij) { return ab < 3 ? 0 : 2; }
    if (ab < 3 && ij < 3) { return 1; }
    return -1;
}

lk_params_measurement::lk_params_measurement(diagram_cfg * cfg, double tau_min, bool tau_fixed, std::size_t n_batches,
                                             std::shared_ptr<lk_derivatives::product_cache> cache, bool all_sectors)
    : cfg(cfg),
      tau_min(tau_fixed ? -1. : tau_min),
      tau_fixed(tau_fixed),
      tau_length(tau_fixed ? cfg->current_tau_length : -1.),
      all_sectors(all_sectors),
      cache(std::move(cache)),
      acc(n_sample, n_batches)
{
    assert(cfg != nullptr);
}

bool lk_params_measurement::sample(Eigen::VectorXd & out) const {
    out = Eigen::VectorXd::Zero(n_sample);
    const bool vacuum {cfg->external_ph_manager->current_length == 0};
    if (!vacuum && !all_sectors) {
        // not in the vacuum sector: zeros, but the trace must still be a valid sample
        const double trace {cfg->diagram_head->right_component.trace()};
        return std::isfinite(trace) && trace != 0.;
    }
    lk_derivatives::product own;
    const lk_derivatives::product & r {cache ? cache->get(*cfg) : (own = lk_derivatives::productDerivatives(*cfg))};
    const double trace {r.P.trace()};
    if (!std::isfinite(trace) || trace == 0.) { return false; }
    const double abs_trace {std::abs(trace)};
    const double s {trace < 0. ? -1. : 1.};
    const double tau {cfg->current_tau_length};

    for (int ab {0}; ab < 6; ++ab) {
        const Eigen::Matrix3d & M {r.Pab[ab]};
        for (int ij {0}; ij < 6; ++ij) {
            const int i {pairs[ij][0]}, j {pairs[ij][1]};
            const double n {3. * 0.5 * (M(i, j) + M(j, i)) / abs_trace};
            out(6*ab + ij) = n;
            out(36 + 6*ab + ij) = tau * n;
        }
    }
    out(i_d) = s;
    out(73) = s * tau;
    out(74) = s * tau * tau;
    out(i_vac) = vacuum ? 1. : 0.;
    return true;
}

void lk_params_measurement::measure(){
    if (!tau_fixed && cfg->current_tau_length < tau_min) {
        return;
    }
    assert(!tau_fixed || cfg->current_tau_length == tau_length);
    Eigen::VectorXd x;
    if (!sample(x)) { return; }
    acc.accumulate(x);
    ++n_measured;
    if (x(i_vac) > 0.) { ++n_vacuum; }
    if (x(i_d) < 0.) { ++n_negative; }      // zero outside the vacuum sector unless all_sectors
}

Eigen::VectorXd lk_params_measurement::ratios(const Eigen::VectorXd & x) const {
    Eigen::VectorXd out {Eigen::VectorXd::Zero(120)};
    const double d {x(i_d)};
    out.segment<36>(0) = x.segment<36>(0) / d;                              // F
    if (tau_fixed) {
        out.segment<36>(36) = -out.segment<36>(0) / tau_length;             // K, biased by c / tau
    }
    else {
        const double a {d}, b {x(73)}, e {x(74)};
        const double det {b * b - a * e};
        const Eigen::VectorXd y1 {x.segment<36>(0)}, y2 {x.segment<36>(36)};
        out.segment<36>(36) = (a * y2 - b * y1) / det;                      // K
        out.segment<36>(72) = (-e * y1 + b * y2) / det;                     // c
    }
    out(108) = 0.5 * reduce(out, 36, 0);        // A_P
    out(109) = 0.5 * reduce(out, 36, 1);        // B_P
    out(110) = reduce(out, 36, 2);              // C_P
    out(111) = reduce(out, 72, 0);              // offsets of F_A, F_B, F_C
    out(112) = reduce(out, 72, 1);
    out(113) = reduce(out, 72, 2);
    out(114) = reduce(out, 0, 0);               // F_A = -2 A_P tau + c_A
    out(115) = reduce(out, 0, 1);               // F_B = -2 B_P tau + c_B
    out(116) = reduce(out, 0, 2);               // F_C = -C_P tau + c_C
    out(117) = out(108) + 2. * out(109);
    out(118) = x(i_vac);
    out(119) = all_sectors ? d : d / x(i_vac);  // <s> over all samples, or in the vacuum sector
    return out;
}

lk_params_measurement::result lk_params_measurement::normalised() const {
    const auto jk {jackknifeRatios()};
    const Eigen::VectorXd mean {jk.naive_mean()}, err {jk.stderror()};
    result r;
    for (int i {0}; i < 36; ++i) {
        const auto k {static_cast<std::size_t>(i)};
        r.F[k] = mean(i);         r.F_error[k] = err(i);
        r.K[k] = mean(36 + i);    r.K_error[k] = err(36 + i);
        r.c[k] = mean(72 + i);    r.c_error[k] = err(72 + i);
    }
    r.A = mean(108);  r.A_error = err(108);   r.B = mean(109);  r.B_error = err(109);   r.C = mean(110);  r.C_error = err(110);
    r.cA = mean(111); r.cA_error = err(111);  r.cB = mean(112); r.cB_error = err(112);  r.cC = mean(113); r.cC_error = err(113);
    r.FA = mean(114); r.FA_error = err(114);  r.FB = mean(115); r.FB_error = err(115);  r.FC = mean(116); r.FC_error = err(116);
    r.ApB2 = mean(117);         r.ApB2_error = err(117);
    r.vacuum = mean(118);       r.vacuum_error = err(118);
    r.vacuum_sign = mean(119);  r.vacuum_sign_error = err(119);
    r.regression = !tau_fixed;
    return r;
}

void lk_params_measurement::write(const std::string & path) const {
    const result r {normalised()};
    FILE * f {std::fopen(path.c_str(), "w")};
    if (f == nullptr) { throw std::runtime_error("lk_params_measurement::write: cannot open " + path); }

    const char * names[6] {"xx", "yy", "zz", "xy", "xz", "yz"};
    if (all_sectors) {
        std::fprintf(f, "# LK parameters at p = 0, ALL sectors (matrix-resolved, boundary-electron orbital basis): A + 2B as the trace rule,\n"
                        "# A - B and C multiplied by the Ham-type factors lambda_E/lambda_A, lambda_T/lambda_A (eff_mass_lk_estimator.tex, Sec. 7)\n");
    }
    else {
        std::fprintf(f, "# renormalised LK parameters of the polaron triplet at p = 0 (vacuum sector, matrix-resolved)\n");
    }
    if (tau_fixed) { std::fprintf(f, "# tau_fixed = %.10f   (K = -F/tau, biased by c/tau: use two lengths, see below)\n", tau_length); }
    else { std::fprintf(f, "# tau_min = %.10f   (varying tau_D: K and c from the regression of F over the sampled lengths)\n", tau_min); }
    std::fprintf(f, "# bare A = %.10f   B = %.10f   C = %.10f\n", weight::LKMatrix::A_LK, weight::LKMatrix::B_LK, weight::LKMatrix::C_LK);
    std::fprintf(f, "# n_samples = %llu   n_measured = %llu   n_vacuum = %llu   n_negative (%s) = %llu   batches = %zu x %llu samples\n",
                 static_cast<unsigned long long>(acc.count()), static_cast<unsigned long long>(n_measured),
                 static_cast<unsigned long long>(n_vacuum), all_sectors ? "all" : "vacuum", static_cast<unsigned long long>(n_negative),
                 acc.batches().size(), static_cast<unsigned long long>(acc.batch_count()));
    std::fprintf(f, "# vacuum fraction = %.10e +- %.3e   %s <s> = %.10e +- %.3e\n",
                 r.vacuum, r.vacuum_error, all_sectors ? "all-sector" : "vacuum", r.vacuum_sign, r.vacuum_sign_error);

    // the components that vanish by cubic symmetry: the largest deviation in units of its error
    double worst {0.};
    int worst_ab {0}, worst_ij {0};
    for (int ab {0}; ab < 6; ++ab) {
        for (int ij {0}; ij < 6; ++ij) {
            const auto k {static_cast<std::size_t>(6*ab + ij)};
            if (kind(ab, ij) == -1 && r.F_error[k] > 0. && std::abs(r.F[k]) / r.F_error[k] > worst) {
                worst = std::abs(r.F[k]) / r.F_error[k];  worst_ab = ab;  worst_ij = ij;
            }
        }
    }
    std::fprintf(f, "# symmetry check: the 24 components of F that vanish by cubic symmetry, largest |F|/err = %.2f (ab = %s, ij = %s)\n",
                 worst, names[worst_ab], names[worst_ij]);
    std::fprintf(f, "# reduced F (cubic averages; F_A = -2A_P tau + c_A, F_B = -2B_P tau + c_B, F_C = -C_P tau + c_C):\n");
    std::fprintf(f, "#   F_A = % .15e %.6e   F_B = % .15e %.6e   F_C = % .15e %.6e\n", r.FA, r.FA_error, r.FB, r.FB_error, r.FC, r.FC_error);
    if (r.regression) {
        std::fprintf(f, "# regression offsets: c_A = % .15e %.6e   c_B = % .15e %.6e   c_C = % .15e %.6e\n",
                     r.cA, r.cA_error, r.cB, r.cB_error, r.cC, r.cC_error);
    }
    std::fprintf(f, "# A_P + 2 B_P = %.15e +- %.6e   (cross-check with eff_mass_lk's trace rule)\n", r.ApB2, r.ApB2_error);
    std::fprintf(f, "# components: ab ij kind F err K err%s   (kind: A B C, or 0 = zero by symmetry)\n", r.regression ? " c err" : "");
    for (int ab {0}; ab < 6; ++ab) {
        for (int ij {0}; ij < 6; ++ij) {
            const auto k {static_cast<std::size_t>(6*ab + ij)};
            const int t {kind(ab, ij)};
            std::fprintf(f, "#   %s %s %c % .10e %.3e % .10e %.3e", names[ab], names[ij], t < 0 ? '0' : "ABC"[t],
                         r.F[k], r.F_error[k], r.K[k], r.K_error[k]);
            if (r.regression) { std::fprintf(f, " % .10e %.3e", r.c[k], r.c_error[k]); }
            std::fprintf(f, "\n");
        }
    }
    std::fprintf(f, "# columns: A_P err B_P err C_P err\n");
    std::fprintf(f, "%.15e %.6e %.15e %.6e %.15e %.6e\n", r.A, r.A_error, r.B, r.B_error, r.C, r.C_error);
    std::fclose(f);
}

void simplemc_mpi_collect(const simplemc::mpi::communicator & comm, lk_params_measurement & m){
    simplemc_mpi_collect(comm, m.acc);
    simplemc::mpi::all_reduce_in_place(m.n_measured, MPI_SUM, comm);
    simplemc::mpi::all_reduce_in_place(m.n_vacuum, MPI_SUM, comm);
    simplemc::mpi::all_reduce_in_place(m.n_negative, MPI_SUM, comm);
}

std::vector<std::string> lk_params_measurement::summaryNames(){
    return {"A_P", "B_P", "C_P"};
}

std::vector<double> lk_params_measurement::summary() const {
    try {
        const result r {normalised()};
        return {r.A, r.A_error, r.B, r.B_error, r.C, r.C_error};
    }
    catch (const std::exception &) {
        return std::vector<double>(6, std::numeric_limits<double>::quiet_NaN());
    }
}
