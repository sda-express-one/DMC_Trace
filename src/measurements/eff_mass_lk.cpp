#include "measurements/eff_mass_lk.hpp"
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
#include <Eigen/Eigenvalues>
#include "comp_method/weight_computation.hpp"
#include "measurements/lk_derivatives.hpp"

namespace {
    using lk_derivatives::pairs;
    constexpr int n_sample {24};
    constexpr int i_sign {21};

    Eigen::Matrix3d fromPairs(const Eigen::VectorXd & v, int offset){
        Eigen::Matrix3d m;
        for (int c {0}; c < 6; ++c) { m(pairs[c][0], pairs[c][1]) = m(pairs[c][1], pairs[c][0]) = v(offset + c); }
        return m;
    }
}

eff_mass_lk_measurement::eff_mass_lk_measurement(diagram_cfg * cfg, std::array<double, 3> p, double tau_min,
                                                 bool tau_fixed, std::size_t n_batches,
                                                 std::shared_ptr<lk_derivatives::product_cache> cache)
    : cfg(cfg),
      p(p),
      tau_min(tau_fixed ? -1. : tau_min),
      tau_fixed(tau_fixed),
      tau_length(tau_fixed ? cfg->current_tau_length : -1.),
      cache(std::move(cache)),
      acc(n_sample, n_batches)
{
    assert(cfg != nullptr);
}

bool eff_mass_lk_measurement::sample(Eigen::VectorXd & out) const {
    lk_derivatives::product own;
    const lk_derivatives::product & r {cache ? cache->get(*cfg) : (own = lk_derivatives::productDerivatives(*cfg))};
    const double trace {r.P.trace()};
    if (!std::isfinite(trace) || trace == 0.) { return false; }
    const double abs_trace {std::abs(trace)};
    const double s {trace < 0. ? -1. : 1.};
    const double tau {cfg->current_tau_length};

    out.resize(n_sample);
    for (int a {0}; a < 3; ++a) { out(a) = r.Pa[a].trace() / abs_trace / tau; }
    for (int c {0}; c < 6; ++c) {
        const double sw {r.Pab[c].trace() / abs_trace};
        out(3 + c) = sw / tau;
        out(9 + c) = sw;
        out(15 + c) = tau * sw;
    }
    out(i_sign) = s;
    out(22) = s * tau;
    out(23) = s * tau * tau;
    return true;
}

void eff_mass_lk_measurement::measure(){
    if (!tau_fixed && cfg->current_tau_length < tau_min) {
        return;
    }
    assert(!tau_fixed || cfg->current_tau_length == tau_length);
    Eigen::VectorXd x;
    if (!sample(x)) { return; }                     // a zero trace has probability zero
    acc.accumulate(x);
    ++n_measured;
    if (x(i_sign) < 0.) { ++n_negative; }
}

Eigen::VectorXd eff_mass_lk_measurement::ratios(const Eigen::VectorXd & x) const {
    const double sign {x(i_sign)};
    const Eigen::Vector3d wa_tau {x.segment<3>(0) / sign};                  // <w_a / tau>
    const double subtract {tau_fixed ? tau_length : 0.};
    Eigen::Matrix3d inv_mass {-fromPairs(x, 3) / sign};
    inv_mass += subtract * wa_tau * wa_tau.transpose();
    const double iso {inv_mass.trace() / 3.};
    const Eigen::Vector3d eig {Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(inv_mass, Eigen::EigenvaluesOnly).eigenvalues()};

    // regression of <w_ab>(tau) = c - tau M: only with varying tau_D (else the moment matrix is singular)
    Eigen::Matrix3d M {Eigen::Matrix3d::Zero()}, c {Eigen::Matrix3d::Zero()};
    if (!tau_fixed) {
        const double a {x(i_sign)}, b {x(22)}, e {x(23)};
        const double det {b * b - a * e};
        const Eigen::Matrix3d y1 {fromPairs(x, 9)}, y2 {fromPairs(x, 15)};
        M = (a * y2 - b * y1) / det;
        c = (-e * y1 + b * y2) / det;
    }

    Eigen::VectorXd out(9 + 2 + 3 + 3 + 9 + 9 + 1);
    for (int i {0}; i < 3; ++i) {
        for (int j {0}; j < 3; ++j) {
            out(3*i + j) = inv_mass(i, j);
            out(17 + 3*i + j) = M(i, j);
            out(26 + 3*i + j) = c(i, j);
        }
    }
    out(9) = iso;
    out(10) = 1.5 * iso;
    out.segment<3>(11) = -wa_tau;
    out.segment<3>(14) = eig;
    out(35) = 0.5 * M.trace();                       // (3/2) tr(M) / 3
    return out;
}

eff_mass_lk_measurement::result eff_mass_lk_measurement::normalised() const {
    const auto jk {jackknifeRatios()};
    const Eigen::VectorXd mean {jk.naive_mean()}, err {jk.stderror()};
    result r;
    for (int i {0}; i < 3; ++i) {
        for (int j {0}; j < 3; ++j) {
            r.inv_mass(i, j) = mean(3*i + j);              r.inv_mass_error(i, j) = err(3*i + j);
            r.reg_inv_mass(i, j) = mean(17 + 3*i + j);     r.reg_inv_mass_error(i, j) = err(17 + 3*i + j);
            r.reg_offset(i, j) = mean(26 + 3*i + j);       r.reg_offset_error(i, j) = err(26 + 3*i + j);
        }
        r.velocity(i) = mean(11 + i);       r.velocity_error(i) = err(11 + i);
        r.eigenvalues(i) = mean(14 + i);    r.eigenvalues_error(i) = err(14 + i);
    }
    r.inv_mass_iso = mean(9);   r.inv_mass_iso_error = err(9);
    r.ApB2 = mean(10);          r.ApB2_error = err(10);
    r.regression = !tau_fixed;
    r.reg_ApB2 = mean(35);      r.reg_ApB2_error = err(35);
    return r;
}

void eff_mass_lk_measurement::write(const std::string & path) const {
    const result r {normalised()};
    FILE * f {std::fopen(path.c_str(), "w")};
    if (f == nullptr) { throw std::runtime_error("eff_mass_lk_measurement::write: cannot open " + path); }

    std::fprintf(f, "# polaron velocity and inverse-mass tensor d^2E/dp_a dp_b, full LK model (trace estimator)\n");
    std::fprintf(f, "# p = %.10f %.10f %.10f   ", p[0], p[1], p[2]);
    if (tau_fixed) { std::fprintf(f, "tau_fixed = %.10f\n", tau_length); }
    else { std::fprintf(f, "tau_min = %.10f (varying tau_D: no <w_a><w_b> term, valid at p = 0 only)\n", tau_min); }
    std::fprintf(f, "# A = %.10f   B = %.10f   C = %.10f   (bare: 2A, 2B along (100); trace rule (2/3)(A + 2B) = %.10f)\n",
                 weight::LKMatrix::A_LK, weight::LKMatrix::B_LK, weight::LKMatrix::C_LK,
                 2. / 3. * (weight::LKMatrix::A_LK + 2. * weight::LKMatrix::B_LK));
    std::fprintf(f, "# n_samples = %llu   n_measured = %llu   n_negative = %llu   batches = %zu x %llu samples\n",
                 static_cast<unsigned long long>(acc.count()), static_cast<unsigned long long>(n_measured),
                 static_cast<unsigned long long>(n_negative), acc.batches().size(),
                 static_cast<unsigned long long>(acc.batch_count()));

    const auto matrix {[f](const char * name, const Eigen::Matrix3d & v, const Eigen::Matrix3d & e){
        std::fprintf(f, "# %s (rows: value err value err value err)\n", name);
        for (int a {0}; a < 3; ++a) {
            std::fprintf(f, "#   % .15e %.6e   % .15e %.6e   % .15e %.6e\n",
                         v(a, 0), e(a, 0), v(a, 1), e(a, 1), v(a, 2), e(a, 2));
        }
    }};
    const auto vector {[f](const char * name, const Eigen::Vector3d & v, const Eigen::Vector3d & e){
        std::fprintf(f, "# %s\n#   % .15e %.6e   % .15e %.6e   % .15e %.6e\n", name, v(0), e(0), v(1), e(1), v(2), e(2));
    }};
    matrix("inverse-mass tensor d^2E/dp_a dp_b", r.inv_mass, r.inv_mass_error);
    vector("its eigenvalues, ascending (value err)", r.eigenvalues, r.eigenvalues_error);
    vector("group velocity v (value err, x y z)", r.velocity, r.velocity_error);
    if (r.regression) {
        std::fprintf(f, "# regression <w_ab>(tau) = c_ab - tau M_ab over the sampled lengths (removes the O(1/tau) offset)\n");
        matrix("M (slope)", r.reg_inv_mass, r.reg_inv_mass_error);
        matrix("c (offset)", r.reg_offset, r.reg_offset_error);
        std::fprintf(f, "# regression A_P + 2 B_P = (3/2) tr(M)/3 = %.15Le +- %.6Le\n", r.reg_ApB2, r.reg_ApB2_error);
    }
    std::fprintf(f, "# columns: tr(1/m*)/3 err A_P+2B_P err   (A_P + 2B_P = (3/2) tr(1/m*)/3, the trace rule at p = 0)\n");
    std::fprintf(f, "%.15Le %.6Le %.15Le %.6Le\n", r.inv_mass_iso, r.inv_mass_iso_error, r.ApB2, r.ApB2_error);
    std::fclose(f);
}

void simplemc_mpi_collect(const simplemc::mpi::communicator & comm, eff_mass_lk_measurement & m){
    simplemc_mpi_collect(comm, m.acc);
    simplemc::mpi::all_reduce_in_place(m.n_measured, MPI_SUM, comm);
    simplemc::mpi::all_reduce_in_place(m.n_negative, MPI_SUM, comm);
}

std::vector<std::string> eff_mass_lk_measurement::summaryNames(){
    return {"inv_mass_iso", "ApB2"};
}

std::vector<double> eff_mass_lk_measurement::summary() const {
    try {
        const result r {normalised()};
        return {static_cast<double>(r.inv_mass_iso), static_cast<double>(r.inv_mass_iso_error),
                static_cast<double>(r.ApB2), static_cast<double>(r.ApB2_error)};
    }
    catch (const std::exception &) {
        return std::vector<double>(4, std::numeric_limits<double>::quiet_NaN());
    }
}
