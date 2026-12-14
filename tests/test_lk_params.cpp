// lk_params_measurement, the matrix-resolved estimator of A_P, B_P, C_P at p = 0 (vacuum sector).
//
// 1. Order zero (no phonon line), AlAs and the spherical case: F = -tau K exactly, so at a fixed tau_D K = -F/tau gives
//    A, B, C exactly and the 24 symmetry-zero components vanish; two lengths combined as a varying-tau_D run give the
//    same K through the regression, with offset c = 0.
// 2. Chain samples at p = 0, AlAs (external lines included): samples with external lines are zeros apart from the trace
//    check; vacuum samples carry the indicator and the sign, and the orbital trace sum_i n_ab,ii equals 3 x eff_mass_lk's
//    s w_ab of the same diagram.
// 3. Bookkeeping: the estimates are the ratios of the test's own sums over the samples in full batches.
// 4. all_sectors (lk_params_full): vacuum samples identical to the vacuum estimator's; samples with external lines
//    carry the sign and the same trace identity with eff_mass_lk; bookkeeping as in 3, the sign line over all samples.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>
#include "test_common.hpp"
#include "updates/add_internal_ph.hpp"
#include "updates/rm_internal_ph.hpp"
#include "updates/add_external_ph.hpp"
#include "updates/rm_external_ph.hpp"
#include "updates/swp_ph.hpp"
#include "updates/mv_vertex.hpp"
#include "updates/chg_tau.hpp"
#include "updates/chg_ph_momentum.hpp"
#include "measurements/eff_mass_lk.hpp"
#include "measurements/lk_params.hpp"
#include "measurements/lk_derivatives.hpp"

using lk_derivatives::pairs;

struct Chain {
    test::Diagram d;
    add_int_ph_update addi;  rm_int_ph_update rmi;
    add_ext_ph_update adde;  rm_ext_ph_update rme;
    swp_ph_update swp;       mv_tau_update mv;
    chg_tau_update ch;       chg_ph_momentum chw;
    std::uniform_real_distribution<double> u {0., 1.};
    std::uniform_int_distribution<int> pick {0, 7};

    Chain(unsigned long long seed, std::array<double, 3> p, double tau_max)
        : d(seed, p, 24, 8, tau_max, -1.0, 0.5, 2.),
          addi(&d.cfg, &d.rng), rmi(&d.cfg, &d.rng), adde(&d.cfg, &d.rng), rme(&d.cfg, &d.rng),
          swp(&d.cfg, &d.rng), mv(&d.cfg, &d.rng), ch(&d.cfg, &d.rng), chw(&d.cfg, &d.rng) {}

    void step(){
        const int w {pick(d.rng)};
        double r {-1.};
        switch (w) { case 0: r = addi.attempt(); break; case 1: r = rmi.attempt(); break; case 2: r = adde.attempt(); break;
                     case 3: r = rme.attempt(); break; case 4: r = swp.attempt(); break; case 5: r = mv.attempt(); break;
                     case 6: r = chw.attempt(); break; default: r = ch.attempt(); }
        if (r > 0. && u(d.rng) < r) {
            switch (w) { case 0: addi.accept(); break; case 1: rmi.accept(); break; case 2: adde.accept(); break;
                         case 3: rme.accept(); break; case 4: swp.accept(); break; case 5: mv.accept(); break;
                         case 6: chw.accept(); break; default: ch.accept(); }
        }
    }
};

// the order-0 sample at p = 0 and length tau
static Eigen::VectorXd orderZeroSample(double tau){
    test::Diagram d {1ULL, {0., 0., 0.}, 4, 4, tau};
    d.cfg.current_tau_length = tau;
    d.cfg.diagram_tail->tau = tau;
    d.cfg.diagram_head->tau_next = tau;
    numerical::sanitizeDiagram(&d.cfg);
    const lk_params_measurement M {&d.cfg, 0., true};
    Eigen::VectorXd x;
    M.sample(x);
    return x;
}

static void orderZero(test::Checks & check, const std::array<double, 3> & abc, const char * label){
    test::setLK(abc);
    double worst_fixed {0.}, worst_zero {0.}, worst_reg {0.};
    {
        const double tau {5.};
        test::Diagram d {1ULL, {0., 0., 0.}, 4, 4, tau};
        d.cfg.current_tau_length = tau;             // tau_fixed reads the length at construction
        d.cfg.diagram_tail->tau = tau;
        d.cfg.diagram_head->tau_next = tau;
        numerical::sanitizeDiagram(&d.cfg);
        const lk_params_measurement M {&d.cfg, 0., true};
        const Eigen::VectorXd x {orderZeroSample(tau)};
        const Eigen::VectorXd r {M.ratios(x)};
        worst_fixed = std::max({std::abs(r(108) - abc[0]), std::abs(r(109) - abc[1]), std::abs(r(110) - abc[2])});
        for (int ab {0}; ab < 6; ++ab) {
            const Eigen::Matrix3d K {lk_derivatives::curvature(pairs[ab][0], pairs[ab][1])};
            for (int ij {0}; ij < 6; ++ij) {
                const double k {r(36 + 6*ab + ij)};
                worst_fixed = std::max(worst_fixed, std::abs(k - K(pairs[ij][0], pairs[ij][1])));
                if (lk_params_measurement::kind(ab, ij) == -1) { worst_zero = std::max(worst_zero, std::abs(r(6*ab + ij))); }
            }
        }
    }
    {
        // a varying-tau_D run made of order-0 samples at tau = 3 and 7
        test::Diagram d {1ULL, {0., 0., 0.}, 4, 4, 5.};
        const lk_params_measurement M {&d.cfg, 0., false};
        const Eigen::VectorXd x {0.4 * orderZeroSample(3.) + 0.6 * orderZeroSample(7.)};
        const Eigen::VectorXd r {M.ratios(x)};
        worst_reg = std::max({std::abs(r(108) - abc[0]), std::abs(r(109) - abc[1]), std::abs(r(110) - abc[2])});
        worst_reg = std::max(worst_reg, r.segment<36>(72).cwiseAbs().maxCoeff());          // c = 0
    }
    check(worst_fixed < 1e-12 && worst_zero < 1e-12 && worst_reg < 1e-11,
          "%s, order zero: K = -F/tau is the bare LK matrix (%.1e), symmetry zeros (%.1e), regression over two lengths "
          "gives the same K with c = 0 (%.1e)", label, worst_fixed, worst_zero, worst_reg);
}

static void samples(test::Checks & check){
    test::setLK(test::AlAs);
    const std::array<double, 3> p {0., 0., 0.};
    Chain c {31ULL, p, 8.};
    diagram_cfg * cfg {&c.d.cfg};
    const lk_params_measurement L {cfg, 0., false};
    const eff_mass_lk_measurement E {cfg, p, 0., false};
    double worst_trace {0.};
    long vacuum {0}, external {0}, bad_external {0}, bad_vacuum {0};
    for (long step {0}; step < 100000; ++step) {
        c.step();
        if (step % 10 != 0) { continue; }
        Eigen::VectorXd x, y;
        if (!L.sample(x)) { continue; }
        if (cfg->external_ph_manager->current_length > 0) {
            ++external;
            if (x.cwiseAbs().maxCoeff() != 0.) { ++bad_external; }
            continue;
        }
        ++vacuum;
        E.sample(y);
        const double s {cfg->diagram_head->right_component.trace() < 0. ? -1. : 1.};
        if (x(75) != 1. || x(72) != s || x(73) != s * cfg->current_tau_length) { ++bad_vacuum; }
        for (int ab {0}; ab < 6; ++ab) {
            const double trace {x(6*ab + 0) + x(6*ab + 1) + x(6*ab + 2)};
            worst_trace = std::max(worst_trace, std::abs(trace - 3. * y(9 + ab)) / std::max(1., std::abs(trace)));
        }
    }
    check(bad_external == 0 && bad_vacuum == 0 && worst_trace < 1e-12 && vacuum > 0 && external > 0,
          "chain at p = 0: %ld external-line samples all zero, %ld vacuum samples with indicator and sign; "
          "sum_i n_ab,ii = 3 s w_ab of eff_mass_lk (%.1e)", external, vacuum, worst_trace);
}

// all_sectors (lk_params_full) on the same chain: vacuum samples bitwise equal to the vacuum estimator's (order zero
// included); samples with external lines carry the sign, indicator 0, and sum_i n_ab,ii = 3 s w_ab of eff_mass_lk
static void samplesAllSectors(test::Checks & check){
    test::setLK(test::AlAs);
    const std::array<double, 3> p {0., 0., 0.};
    Chain c {31ULL, p, 8.};
    diagram_cfg * cfg {&c.d.cfg};
    const lk_params_measurement L {cfg, 0., false}, F {cfg, 0., false, 256, nullptr, true};
    const eff_mass_lk_measurement E {cfg, p, 0., false};
    double worst_trace {0.};
    long vacuum {0}, external {0}, bad_vacuum {0}, bad_external {0};
    for (long step {0}; step < 100000; ++step) {
        c.step();
        if (step % 10 != 0) { continue; }
        Eigen::VectorXd x, z, y;
        const bool ok_l {L.sample(x)}, ok_f {F.sample(z)};
        if (ok_l != ok_f) { ++bad_vacuum; continue; }
        if (!ok_f) { continue; }
        if (cfg->external_ph_manager->current_length == 0) {
            ++vacuum;
            if (x != z) { ++bad_vacuum; }
            continue;
        }
        ++external;
        E.sample(y);
        const double s {cfg->diagram_head->right_component.trace() < 0. ? -1. : 1.};
        if (z(75) != 0. || z(72) != s || z(73) != s * cfg->current_tau_length) { ++bad_external; }
        for (int ab {0}; ab < 6; ++ab) {
            const double trace {z(6*ab + 0) + z(6*ab + 1) + z(6*ab + 2)};
            worst_trace = std::max(worst_trace, std::abs(trace - 3. * y(9 + ab)) / std::max(1., std::abs(trace)));
        }
    }
    check(bad_vacuum == 0 && bad_external == 0 && worst_trace < 1e-12 && vacuum > 0 && external > 0,
          "all sectors: %ld vacuum samples equal to lk_params' (%ld mismatches), %ld external-line samples with sign and "
          "indicator 0; sum_i n_ab,ii = 3 s w_ab of eff_mass_lk (%.1e)", vacuum, bad_vacuum, external, worst_trace);
}

static void bookkeeping(test::Checks & check, bool all_sectors){
    test::setLK(test::AlAs);
    Chain c {4243ULL, {0., 0., 0.}, 8.};
    diagram_cfg * cfg {&c.d.cfg};
    lk_params_measurement M {cfg, 0., false, 256, nullptr, all_sectors};
    std::vector<Eigen::VectorXd> xs;
    for (long step {0}; step < 300000; ++step) {
        c.step();
        if (step % 3 != 0) { continue; }
        M.measure();
        Eigen::VectorXd x;
        if (M.sample(x)) { xs.push_back(x); }
    }
    const std::size_t n_used {M.acc.batches().size() * M.acc.batch_count()};
    Eigen::VectorXd sum {Eigen::VectorXd::Zero(lk_params_measurement::n_sample)};
    std::uint64_t vac {0}, neg {0};
    for (std::size_t i {0}; i < xs.size(); ++i) {
        if (i < n_used) { sum += xs[i]; }
        if (xs[i](75) > 0.) { ++vac; }
        if (xs[i](72) < 0.) { ++neg; }
    }
    const Eigen::VectorXd ref {M.ratios(sum / static_cast<double>(n_used))};
    const lk_params_measurement::result r {M.normalised()};
    double dev {std::max({std::abs(r.A - ref(108)), std::abs(r.B - ref(109)), std::abs(r.C - ref(110)),
                          std::abs(r.vacuum - ref(118)), std::abs(r.vacuum_sign - ref(119))})};
    // the sign line: <s> over all samples (all_sectors) or over the vacuum samples
    const double d_mean {sum(72) / static_cast<double>(n_used)}, vac_mean {sum(75) / static_cast<double>(n_used)};
    const double sign_ref {all_sectors ? d_mean : d_mean / vac_mean};
    for (int i {0}; i < 36; ++i) { dev = std::max(dev, std::abs(r.F[static_cast<std::size_t>(i)] - ref(i))); }
    check(dev < 1e-9 * std::max(1., ref.head(36).cwiseAbs().maxCoeff()) && std::abs(ref(119) - sign_ref) < 1e-12
              && M.n_measured == xs.size() && M.n_vacuum == vac && M.n_negative == neg,
          "%s: estimates are the ratios of the test's own sums over %zu samples in full batches (vacuum fraction %.3f): %.1e",
          all_sectors ? "all sectors " : "vacuum only", n_used, r.vacuum, dev);
}

// eff_mass_lk and lk_params sharing one product_cache, as in main: samples bitwise equal to the uncached estimators at
// every step (rejections included, so stale values would show), and one derivative walk per accepted configuration
static void sharedCache(test::Checks & check){
    test::setLK(test::AlAs);
    const std::array<double, 3> p {0., 0., 0.};
    Chain c {777ULL, p, 8.};
    diagram_cfg * cfg {&c.d.cfg};
    const auto cache {std::make_shared<lk_derivatives::product_cache>()};
    const eff_mass_lk_measurement E_shared {cfg, p, 0., false, 256, cache}, E_own {cfg, p, 0., false};
    const lk_params_measurement L_shared {cfg, 0., false, 256, cache}, L_own {cfg, 0., false};
    long mismatches {0}, calls {0}, expected_walks {0};
    std::uint64_t last_generation {0};
    bool first {true};
    for (long step {0}; step < 20000; ++step) {
        c.step();
        Eigen::VectorXd a, b, x, y;
        const bool ok_e {E_shared.sample(a)}, ok_e0 {E_own.sample(b)};
        if (first || cfg->generation != last_generation) { ++expected_walks; }
        first = false;
        last_generation = cfg->generation;
        ++calls;
        const bool vacuum {cfg->external_ph_manager->current_length == 0};
        const bool ok_l {L_shared.sample(x)}, ok_l0 {L_own.sample(y)};
        if (vacuum) { ++calls; }
        if (ok_e != ok_e0 || ok_l != ok_l0 || (ok_e && a != b) || (ok_l && x != y)) { ++mismatches; }
    }
    check(mismatches == 0 && cache->n_computed == static_cast<std::uint64_t>(expected_walks)
          && cache->n_computed + cache->n_hits == static_cast<std::uint64_t>(calls),
          "shared product_cache: samples bitwise equal to the uncached walk at every step (%ld mismatches); "
          "%llu walks for %ld calls (%llu hits)", mismatches, static_cast<unsigned long long>(cache->n_computed), calls,
          static_cast<unsigned long long>(cache->n_hits));
}

int main(){
    test::Checks check {"lk_params"};
    orderZero(check, test::AlAs, "AlAs                 ");
    orderZero(check, {test::AlAs[0], test::AlAs[1], test::AlAs[0] - test::AlAs[1]}, "C = A - B (spherical)");
    samples(check);
    samplesAllSectors(check);
    bookkeeping(check, false);
    bookkeeping(check, true);
    sharedCache(check);
    return check.exit_code();
}
