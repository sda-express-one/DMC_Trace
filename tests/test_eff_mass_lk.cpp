// eff_mass_lk_measurement, the trace estimator of the inverse-mass tensor for any A, B, C.
//
// 1. Reduction (per sample, chain diagrams with external lines): at A = B, C = 0, w_a = -Y_a/m and
//    w_ab = Y_a Y_b/m^2 - delta_ab tau/m (eff_mass); at C = 0, A != B, w_a = sum_i f_i (-2 c_ia Y_a) and
//    w_ab = sum_i f_i [(2 c_ia Y_a)(2 c_ib Y_b) - 2 c_ia delta_ab tau], f_i the orbital fractions of the diagram and
//    c_ia = A (a = i) or B (eff_mass_uniaxial's factorisation).
// 2. Order zero (no phonon line), AlAs: at p = 0 the tensor is (2/3)(A + 2B) delta and A_P + 2B_P = A + 2B exactly; at a
//    generic p and long tau_D it is the Hessian of the lowest band (finite differences of the bare spectrum).
// 3. Bookkeeping, AlAs: the estimates are the ratios of the test's own sums of sample() over the samples in full
//    batches, with varying tau_D and at a fixed tau_D.
// 4. The regression: synthetic moments with a known slope and offset are recovered.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <Eigen/Eigenvalues>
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
#include "measurements/lk_derivatives.hpp"
#include "measurements/measurement_utils.hpp"

using lk_derivatives::pairs;

// A chain with every update; with fixed_tau the length-changing chg_tau is left out.
struct Chain {
    test::Diagram d;
    add_int_ph_update addi;  rm_int_ph_update rmi;
    add_ext_ph_update adde;  rm_ext_ph_update rme;
    swp_ph_update swp;       mv_tau_update mv;
    chg_tau_update ch;       chg_ph_momentum chw;
    std::uniform_real_distribution<double> u {0., 1.};
    std::uniform_int_distribution<int> pick;

    Chain(unsigned long long seed, std::array<double, 3> p, double tau_max, bool fixed_tau = false, double length = 1.)
        : d(seed, p, 24, 8, tau_max, -1.0, 0.5, 2.),
          addi(&d.cfg, &d.rng), rmi(&d.cfg, &d.rng), adde(&d.cfg, &d.rng), rme(&d.cfg, &d.rng),
          swp(&d.cfg, &d.rng), mv(&d.cfg, &d.rng), ch(&d.cfg, &d.rng), chw(&d.cfg, &d.rng),
          pick(0, fixed_tau ? 6 : 7)
    {
        if (length != d.cfg.current_tau_length) {
            d.cfg.current_tau_length = length;
            d.cfg.diagram_tail->tau = length;
            d.cfg.diagram_head->tau_next = length;
            numerical::sanitizeDiagram(&d.cfg);
        }
    }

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

static Eigen::Matrix3d fromPairs(const Eigen::VectorXd & v, int offset){
    Eigen::Matrix3d m;
    for (int c {0}; c < 6; ++c) { m(pairs[c][0], pairs[c][1]) = m(pairs[c][1], pairs[c][0]) = v(offset + c); }
    return m;
}

static void reduction(test::Checks & check, const std::array<double, 3> & abc, const char * label){
    test::setLK(abc);
    const double A {abc[0]}, B {abc[1]};
    const std::array<double, 3> p {0.11, -0.07, 0.05};
    Chain c {2025ULL, p, 10.};
    diagram_cfg * cfg {&c.d.cfg};
    const eff_mass_lk_measurement M {cfg, p, 0.};
    double worst {0.};
    long checked {0}, with_external {0};
    for (long step {0}; step < 100000; ++step) {
        c.step();
        if (step % 20 != 0) { continue; }
        Eigen::VectorXd x;
        if (!M.sample(x)) { continue; }
        const double s {x(21)}, tau {cfg->current_tau_length};
        const Eigen::Vector3d Y {measurement::pathMomentum(*cfg)};
        // orbital fractions f_i = (U P U^T)_ii / tr P (diagonal in the orbital basis at C = 0)
        const Eigen::Matrix3d & U {cfg->diagram_head->baseWF};
        const Eigen::Matrix3d & P {cfg->diagram_head->right_component};
        const Eigen::Matrix3d O {U * P * U.transpose()};
        Eigen::Vector3d wa {Eigen::Vector3d::Zero()};
        Eigen::Matrix3d wab {Eigen::Matrix3d::Zero()};
        for (int i {0}; i < 3; ++i) {
            const double f {O(i, i) / P.trace()};
            Eigen::Vector3d g;
            for (int a {0}; a < 3; ++a) { g(a) = 2. * (a == i ? A : B) * Y(a); }
            wa -= f * g;
            wab += f * (g * g.transpose());
            for (int a {0}; a < 3; ++a) { wab(a, a) -= f * 2. * (a == i ? A : B) * tau; }
        }
        const double scale {std::max(1., wab.cwiseAbs().maxCoeff())};
        worst = std::max(worst, (x.segment<3>(0) * tau / s - wa).cwiseAbs().maxCoeff() / std::max(1., wa.cwiseAbs().maxCoeff()));
        worst = std::max(worst, (fromPairs(x, 3) * tau / s - wab).cwiseAbs().maxCoeff() / scale);
        worst = std::max(worst, (fromPairs(x, 9) / s - wab).cwiseAbs().maxCoeff() / scale);
        ++checked;
        if (cfg->external_ph_manager->current_length > 0) { ++with_external; }
    }
    check(worst < 1e-10 && with_external > 0, "%s: per-sample w_a, w_ab equal the C = 0 factorisation in Y (worst %.1e, %ld diagrams, %ld with external lines)",
          label, worst, checked, with_external);
}

static void orderZero(test::Checks & check){
    test::setLK(test::AlAs);
    const double A {test::AlAs[0]}, B {test::AlAs[1]};
    {
        test::Diagram d {1ULL, {0., 0., 0.}, 4, 4, 5.};
        const eff_mass_lk_measurement M {&d.cfg, {0., 0., 0.}, 0., true};
        Eigen::VectorXd x;
        M.sample(x);
        const Eigen::VectorXd r {M.ratios(x)};
        const double dev {std::max((Eigen::Map<const Eigen::Matrix3d>(r.data()) - 2./3. * (A + 2.*B) * Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff(),
                                   std::abs(r(10) - (A + 2.*B)))};
        check(dev < 1e-12, "order zero, p = 0: tensor (2/3)(A + 2B) delta and A_P + 2B_P = A + 2B exactly (%.1e)", dev);
    }
    {
        // generic p: a single diagram's -d^2 ln tr e^{-tau H(p + d)} / tau, i.e. the Hessian of
        // g(d) = -ln sum_n e^{-tau eps_n(p + d)} / tau (the lowest band's Hessian as tau -> infinity)
        const std::array<double, 3> p {0.31, 0.12, 0.05};
        const double tau {20.};
        test::Diagram d {1ULL, p, 4, 4, tau};
        d.cfg.current_tau_length = tau;
        d.cfg.diagram_tail->tau = tau;
        d.cfg.diagram_head->tau_next = tau;
        numerical::sanitizeDiagram(&d.cfg);
        const eff_mass_lk_measurement M {&d.cfg, p, 0., true};
        Eigen::VectorXd x;
        M.sample(x);
        const Eigen::VectorXd r {M.ratios(x)};
        const auto e0 {[&](const Eigen::Vector3d & dp){
            const std::array<double, 3> k {p[0] + dp(0), p[1] + dp(1), p[2] + dp(2)};
            const Eigen::Vector3d e {Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(lk_derivatives::hamiltonian(k)).eigenvalues()};
            double z {0.};
            for (int n {0}; n < 3; ++n) { z += std::exp(-tau * (e(n) - e(0))); }
            return e(0) - std::log(z) / tau;
        }};
        const double h {1e-4};
        Eigen::Matrix3d hess;
        Eigen::Vector3d grad;
        for (int a {0}; a < 3; ++a) {
            const Eigen::Vector3d ea {h * Eigen::Vector3d::Unit(a)};
            grad(a) = (e0(ea) - e0(-ea)) / (2.*h);
            for (int b {0}; b < 3; ++b) {
                const Eigen::Vector3d eb {h * Eigen::Vector3d::Unit(b)};
                hess(a, b) = (e0(ea + eb) - e0(ea - eb) - e0(eb - ea) + e0(-ea - eb)) / (4.*h*h);
            }
        }
        const double dev_m {(Eigen::Map<const Eigen::Matrix3d>(r.data()) - hess).cwiseAbs().maxCoeff()};
        const double dev_v {(r.segment<3>(11) - grad).cwiseAbs().maxCoeff()};
        check(dev_m < 1e-5 && dev_v < 1e-7, "order zero, generic p, tau_D = 20: velocity and tensor are the gradient and "
              "Hessian of -ln tr e^{-tau H(p)} / tau (%.1e, %.1e)", dev_v, dev_m);
    }
}

static void bookkeeping(test::Checks & check, bool fixed){
    test::setLK(test::AlAs);
    const std::array<double, 3> p {fixed ? 0.08 : 0., fixed ? -0.03 : 0., fixed ? 0.05 : 0.};
    const double length {fixed ? 4. : 1.};
    Chain c {4242ULL, p, 8., fixed, length};
    diagram_cfg * cfg {&c.d.cfg};
    eff_mass_lk_measurement M {cfg, p, 0., fixed};
    std::vector<Eigen::VectorXd> samples;
    for (long step {0}; step < 300000; ++step) {
        c.step();
        if (step % 3 != 0) { continue; }
        M.measure();
        Eigen::VectorXd x;
        if (M.sample(x)) { samples.push_back(x); }
    }
    const std::size_t n_used {M.acc.batches().size() * M.acc.batch_count()};
    Eigen::VectorXd sum {Eigen::VectorXd::Zero(24)};
    for (std::size_t i {0}; i < n_used; ++i) { sum += samples[i]; }
    const Eigen::VectorXd ref {M.ratios(sum / static_cast<double>(n_used))};
    const eff_mass_lk_measurement::result r {M.normalised()};
    double dev {(r.inv_mass - Eigen::Map<const Eigen::Matrix3d>(ref.data())).cwiseAbs().maxCoeff()};
    dev = std::max(dev, (r.velocity - ref.segment<3>(11)).cwiseAbs().maxCoeff());
    dev = std::max(dev, std::abs(static_cast<double>(r.ApB2) - ref(10)));
    if (!fixed) { dev = std::max(dev, std::abs(static_cast<double>(r.reg_ApB2) - ref(35))); }
    check(dev < 1e-9 * std::max(1., std::abs(ref(10))) && M.n_measured == samples.size(),
          "%s: estimates are the ratios of the test's own sums over %zu samples in full batches (%llu negative): %.1e",
          fixed ? "fixed tau_D = 4, p != 0" : "varying tau_D, p = 0  ", n_used, static_cast<unsigned long long>(M.n_negative), dev);
}

static void regression(test::Checks & check){
    test::setLK(test::AlAs);
    test::Diagram d {1ULL, {0., 0., 0.}, 4, 4, 5.};
    const eff_mass_lk_measurement M {&d.cfg, {0., 0., 0.}, 0., false};
    // <w_ab>(tau) = c_ab - tau M_ab, sampled at tau = 2 (weight 0.3) and 7 (weight 0.7), average sign 0.6
    Eigen::Matrix3d Mt, ct;
    Mt << 3.1, 0.2, -0.4,  0.2, 2.7, 0.15,  -0.4, 0.15, 3.3;
    ct << 0.9, -0.1, 0.05,  -0.1, 1.2, 0.3,  0.05, 0.3, 0.7;
    Eigen::VectorXd x {Eigen::VectorXd::Zero(24)};
    for (const auto & [tau, w] : {std::pair{2., 0.3}, std::pair{7., 0.7}}) {
        const double s {0.6 * w};
        const Eigen::Matrix3d wab {ct - tau * Mt};
        for (int c {0}; c < 6; ++c) {
            const double v {wab(pairs[c][0], pairs[c][1])};
            x(3 + c) += s * v / tau;  x(9 + c) += s * v;  x(15 + c) += s * tau * v;
        }
        x(21) += s;  x(22) += s * tau;  x(23) += s * tau * tau;
    }
    const Eigen::VectorXd r {M.ratios(x)};
    const double dev {std::max((Eigen::Map<const Eigen::Matrix3d>(r.data() + 17) - Mt).cwiseAbs().maxCoeff(),
                               (Eigen::Map<const Eigen::Matrix3d>(r.data() + 26) - ct).cwiseAbs().maxCoeff())};
    check(dev < 1e-12, "regression over tau recovers a known slope and offset: %.1e", dev);
}

int main(){
    test::Checks check {"eff_mass_lk"};
    reduction(check, {1., 1., 0.}, "A = B, C = 0  ");
    reduction(check, {test::AlAs[0], test::AlAs[1], 0.}, "C = 0, A != B ");
    orderZero(check);
    bookkeeping(check, false);
    bookkeeping(check, true);
    regression(check);
    return check.exit_code();
}
