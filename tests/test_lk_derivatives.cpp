// lk_derivatives: the momentum derivatives of a diagram's electronic product (latex_notes/eff_mass_lk_estimator.tex).
//
// 1. phi1, phi2 against a long-double quadrature of their integral representations, for separated, close, equal and
//    large arguments, and continuity of phi2 across the switch to its Taylor series.
// 2. hamiltonian(k) against the cached diagonalisation (eigenvalues |k|^2 lambda_n); velocity and curvature against
//    finite differences of hamiltonian.
// 3. One segment: E, D_a, D_ab against central finite differences of e^{-dtau (H(k + d) - eps_min(k))}, at generic,
//    (100), (111), nearly degenerate and zero momenta, for AlAs and for the spherical case C = A - B.
// 4. A whole diagram from a chain with every update (external lines included), AlAs at a generic p: tr P equals the
//    cached trace, and tr P_a / tr P, tr P_ab / tr P equal finite differences of ln |tr P| rebuilt from scratch with every
//    segment's momentum shifted.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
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
#include "measurements/lk_derivatives.hpp"

using namespace lk_derivatives;

// Simpson on [0, 1] in long double
static long double simpson(const std::function<long double(long double)> & f, int n = 40000){
    const long double h {1.L / n};
    long double s {f(0.L) + f(1.L)};
    for (int i {1}; i < n; ++i) { s += (i % 2 ? 4.L : 2.L) * f(i * h); }
    return s * h / 3.L;
}

static long double phi1_ref(long double x, long double y){
    return simpson([&](long double s){ return std::exp(-s * x - (1.L - s) * y); });
}

// phi2 = int_0^1 ds2 e^{-s2 y - (1 - s2) z} int_0^{s2} ds1 e^{-s1 (x - y)}, the inner integral s2 g(s2 (x - y)),
// g(t) = (1 - e^{-t}) / t
static long double phi2_ref(long double x, long double y, long double z){
    return simpson([&](long double s2){
        const long double t {s2 * (x - y)};
        const long double g {std::abs(t) < 1e-12L ? 1.L : -std::expm1(-t) / t};
        return std::exp(-s2 * y - (1.L - s2) * z) * s2 * g;
    });
}

static void phis(test::Checks & check){
    const double pairs1[][2] {{0., 0.}, {1., 1.}, {0., 1e-12}, {0., 1e-6}, {0.3, 0.7}, {0., 30.}, {12., 12.5}, {40., 0.}};
    double worst1 {0.};
    for (const auto & a : pairs1) {
        const long double ref {phi1_ref(a[0], a[1])};
        worst1 = std::max(worst1, static_cast<double>(std::abs((phi1(a[0], a[1]) - ref) / ref)));
        worst1 = std::max(worst1, static_cast<double>(std::abs((phi1(a[1], a[0]) - ref) / ref)));
    }
    const double triples[][3] {{0., 0., 0.}, {1., 1., 1.}, {0., 1e-9, 2.}, {0., 0.05, 0.09}, {0., 0.0999, 0.1001},
                               {3., 3.00001, 3.2}, {0., 5., 30.}, {10., 10., 10.}, {0., 0., 40.}, {0.5, 0.5, 0.6},
                               {2., 0., 1.}, {0.02, 0., 0.01}, {7., 7.03, 6.98}, {0., 25., 25.}};
    double worst2 {0.};
    for (const auto & t : triples) {
        const long double ref {phi2_ref(t[0], t[1], t[2])};
        // every permutation: phi2 is symmetric
        const double perm[6] {phi2(t[0], t[1], t[2]), phi2(t[0], t[2], t[1]), phi2(t[1], t[0], t[2]),
                              phi2(t[1], t[2], t[0]), phi2(t[2], t[0], t[1]), phi2(t[2], t[1], t[0])};
        for (const double v : perm) { worst2 = std::max(worst2, static_cast<double>(std::abs((v - ref) / ref))); }
    }
    check(worst1 < 1e-12, "phi1 against quadrature, both orders: worst relative error %.1e", worst1);
    check(worst2 < 1e-11, "phi2 against quadrature, every permutation: worst relative error %.1e", worst2);

    // across the switch to the Taylor series (spread 0.1)
    const double below {phi2(0.3, 0.35, 0.3 + 0.1 - 1e-12)}, above {phi2(0.3, 0.35, 0.3 + 0.1 + 1e-12)};
    check(std::abs(below - above) / above < 1e-12, "phi2 continuous across the Taylor threshold: %.1e",
          std::abs(below - above) / above);
}

static void hamiltonianTerms(test::Checks & check){
    test::setLK(test::AlAs);
    const std::array<std::array<double, 3>, 4> ks {{{0.31, -0.22, 0.45}, {0.4, 0., 0.}, {0.3, 0.3, 0.3}, {-0.1, 0.25, 0.}}};
    double worst_eig {0.}, worst_v {0.}, worst_k {0.};
    const double h {1e-4};
    for (const auto & k : ks) {
        const Eigen::Matrix<double, 4, 3> eig {weight::LKMatrix::diagonalizeLKHamiltonian(k)};
        const double k2 {k[0]*k[0] + k[1]*k[1] + k[2]*k[2]};
        Eigen::Vector3d ev {Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(hamiltonian(k)).eigenvalues()};
        Eigen::Vector3d cached {k2 * eig.row(0).transpose()};
        std::sort(cached.data(), cached.data() + 3);
        worst_eig = std::max(worst_eig, (ev - cached).cwiseAbs().maxCoeff());
        for (int a {0}; a < 3; ++a) {
            std::array<double, 3> kp {k}, km {k};
            kp[a] += h;  km[a] -= h;
            worst_v = std::max(worst_v, ((hamiltonian(kp) - hamiltonian(km)) / (2.*h) - velocity(k, a)).cwiseAbs().maxCoeff());
            for (int b {0}; b < 3; ++b) {
                std::array<double, 3> kpp {kp}, kpm {kp}, kmp {km}, kmm {km};
                kpp[b] += h;  kpm[b] -= h;  kmp[b] += h;  kmm[b] -= h;
                const Eigen::Matrix3d fd {(hamiltonian(kpp) - hamiltonian(kpm) - hamiltonian(kmp) + hamiltonian(kmm)) / (4.*h*h)};
                worst_k = std::max(worst_k, (fd - curvature(a, b)).cwiseAbs().maxCoeff());
            }
        }
    }
    check(worst_eig < 1e-12, "hamiltonian(k) has the cached spectrum |k|^2 lambda_n: %.1e", worst_eig);
    check(worst_v < 1e-8 && worst_k < 1e-5, "velocity, curvature against finite differences: %.1e, %.1e", worst_v, worst_k);
}

// e^{-dtau (H(k + d) - eps_min(k))}
static Eigen::Matrix3d expShifted(const std::array<double, 3> & k, const Eigen::Vector3d & d, double dtau, double e_min){
    const std::array<double, 3> kd {k[0] + d(0), k[1] + d(1), k[2] + d(2)};
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es {hamiltonian(kd)};
    Eigen::Vector3d a;
    for (int n {0}; n < 3; ++n) { a(n) = std::exp(-dtau * (es.eigenvalues()(n) - e_min)); }
    return es.eigenvectors() * a.asDiagonal() * es.eigenvectors().transpose();
}

static void segments(test::Checks & check, const std::array<double, 3> & abc, const char * label){
    test::setLK(abc);
    const std::array<std::array<double, 3>, 6> ks {{{0.31, -0.22, 0.45}, {0.4, 0., 0.}, {0.3, 0.3, 0.3},
                                                     {0.4, 1e-7, 0.}, {0., 0., 0.}, {-0.12, 0.05, 0.2}}};
    double worst0 {0.}, worst1 {0.}, worst2 {0.};
    for (const double dtau : {0.7, 4.}) {
        for (const auto & k : ks) {
            const Eigen::Matrix<double, 4, 3> eig {weight::LKMatrix::diagonalizeLKHamiltonian(k)};
            const Eigen::Matrix3d U {eig.block<3,3>(1,0)};
            const double k2 {k[0]*k[0] + k[1]*k[1] + k[2]*k[2]};
            const std::array<double, 3> e {k2 * eig(0,0), k2 * eig(0,1), k2 * eig(0,2)};
            const double e_min {std::min({e[0], e[1], e[2]})};
            const segment s {segmentDerivatives(k, U, e, dtau)};
            const auto E {[&](const Eigen::Vector3d & d){ return expShifted(k, d, dtau, e_min); }};
            const double scale {std::max(1., s.E.cwiseAbs().maxCoeff())};
            worst0 = std::max(worst0, (s.E - E(Eigen::Vector3d::Zero())).cwiseAbs().maxCoeff() / scale);
            const double h1 {1e-5}, h2 {5e-4};
            for (int a {0}; a < 3; ++a) {
                const Eigen::Vector3d ea {Eigen::Vector3d::Unit(a)};
                const Eigen::Matrix3d fd {(E(h1 * ea) - E(-h1 * ea)) / (2.*h1)};
                worst1 = std::max(worst1, (fd - s.Da[a]).cwiseAbs().maxCoeff() / std::max(1., fd.cwiseAbs().maxCoeff()));
            }
            for (int c {0}; c < 6; ++c) {
                const Eigen::Vector3d ea {h2 * Eigen::Vector3d::Unit(pairs[c][0])}, eb {h2 * Eigen::Vector3d::Unit(pairs[c][1])};
                const Eigen::Matrix3d fd {(E(ea + eb) - E(ea - eb) - E(eb - ea) + E(-ea - eb)) / (4.*h2*h2)};
                worst2 = std::max(worst2, (fd - s.Dab[c]).cwiseAbs().maxCoeff() / std::max(1., fd.cwiseAbs().maxCoeff()));
            }
        }
    }
    // D_ab: central differences of step 5e-4, truncation O(h^2) (checked: it falls 16x when h is halved twice)
    check(worst0 < 1e-12 && worst1 < 1e-7 && worst2 < 1e-4,
          "%s: segment E, D_a, D_ab against finite differences (generic, (100), (111), near-degenerate, k = 0): %.1e, %.1e, %.1e",
          label, worst0, worst1, worst2);
}

struct Chain {
    test::Diagram d;
    add_int_ph_update addi;  rm_int_ph_update rmi;
    add_ext_ph_update adde;  rm_ext_ph_update rme;
    swp_ph_update swp;       mv_tau_update mv;
    chg_tau_update ch;       chg_ph_momentum chw;
    std::uniform_real_distribution<double> u {0., 1.};
    std::uniform_int_distribution<int> pick {0, 7};

    Chain(unsigned long long seed, std::array<double, 3> p)
        : d(seed, p, 24, 8, 6., -1.0, 0.5, 2.),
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

// ln |tr P| with every segment's momentum shifted by d, rebuilt from the orbital Hamiltonian (no cache, no gauge)
static double logTraceShifted(const diagram_cfg & cfg, const Eigen::Vector3d & d){
    Eigen::Matrix3d prod {Eigen::Matrix3d::Identity()};
    for (const Vertex * v {cfg.diagram_head}; v != cfg.diagram_tail; v = v->next) {
        prod = prod * expShifted(v->k, d, v->tau_next - v->tau, 0.);
    }
    return std::log(std::abs(prod.trace()));
}

static void diagrams(test::Checks & check){
    test::setLK(test::AlAs);
    const std::array<double, 3> p {0.11, -0.07, 0.05};
    Chain c {2026ULL, p};
    const diagram_cfg & cfg {c.d.cfg};
    const double h1 {1e-5}, h2 {2.5e-4};
    double worst_tr {0.}, worst1 {0.}, worst2 {0.};
    long checked {0}, with_external {0}, negative {0};
    for (long step {0}; step < 60000; ++step) {
        c.step();
        if (step % 100 != 0) { continue; }
        const product r {productDerivatives(cfg)};
        const double tr {r.P.trace()};
        const double cached {cfg.diagram_head->right_component.trace()};
        worst_tr = std::max(worst_tr, std::abs(tr - cached) / std::abs(cached));

        const double f0 {logTraceShifted(cfg, Eigen::Vector3d::Zero())};
        Eigen::Vector3d g;
        for (int a {0}; a < 3; ++a) {
            const Eigen::Vector3d ea {h1 * Eigen::Vector3d::Unit(a)};
            g(a) = (logTraceShifted(cfg, ea) - logTraceShifted(cfg, -ea)) / (2.*h1);
            const double w {r.Pa[a].trace() / tr};
            worst1 = std::max(worst1, std::abs(w - g(a)) / std::max(1., std::abs(g(a))));
        }
        for (int k {0}; k < 6; ++k) {
            const int a {pairs[k][0]}, b {pairs[k][1]};
            const Eigen::Vector3d ea {h2 * Eigen::Vector3d::Unit(a)}, eb {h2 * Eigen::Vector3d::Unit(b)};
            const double d2 {a == b ? (logTraceShifted(cfg, ea) - 2.*f0 + logTraceShifted(cfg, -ea)) / (h2*h2)
                                    : (logTraceShifted(cfg, ea + eb) - logTraceShifted(cfg, ea - eb)
                                       - logTraceShifted(cfg, eb - ea) + logTraceShifted(cfg, -ea - eb)) / (4.*h2*h2)};
            // tr P_ab / tr P = d_a d_b ln|tr P| + w_a w_b
            const double ref {d2 + g(a) * g(b)};
            const double w {r.Pab[k].trace() / tr};
            worst2 = std::max(worst2, std::abs(w - ref) / std::max(1., std::abs(ref)));
        }
        ++checked;
        if (cfg.external_ph_manager->current_length > 0) { ++with_external; }
        if (tr < 0.) { ++negative; }
    }
    check(worst_tr < 1e-9, "tr P (orbital product) equals the cached band-basis trace: worst %.1e on %ld diagrams", worst_tr, checked);
    check(worst1 < 1e-6 && worst2 < 1e-4 && with_external > 0,
          "tr P_a / tr P, tr P_ab / tr P against finite differences of ln|tr P|: worst %.1e, %.1e (%ld diagrams, %ld with "
          "external lines, %ld negative)", worst1, worst2, checked, with_external, negative);
}

int main(){
    test::Checks check {"lk_derivatives"};
    phis(check);
    hamiltonianTerms(check);
    segments(check, test::AlAs, "AlAs");
    segments(check, {test::AlAs[0], test::AlAs[1], test::AlAs[0] - test::AlAs[1]}, "C = A - B (spherical)");
    diagrams(check);
    return check.exit_code();
}
