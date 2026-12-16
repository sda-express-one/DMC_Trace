// Detailed balance of mv_tau, chg_tau and chg_ph_momentum: chains running ONE update on a hand-built diagram, whose
// stationary averages must match the exact averages of the target weight, obtained by numerical
// integration. The topology is fixed (neither update adds or removes lines), so the target is a known
// function of the free times only:
//
//   mv_tau, one line head -> v1 -> v2 -> tail, tail fixed at L:
//     W(t1, t2) = tr( A_head(t1) wf1 A_mid(t2 - t1) wf2 A_end(L - t2) ) * phonon(t1, t2)
//     internal line: phonon = e^{-omega (t2 - t1)};  external line: e^{-omega (L - t2 + t1)} (wrapped).
//     The external case checks the analytic cancellation of the proposal's phonon part against the
//     wrapped propagator, for both external vertex types.
//   chg_tau, tail free, last vertex V fixed: W(d) = tr( wf(V) A_last(d) L(V) ) e^{(mu - omega_ext) d},
//     d = tau_D - tau_V, on a bare propagator and on a diagram whose last segment is energetic and long
//     after the start (E_min tau_D ~ 1000: the regime where the old ratio underflowed to 0/0).
//   str_diagram, one line, all times free (head, line and last segment durations, so tau_D too): the
//     target W = T(durations) e^{mu tau_D} e^{-omega l} over tau_D <= tau_max, by 3D quadrature, for each
//     line kind - checks the re-timing proposal's cancellation of mu and of the phonon propagators.
//   scl_diagram, one line: alone it keeps the shape u = times / tau_D, so the target over tau_D is
//     tau_D^n W(tau_D u) (1D quadrature: checks the Jacobian and the Gamma proposal); mixed with
//     str_diagram it must reproduce the 3D averages of the str_diagram case.
//   chg_ph_energy, one line at fixed times and two phonon modes A, B, for each line kind: a two-state
//     target, the fraction of steps in mode A must be W_A / (W_A + W_B), W = C(omega, eps) e^{-omega l}.
//   chg_ph_momentum, one line at fixed times, for each of the three line kinds: pi(w) ~ T(w) |g(w)|^2,
//     averages of |w|^2, |w| and w.p^ against 3D quadrature. Plus the returned ratio itself on general
//     multi-line diagrams from a chain with all updates, against the diagram rebuilt from scratch.
//   swp_ph: the returned ratio on the same kind of diagrams, against the rebuilt weights before and after
//     the swap, separately for vertices of equal and of opposite types.
//   cyc_shift: the returned ratio (1 up to rounding) on general multi-line diagrams against the diagram rebuilt from
//     scratch, including shifts that leave no external line (ends snapped to p); and the exact stationary law of
//     the move alone on a frozen diagram: each shift is an independent uniform rotation, so every line is external
//     a fraction arc / tau_D of the steps, arc = its forward length from creation to annihilation (no winding
//     external line in that diagram: those forbid the cuts between their vertices).
//   scl_momenta (p = 0): one line at fixed times, alone - it keeps the direction of w, so the target over
//     r = |w| along that ray is T(r w^) dr (1D quadrature, per chain); mixed with chg_ph_momentum it must
//     reproduce the 3D averages of the chg_ph_momentum case at p = 0. The returned ratio on multi-line p = 0
//     diagrams against the Metropolis-Hastings expression rebuilt from scratch (Jacobian, couplings, Gamma
//     proposal densities of both directions), the couplings refreshed; with degenerate bands the ratio is 1.
//
// Errors from the spread over independent chains, each started at a random point after a burn-in.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numbers>
#include <random>
#include <vector>
#include "test_common.hpp"
#include "updates/mv_vertex.hpp"
#include "updates/chg_tau.hpp"
#include "updates/chg_ph_momentum.hpp"
#include "updates/chg_ph_energy.hpp"
#include "updates/str_diagram.hpp"
#include "updates/scl_diagram.hpp"
#include "updates/add_internal_ph.hpp"
#include "updates/rm_internal_ph.hpp"
#include "updates/add_external_ph.hpp"
#include "updates/rm_external_ph.hpp"
#include "updates/swp_ph.hpp"
#include "updates/scl_momenta.hpp"
#include "updates/cyc_shift.hpp"
#include "utils/prop_distribs.hpp"

using M3 = Eigen::Matrix3d;

static M3 action(const std::array<double, 3> & e, double d){
    return M3(Eigen::Vector3d(std::exp(-e[0]*d), std::exp(-e[1]*d), std::exp(-e[2]*d)).asDiagonal());
}

struct MeanErr { double mean, err; };
static MeanErr spread(const std::vector<double> & x){
    double m {0.}; for (double v : x) { m += v; } m /= static_cast<double>(x.size());
    double s {0.}; for (double v : x) { s += (v - m)*(v - m); }
    return {m, std::sqrt(s / static_cast<double>(x.size() - 1) / static_cast<double>(x.size()))};
}

// head -> first -> second -> tail, with momentum p carried by the segment the line does not touch:
//   internal:            first = creation (+1), second = annihilation (-1); p - w between them.
//   external, ann first: first = annihilation (-2), second = creation (+2) (case 1); p - w on the head
//                        and last segments, p between them.
//   external, cre first: first = creation (+2), second = annihilation (-2) (case 2); p - w on the head
//                        and last segments, p - 2w between them (the line wraps over it twice).
enum class Line { internal, ext_ann_first, ext_cre_first };

static std::array<std::array<double, 3>, 3> line_momenta(Line kind, std::array<double, 3> p, std::array<double, 3> w){
    auto shifted = [&](double c){ return std::array<double, 3>{p[0] - c*w[0], p[1] - c*w[1], p[2] - c*w[2]}; };
    switch (kind) {
        case Line::internal:      return {shifted(0.), shifted(1.), shifted(0.)};
        case Line::ext_ann_first: return {shifted(1.), shifted(0.), shifted(1.)};
        default:                  return {shifted(1.), shifted(2.), shifted(1.)};
    }
}

static void build_line(test::Diagram & d, Line kind, std::array<double, 3> p, std::array<double, 3> w,
                       double t1, double t2, double L){
    diagram_cfg & cfg {d.cfg};
    Vertex * h {cfg.diagram_head}; Vertex * t {cfg.diagram_tail};
    Vertex * a {cfg.drawVertexFromPool()}; Vertex * b {cfg.drawVertexFromPool()};
    cfg.addVertex(a, h); cfg.addVertex(b, a);
    cfg.current_tau_length = L; t->tau = L;
    h->tau = 0.; h->tau_next = t1; a->tau = t1; a->tau_next = t2; b->tau = t2; b->tau_next = L;
    const std::array<std::array<double, 3>, 3> k {line_momenta(kind, p, w)};
    h->k = k[0]; a->k = k[1]; b->k = k[2];
    a->w = w; b->w = w;
    a->ph_energy = b->ph_energy = d.modes.phonon_mode_pool[0].phonon_energy;
    a->diel_response = b->diel_response = d.modes.phonon_mode_pool[0].diel_response;
    a->conj_vertex = b; b->conj_vertex = a;
    switch (kind) {
        case Line::internal:      a->type = +1; b->type = -1; d.internal.addVertexPointers(a, b); break;
        case Line::ext_ann_first: a->type = -2; b->type = +2; d.external.addVertexPointers(b, a); break;
        case Line::ext_cre_first: a->type = +2; b->type = -2; d.external.addVertexPointers(a, b); break;
    }
    numerical::sanitizeDiagram(&cfg);
}

static void mv_case(test::Checks & check, const char * label, bool external, std::array<double, 3> w){
    const std::array<double, 3> p {0.11, -0.07, 0.05};
    const double L {2.0}, omega {0.5};
    const int CHAINS {12};
    const long BURN {200000}, STEPS {2000000};

    // exact averages over 0 < t1 < t2 < L, with s = t2 - t1 = (L - t1) u^4 to resolve a narrow peak at s ~ 0
    double exact_t1 {0.}, exact_s {0.}, exact_t2 {0.};
    {
        test::Diagram d {1ULL, p, 4, 4};
        build_line(d, external ? Line::ext_ann_first : Line::internal, p, w, 0.6, 1.4, L);
        const Vertex * h {d.cfg.diagram_head}; const Vertex * a {h->next}; const Vertex * b {a->next};
        const std::array<double, 3> Eh {h->electronEnergy()}, Ea {a->electronEnergy()}, Eb {b->electronEnergy()};
        const M3 wf_a {a->vertex_wf_component}, wf_b {b->vertex_wf_component};
        double Z {0.};
        const int N1 {1500}, NU {3000};
        for (int i {0}; i < N1; ++i) {
            const double t1 {(i + 0.5) * L / N1};
            for (int j {0}; j < NU; ++j) {
                const double uu {(j + 0.5) / NU}, s {(L - t1) * std::pow(uu, 4)};
                const double jac {(L - t1) * 4. * std::pow(uu, 3) / NU * (L / N1)};
                const double t2 {t1 + s};
                const double ph {external ? std::exp(-omega*(L - t2 + t1)) : std::exp(-omega*s)};
                const double W {(action(Eh, t1) * wf_a * action(Ea, s) * wf_b * action(Eb, L - t2)).trace() * ph};
                Z += W*jac; exact_t1 += t1*W*jac; exact_s += s*W*jac; exact_t2 += t2*W*jac;
            }
        }
        exact_t1 /= Z; exact_s /= Z; exact_t2 /= Z;
    }

    std::vector<double> t1s, ss, t2s;
    long accepted {0};
    for (int c {0}; c < CHAINS; ++c) {
        std::mt19937 start {static_cast<unsigned>(100 + c)};
        std::uniform_real_distribution<double> pos {0.05, 1.9};
        const double t1 {pos(start)};
        test::Diagram d {500ULL + static_cast<unsigned long long>(c), p, 4, 4};
        build_line(d, external ? Line::ext_ann_first : Line::internal, p, w, t1, std::min(t1 + 0.05, L - 0.01), L);
        mv_tau_update mv {&d.cfg, &d.rng};
        std::uniform_real_distribution<double> u {0., 1.};
        const Vertex * a {d.cfg.diagram_head->next}; const Vertex * b {a->next};
        double s1 {0.}, ss_ {0.}, s2 {0.};
        for (long s {-BURN}; s < STEPS; ++s) {
            const double r {mv.attempt()};
            if (r > 0. && u(d.rng) < r) { mv.accept(); if (s >= 0) { ++accepted; } }
            if (s >= 0) { s1 += a->tau; ss_ += b->tau - a->tau; s2 += b->tau; }
        }
        t1s.push_back(s1 / STEPS); ss.push_back(ss_ / STEPS); t2s.push_back(s2 / STEPS);
    }
    const MeanErr m1 {spread(t1s)}, ms {spread(ss)}, m2 {spread(t2s)};
    const double p1 {(m1.mean - exact_t1)/m1.err}, ps {(ms.mean - exact_s)/ms.err}, p2 {(m2.mean - exact_t2)/m2.err};
    check(std::abs(p1) < 4.5 && std::abs(ps) < 4.5 && std::abs(p2) < 4.5,
          "mv_tau, %s: <t1> %.5f vs %.5f (%+.1f sig)  <t2-t1> %.5f vs %.5f (%+.1f sig)  <t2> %.5f vs %.5f (%+.1f sig), acceptance %.2f",
          label, m1.mean, exact_t1, p1, ms.mean, exact_s, ps, m2.mean, exact_t2, p2,
          static_cast<double>(accepted) / (CHAINS * STEPS));
}

static void chg_case(test::Checks & check, const char * label, bool with_line){
    const int CHAINS {12};
    const long BURN {50000}, STEPS {1000000};
    const double omega {0.5};
    const std::array<double, 3> p_bare {0.4, -0.3, 0.2};
    const std::array<double, 3> p {0.11, -0.07, 0.05}, end_k {7.5, -5.0, 6.25};
    const std::array<double, 3> w {p[0] - end_k[0], p[1] - end_k[1], p[2] - end_k[2]};   // p - w = end_k at both ends
    const double tau_V {30.0};

    // Diagram is neither copyable nor movable, hence the unique_ptr
    auto make = [&](unsigned long long seed){
        auto d {std::make_unique<test::Diagram>(seed, with_line ? p : p_bare, 4, 4, 50.0)};
        if (with_line) { build_line(*d, Line::ext_ann_first, p, w, 0.5, tau_V, tau_V + 0.01); }
        return d;
    };

    double exact {0.};
    {
        const auto d {make(1ULL)};
        const Vertex * V {d->cfg.diagram_tail->prev};
        const std::array<double, 3> e {V->electronEnergy()};
        const double dmax {d->cfg.tau_max - V->tau}, rate {d->cfg.chem_pot - (with_line ? omega : 0.)};
        double Z {0.};
        const int NG {400000};
        for (int i {0}; i < NG; ++i) {
            const double uu {(i + 0.5) / NG}, x {dmax * uu * uu}, jac {dmax * 2. * uu / NG};   // finer near d = 0
            const double W {(V->vertex_wf_component * action(e, x) * V->left_component).trace() * std::exp(rate * x)};
            Z += W*jac; exact += x*W*jac;
        }
        exact /= Z;
    }

    std::vector<double> ds;
    for (int c {0}; c < CHAINS; ++c) {
        const auto d {make(800ULL + static_cast<unsigned long long>(c))};
        chg_tau_update ch {&d->cfg, &d->rng};
        std::uniform_real_distribution<double> u {0., 1.};
        const double tV {d->cfg.diagram_tail->prev->tau};
        double acc {0.};
        for (long s {-BURN}; s < STEPS; ++s) {
            const double r {ch.attempt()};
            if (r > 0. && u(d->rng) < r) { ch.accept(); }
            if (s >= 0) { acc += d->cfg.diagram_tail->tau - tV; }
        }
        ds.push_back(acc / STEPS);
    }
    const MeanErr m {spread(ds)};
    const double pull {(m.mean - exact) / m.err};
    check(std::abs(pull) < 4.5, "chg_tau, %s: <tau_D - tau_V> %.6f +- %.6f vs exact %.6f (%+.1f sig)", label, m.mean, m.err, exact, pull);
}

// Gauss-Legendre nodes and weights on [a, b]
static void gauss_legendre(int n, double a, double b, std::vector<double> & x, std::vector<double> & wt){
    x.resize(n); wt.resize(n);
    for (int i {0}; i < n; ++i) {
        double z {std::cos(std::numbers::pi * (i + 0.75) / (n + 0.5))}, dp {0.};
        for (int it {0}; it < 100; ++it) {
            double p1 {1.}, p2 {0.};
            for (int j {1}; j <= n; ++j) { const double p3 {p2}; p2 = p1; p1 = ((2.*j - 1.)*z*p2 - (j - 1.)*p3) / j; }
            dp = n * (z*p1 - p2) / (z*z - 1.);
            const double dz {p1 / dp};
            z -= dz;
            if (std::abs(dz) < 1e-15) { break; }
        }
        x[i] = 0.5*(a + b) - 0.5*(b - a)*z;
        wt[i] = (b - a) / ((1. - z*z) * dp*dp);
    }
}

// electronic trace of the one-line diagram at phonon momentum w, rebuilt from scratch
static double line_trace(Line kind, std::array<double, 3> p, std::array<double, 3> w, const std::array<double, 3> & dur){
    const std::array<std::array<double, 3>, 3> ks {line_momenta(kind, p, w)};
    M3 prod {M3::Identity()}, U_prev {M3::Identity()};
    for (int s {0}; s < 3; ++s) {
        const Eigen::Matrix<double, 4, 3> eig {weight::LKMatrix::diagonalizeLKHamiltonian(ks[s])};
        const M3 U {eig.block<3,3>(1,0)};
        const std::array<double, 3> m {weight::LKMatrix::computeEffMassfromEigenval(std::array<double, 3>{eig(0,0), eig(0,1), eig(0,2)})};
        const double k2 {ks[s][0]*ks[s][0] + ks[s][1]*ks[s][1] + ks[s][2]*ks[s][2]};
        if (s > 0) { prod = prod * Coupling::LKOverlap::computeMatrix(U_prev, U); }
        prod = prod * action({k2/(2.*m[0]), k2/(2.*m[1]), k2/(2.*m[2])}, dur[s]);
        U_prev = U;
    }
    return prod.trace();
}

// str_diagram alone on one line: everything is fixed but the three durations, so the target over
// (t1, t2, tau_D), 0 < t1 < t2 < tau_D <= tau_max, is T(t1, t2 - t1, tau_D - t2) e^{mu tau_D} e^{-omega l}
// (couplings constant), l = t2 - t1 internal or the wrapped length external.
static void str_case(test::Checks & check, const char * label, Line kind, bool mix_scl = false){
    const std::array<double, 3> p {0.11, -0.07, 0.05}, w {0.6, -0.4, 0.5};
    const int CHAINS {12};
    const long BURN {20000}, STEPS {400000};

    double tau_max {0.}, mu {0.}, omega {0.};
    {
        test::Diagram d {1ULL, p, 4, 4};
        tau_max = d.cfg.tau_max; mu = d.cfg.chem_pot; omega = d.modes.phonon_mode_pool[0].phonon_energy;
    }
    auto length = [&](double t1, double t2, double L){
        return kind == Line::internal ? t2 - t1 : kind == Line::ext_ann_first ? L - t2 + t1 : L - t1 + t2;
    };

    // exact averages: nested Gauss-Legendre in tau_D, t1 in [0, tau_D], t2 in [t1, tau_D]
    double Z {0.}, ex_L {0.}, ex_t1 {0.}, ex_s {0.};
    {
        const int N {48};
        std::vector<double> xL, wL;
        gauss_legendre(N, 0., tau_max, xL, wL);
        for (int a {0}; a < N; ++a) {
            const double L {xL[a]};
            std::vector<double> x1, w1;
            gauss_legendre(N, 0., L, x1, w1);
            for (int b {0}; b < N; ++b) {
                const double t1 {x1[b]};
                std::vector<double> x2, w2;
                gauss_legendre(N, t1, L, x2, w2);
                for (int c {0}; c < N; ++c) {
                    const double t2 {x2[c]};
                    const double W {line_trace(kind, p, w, {t1, t2 - t1, L - t2}) * std::exp(mu*L) * std::exp(-omega*length(t1, t2, L))};
                    const double jac {wL[a]*w1[b]*w2[c]};
                    Z += W*jac; ex_L += L*W*jac; ex_t1 += t1*W*jac; ex_s += (t2 - t1)*W*jac;
                }
            }
        }
        ex_L /= Z; ex_t1 /= Z; ex_s /= Z;
    }

    std::vector<double> Ls, t1s, ss;
    long accepted {0};
    bool clean {true};
    for (int c {0}; c < CHAINS; ++c) {
        test::Diagram d {1500ULL + static_cast<unsigned long long>(c), p, 4, 4};
        build_line(d, kind, p, w, 0.6, 1.4, 2.0);
        str_diagram_update str {&d.cfg, &d.rng};
        scl_diagram_update scl {&d.cfg, &d.rng};
        std::uniform_real_distribution<double> u {0., 1.};
        const Vertex * a {d.cfg.diagram_head->next};
        const Vertex * b {a->next};
        double sL {0.}, s1 {0.}, sS {0.};
        for (long s {-BURN}; s < STEPS; ++s) {
            const bool use_scl {mix_scl && u(d.rng) < 0.5};
            const double r {use_scl ? scl.attempt() : str.attempt()};
            if (r > 0. && u(d.rng) < r) { use_scl ? scl.accept() : str.accept(); if (s >= 0) { ++accepted; } }
            else { use_scl ? scl.reject() : str.reject(); }
            if (s >= 0) { sL += d.cfg.current_tau_length; s1 += a->tau; sS += b->tau - a->tau; }
        }
        clean = clean && numerical::sanitizeDiagram(&d.cfg).clean();
        Ls.push_back(sL / STEPS); t1s.push_back(s1 / STEPS); ss.push_back(sS / STEPS);
    }
    const MeanErr mL {spread(Ls)}, m1 {spread(t1s)}, mS {spread(ss)};
    const double pL {(mL.mean - ex_L)/mL.err}, p1 {(m1.mean - ex_t1)/m1.err}, pS {(mS.mean - ex_s)/mS.err};
    check(std::abs(pL) < 4.5 && std::abs(p1) < 4.5 && std::abs(pS) < 4.5 && clean && accepted > 1000,
          mix_scl ? "str + scl_diagram, %s: <tau_D> %.5f vs %.5f (%+.1f sig)  <t1> %.5f vs %.5f (%+.1f sig)  <t2-t1> %.5f vs %.5f (%+.1f sig), acceptance %.2f"
                  : "str_diagram, %s: <tau_D> %.5f vs %.5f (%+.1f sig)  <t1> %.5f vs %.5f (%+.1f sig)  <t2-t1> %.5f vs %.5f (%+.1f sig), acceptance %.2f",
          label, mL.mean, ex_L, pL, m1.mean, ex_t1, p1, mS.mean, ex_s, pS, static_cast<double>(accepted) / (CHAINS * STEPS));
}

// scl_diagram alone on one line: the shape u = (t1, t2, tau_D)/tau_D never changes, so the target is the 1D
// density tau_D^n W(tau_D u) on (0, tau_max], n = 2 vertices, W = T(durations) e^{mu tau_D} e^{-omega l}.
static void scl_case(test::Checks & check, const char * label, Line kind){
    const std::array<double, 3> p {0.11, -0.07, 0.05}, w {0.6, -0.4, 0.5};
    const double t1 {0.6}, t2 {1.4}, L {2.0};
    const double u1 {t1 / L}, u2 {t2 / L};
    const int CHAINS {12};
    const long BURN {20000}, STEPS {400000};

    double tau_max {0.}, mu {0.}, omega {0.};
    {
        test::Diagram d {1ULL, p, 4, 4};
        tau_max = d.cfg.tau_max; mu = d.cfg.chem_pot; omega = d.modes.phonon_mode_pool[0].phonon_energy;
    }
    auto length = [&](double a1, double a2, double D){
        return kind == Line::internal ? a2 - a1 : kind == Line::ext_ann_first ? D - a2 + a1 : D - a1 + a2;
    };
    double Z {0.}, ex1 {0.}, ex2 {0.};
    {
        std::vector<double> x, wt;
        gauss_legendre(400, 0., tau_max, x, wt);
        for (std::size_t i {0}; i < x.size(); ++i) {
            const double D {x[i]}, a1 {u1*D}, a2 {u2*D};
            const double W {D*D * line_trace(kind, p, w, {a1, a2 - a1, D - a2}) * std::exp(mu*D) * std::exp(-omega*length(a1, a2, D))};
            Z += W*wt[i]; ex1 += D*W*wt[i]; ex2 += D*D*W*wt[i];
        }
        ex1 /= Z; ex2 /= Z;
    }

    std::vector<double> m1s, m2s;
    long accepted {0};
    double worst_shape {0.};
    bool clean {true};
    for (int c {0}; c < CHAINS; ++c) {
        test::Diagram d {1700ULL + static_cast<unsigned long long>(c), p, 4, 4};
        build_line(d, kind, p, w, t1, t2, L);
        scl_diagram_update scl {&d.cfg, &d.rng};
        std::uniform_real_distribution<double> u {0., 1.};
        const Vertex * a {d.cfg.diagram_head->next};
        const Vertex * b {a->next};
        double s1 {0.}, s2 {0.};
        for (long s {-BURN}; s < STEPS; ++s) {
            const double r {scl.attempt()};
            if (r > 0. && u(d.rng) < r) { scl.accept(); if (s >= 0) { ++accepted; } }
            else { scl.reject(); }
            if (s >= 0) {
                const double D {d.cfg.current_tau_length};
                s1 += D; s2 += D*D;
                worst_shape = std::max({worst_shape, std::abs(a->tau/D - u1), std::abs(b->tau/D - u2)});
            }
        }
        clean = clean && numerical::sanitizeDiagram(&d.cfg).clean();
        m1s.push_back(s1 / STEPS); m2s.push_back(s2 / STEPS);
    }
    const MeanErr m1 {spread(m1s)}, m2 {spread(m2s)};
    const double p1 {(m1.mean - ex1)/m1.err}, p2 {(m2.mean - ex2)/m2.err};
    check(std::abs(p1) < 4.5 && std::abs(p2) < 4.5 && worst_shape < 1e-12 && clean && accepted > 1000,
          "scl_diagram, %s: <tau_D> %.5f vs %.5f (%+.1f sig)  <tau_D^2> %.5f vs %.5f (%+.1f sig), shape kept to %.1e, acceptance %.2f",
          label, m1.mean, ex1, p1, m2.mean, ex2, p2, worst_shape, static_cast<double>(accepted) / (CHAINS * STEPS));
}

// chg_ph_energy alone on one line at fixed times, two modes: the line's mode is a two-state chain whose
// target is W_A / W_B = C(omega_A, eps_A) e^{-omega_A l} / ( C(omega_B, eps_B) e^{-omega_B l} ), C the
// coupling |g|^2|q|^2 (the momentum and the electronic trace do not depend on the mode).
static void chg_e_case(test::Checks & check, const char * label, Line kind){
    const std::array<double, 3> p {0.11, -0.07, 0.05}, w {0.6, -0.4, 0.5};
    const double L {2.0}, t1 {0.6}, t2 {1.4};
    const PhononMode A {0.5, 2.0}, B {0.9, 3.5};
    const int CHAINS {12};
    const long BURN {10000}, STEPS {200000};

    // line length: the creation vertex is first for internal and cre-first lines, second for ann-first
    const double l {kind == Line::internal ? t2 - t1 : kind == Line::ext_ann_first ? L - t2 + t1 : L - t1 + t2};
    const double wa {Coupling::Strength::squaredTimesMomentumSquared(A.phonon_energy, A.diel_response) * std::exp(-A.phonon_energy * l)};
    const double wb {Coupling::Strength::squaredTimesMomentumSquared(B.phonon_energy, B.diel_response) * std::exp(-B.phonon_energy * l)};
    const double exact {wa / (wa + wb)};

    std::vector<double> fractions;
    long accepted {0};
    bool clean {true};
    for (int c {0}; c < CHAINS; ++c) {
        test::Diagram d {1300ULL + static_cast<unsigned long long>(c), p, 4, 4, {A, B}};
        build_line(d, kind, p, w, t1, t2, L);      // starts in mode A (the pool's first entry)
        chg_ph_energy che {&d.cfg, &d.rng};
        std::uniform_real_distribution<double> u {0., 1.};
        const Vertex * a {d.cfg.diagram_head->next};
        double in_a {0.};
        for (long s {-BURN}; s < STEPS; ++s) {
            const double r {che.attempt()};
            if (r > 0. && u(d.rng) < r) { che.accept(); if (s >= 0) { ++accepted; } }
            else { che.reject(); }
            if (s >= 0 && a->ph_energy == A.phonon_energy) { in_a += 1.; }
        }
        clean = clean && numerical::sanitizeDiagram(&d.cfg).clean();
        fractions.push_back(in_a / STEPS);
    }
    const MeanErr m {spread(fractions)};
    const double pull {(m.mean - exact) / m.err};
    check(std::abs(pull) < 4.5 && accepted > 1000 && clean,
          "chg_ph_energy, %s: fraction in mode A %.5f +- %.5f vs exact %.5f (%+.1f sig), %ld accepted, final state clean",
          label, m.mean, m.err, exact, pull, accepted);
}

// chg_ph_momentum on a single line with fixed times. The phonon propagator does not depend on w, so
// the target is pi(w) d^3w ~ T(w) |g(w)|^2 d^3w ~ T(w) dr dOmega: the 1/|w|^2 of the coupling cancels
// the r^2 of the measure, and the exact averages are smooth integrals in spherical coordinates
// (Gauss-Legendre in r and cos(theta), trapezoid in phi). Updates reject r <= 0, so the chain samples
// T restricted to T > 0, and so does the integral.
static void chg_w_case(test::Checks & check, const char * label, Line kind,
                       std::array<double, 3> p = {0.30, -0.20, 0.25}, bool mix_scl = false){
    const double L {2.0}, t1 {0.6}, t2 {1.4};
    const std::array<double, 3> dur {t1, t2 - t1, L - t2};
    const double pn {std::sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2])};
    // the projection axis: p^, or z at p = 0 (where <w_z> = 0 by inversion symmetry)
    const std::array<double, 3> e {pn > 0. ? std::array<double, 3>{p[0]/pn, p[1]/pn, p[2]/pn} : std::array<double, 3>{0., 0., 1.}};
    const int CHAINS {12};
    const long BURN {50000}, STEPS {800000};

    // width of T in |w|: the smallest LK eigenvalue over directions and the shortest time w enters for
    std::vector<double> xc, wc, xr, wr;
    gauss_legendre(48, -1., 1., xc, wc);
    const int NPHI {96};
    double lam_min {1e300};
    for (double c : xc) {
        for (int j {0}; j < NPHI; ++j) {
            const double ph {2.*std::numbers::pi*j/NPHI}, sn {std::sqrt(1. - c*c)};
            const Eigen::Matrix<double, 4, 3> eig {weight::LKMatrix::diagonalizeLKHamiltonian({sn*std::cos(ph), sn*std::sin(ph), c})};
            lam_min = std::min({lam_min, eig(0,0), eig(0,1), eig(0,2)});
        }
    }
    const double D {kind == Line::internal ? t2 - t1 : L - (t2 - t1)};
    const double R {pn + std::sqrt(45. / (lam_min * D))};
    gauss_legendre(160, 0., R, xr, wr);

    double Z {0.}, ex_r2 {0.}, ex_r {0.}, ex_proj {0.}, Z_neg {0.};
    for (std::size_t ir {0}; ir < xr.size(); ++ir) {
        for (std::size_t ic {0}; ic < xc.size(); ++ic) {
            const double sn {std::sqrt(1. - xc[ic]*xc[ic])};
            for (int j {0}; j < NPHI; ++j) {
                const double ph {2.*std::numbers::pi*j/NPHI}, r {xr[ir]};
                const std::array<double, 3> w {r*sn*std::cos(ph), r*sn*std::sin(ph), r*xc[ic]};
                const double T {line_trace(kind, p, w, dur)}, jac {wr[ir]*wc[ic]*2.*std::numbers::pi/NPHI};
                if (T <= 0.) { Z_neg -= T*jac; continue; }
                Z += T*jac; ex_r2 += r*r*T*jac; ex_r += r*T*jac; ex_proj += (w[0]*e[0] + w[1]*e[1] + w[2]*e[2])*T*jac;
            }
        }
    }
    ex_r2 /= Z; ex_r /= Z; ex_proj /= Z;

    std::vector<double> r2s, rs, projs;
    long accepted {0};
    double worst_start {0.};
    for (int c {0}; c < CHAINS; ++c) {
        std::mt19937 start {static_cast<unsigned>(300 + c)};
        std::normal_distribution<double> g {0., 0.5};
        const std::array<double, 3> w0 {g(start), g(start), g(start)};
        test::Diagram d {900ULL + static_cast<unsigned long long>(c), p, 4, 4};
        build_line(d, kind, p, w0, t1, t2, L);
        // the hand-built diagram must be the one line_trace describes
        const double T0 {line_trace(kind, p, w0, dur)};
        // the cache holds band-normalised actions: the full trace is T~ e^{-S}
        const double T_cached {d.cfg.diagram_head->right_component.trace() * std::exp(-d.cfg.logWeightScale())};
        worst_start = std::max(worst_start, std::abs(T_cached - T0) / std::abs(T0));
        chg_ph_momentum chw {&d.cfg, &d.rng};
        scl_momenta_update sclw {&d.cfg, &d.rng};
        std::uniform_real_distribution<double> u {0., 1.};
        const Vertex * a {d.cfg.diagram_head->next};
        double s_r2 {0.}, s_r {0.}, s_proj {0.};
        for (long s {-BURN}; s < STEPS; ++s) {
            if (mix_scl && u(d.rng) < 0.5) {
                const double r {sclw.attempt()};
                if (r > 0. && u(d.rng) < r) { sclw.accept(); } else { sclw.reject(); }
            }
            else {
                const double r {chw.attempt()};
                if (r > 0. && u(d.rng) < r) { chw.accept(); if (s >= 0) { ++accepted; } }
            }
            if (s >= 0) {
                const std::array<double, 3> & w {a->w};
                const double r2 {w[0]*w[0] + w[1]*w[1] + w[2]*w[2]};
                s_r2 += r2; s_r += std::sqrt(r2); s_proj += w[0]*e[0] + w[1]*e[1] + w[2]*e[2];
            }
        }
        r2s.push_back(s_r2 / STEPS); rs.push_back(s_r / STEPS); projs.push_back(s_proj / STEPS);
    }
    const MeanErr m2 {spread(r2s)}, m1 {spread(rs)}, mp {spread(projs)};
    const double p2 {(m2.mean - ex_r2)/m2.err}, p1 {(m1.mean - ex_r)/m1.err}, pp {(mp.mean - ex_proj)/mp.err};
    check(worst_start < 1e-12 && std::abs(p2) < 4.5 && std::abs(p1) < 4.5 && std::abs(pp) < 4.5,
          "chg_ph_momentum%s, %s: <|w|^2> %.5f vs %.5f (%+.1f sig)  <|w|> %.5f vs %.5f (%+.1f sig)  <w.p^> %.5f vs %.5f (%+.1f sig), "
          "acceptance %.2f, negative-T weight %.1e",
          mix_scl ? " + scl_momenta" : "", label, m2.mean, ex_r2, p2, m1.mean, ex_r, p1, mp.mean, ex_proj, pp,
          static_cast<double>(accepted) / (CHAINS * STEPS), Z_neg / Z);
}

// The returned ratio itself, on general diagrams (several lines, internal ones spanning other vertices,
// external lines of both orientations): a chain with all updates, and for every accepted
// chg_ph_momentum move the ratio is compared with the detailed-balance expression rebuilt from scratch,
//   r = T(y) |g(w')|^2 q(w) / (T(x) |g(w)|^2 q(w')) = T(y)/T(x) * exp(-(|w|^2 - |w'|^2) l/2),
// with the half-normal |w| / uniform direction proposal q(w) = h(|w|)/(4 pi |w|^2), whose 1/|w|^2
// cancels the coupling's. T from the sanitizer's full rebuild, l the line length the proposal uses
// (tau2 - tau1 internal, L - tau_cre + tau_ann external). Checks attempt() and accept() describe the
// same diagram. attempt() returns |r| and records the sign of r: both are compared, and the move's
// sign must carry the tracked diagram sign (cfg->current_sign) to the sign of the rebuilt trace.
static void chg_w_ratio_case(test::Checks & check){
    test::Diagram d {4242ULL, {0.11, -0.07, 0.05}, 24, 8};
    diagram_cfg * cfg {&d.cfg};
    add_int_ph_update addi {cfg, &d.rng};  rm_int_ph_update rmi {cfg, &d.rng};
    add_ext_ph_update adde {cfg, &d.rng};  rm_ext_ph_update rme {cfg, &d.rng};
    swp_ph_update swp {cfg, &d.rng};       mv_tau_update mv {cfg, &d.rng};
    chg_tau_update ch {cfg, &d.rng};       chg_ph_momentum chw {cfg, &d.rng};
    std::uniform_real_distribution<double> u {0., 1.};
    std::uniform_int_distribution<int> pick {0, 7};

    const char * name[3] {"internal", "external, ann first", "external, cre first"};
    long checked[3] {}, spanning {0}, sign_errors {0}, negative_moves {0};
    double worst[3] {};
    long dirty {0};

    for (long step {0}; step < 1000000; ++step) {
        const int which {pick(d.rng)};
        if (which < 7) {
            double r {-1.};
            switch (which) { case 0: r = addi.attempt(); break; case 1: r = rmi.attempt(); break; case 2: r = adde.attempt(); break;
                             case 3: r = rme.attempt(); break; case 4: r = swp.attempt(); break; case 5: r = mv.attempt(); break;
                             default: r = ch.attempt(); }
            if (!(r > 0. && u(d.rng) < r)) { continue; }
            switch (which) { case 0: addi.accept(); break; case 1: rmi.accept(); break; case 2: adde.accept(); break;
                             case 3: rme.accept(); break; case 4: swp.accept(); break; case 5: mv.accept(); break;
                             default: ch.accept(); }
            if (!numerical::sanitizeDiagram(cfg).clean()) { ++dirty; }
            continue;
        }

        const double T_before {cfg->diagram_head->right_component.trace()};
        const double S_before {cfg->logWeightScale()};
        const int sign_before {cfg->current_sign};
        const double r {chw.attempt()};
        if (!(r > 0. && u(d.rng) < r)) { continue; }

        const std::array<double, 3> w_old {chw.ptr_one->w}, w_new {chw.w_proposed};
        const int b {static_cast<int>(chw.branch)};
        const double l {b == 0 ? chw.ptr_two->tau - chw.ptr_one->tau
                               : cfg->diagram_tail->tau - chw.ptr_two->tau + chw.ptr_one->tau};
        if (b == 0 && chw.ptr_one->next != chw.ptr_two) { ++spanning; }

        chw.accept();
        const int sign_tracked {cfg->current_sign};      // before the sanitizer re-derives it
        const numerical::SanitizeReport rep {numerical::sanitizeDiagram(cfg)};
        if (!rep.clean()) { ++dirty; }

        const double n_old {w_old[0]*w_old[0] + w_old[1]*w_old[1] + w_old[2]*w_old[2]};
        const double n_new {w_new[0]*w_new[0] + w_new[1]*w_new[1] + w_new[2]*w_new[2]};
        // band-normalised traces: the full ratio is (T~'/T~) e^{-(S' - S)}
        const double expected {rep.trace_after / T_before * std::exp(-(cfg->logWeightScale() - S_before)) * std::exp(-(n_old - n_new) * l / 2.)};
        worst[b] = std::max(worst[b], std::abs(r / std::abs(expected) - 1.));
        const int expected_sign {expected < 0. ? -1 : 1};
        if (chw.sign.proposed_sign != expected_sign || sign_tracked != sign_before * expected_sign
            || sign_tracked != (rep.trace_after < 0. ? -1 : 1)) { ++sign_errors; }
        if (expected_sign < 0) { ++negative_moves; }
        ++checked[b];
    }

    for (int b {0}; b < 3; ++b) {
        check(checked[b] >= 100 && worst[b] < 1e-9 && dirty == 0,
              "chg_ph_momentum ratio vs rebuilt diagram, %-19s: %5ld accepted moves, worst relative deviation %.1e",
              name[b], checked[b], worst[b]);
    }
    check(spanning >= 100, "internal moves on lines spanning other vertices: %ld", spanning);
    check(sign_errors == 0, "sign of the ratio and tracked diagram sign vs rebuilt trace: %ld errors over %ld sign-flipping moves",
          sign_errors, negative_moves);
}

// swp_ph: the returned |ratio| on general multi-line diagrams from a chain with all updates, against the
// weight ratio of the diagram rebuilt from scratch before and after accept(). The proposal is symmetric
// (a uniform slot, then its successor), so the ratio is the weight ratio alone: the couplings cancel
// (the same two lines keep their momenta), and only the electronic trace and the two lines' propagators
// change,
//     r = (T~'/T~) e^{-(S' - S)} e^{-sum_internal omega (l' - l)},
// with T~ from the sanitizer's rebuild and l the internal line lengths. Swapping a creation and an
// annihilation vertex (opposite types) shortens or lengthens both lines at once, and is checked on its
// own: with the propagators' sign wrong it is the case that drifts the chain to ever longer lines.
static double internal_phonon_exponent(const diagram_cfg & cfg){
    double s {0.};
    for (int i {0}; i < cfg.internal_ph_manager->current_length; i += 2) {
        const Vertex * v {cfg.internal_ph_manager->selectVertex(i)};
        s += v->ph_energy * (v->conj_vertex->tau - v->tau);
    }
    return s;
}

static void swp_ratio_case(test::Checks & check){
    test::Diagram d {1717ULL, {0.11, -0.07, 0.05}, 24, 8};
    diagram_cfg * cfg {&d.cfg};
    add_int_ph_update addi {cfg, &d.rng};  rm_int_ph_update rmi {cfg, &d.rng};
    add_ext_ph_update adde {cfg, &d.rng};  rm_ext_ph_update rme {cfg, &d.rng};
    swp_ph_update swp {cfg, &d.rng};       mv_tau_update mv {cfg, &d.rng};
    chg_tau_update ch {cfg, &d.rng};       chg_ph_momentum chw {cfg, &d.rng};
    std::uniform_real_distribution<double> u {0., 1.};
    std::uniform_int_distribution<int> pick {0, 7};

    const char * name[2] {"same types    ", "opposite types"};
    long checked[2] {}, sign_errors {0}, negative_moves {0}, dirty {0};
    double worst[2] {};

    for (long step {0}; step < 1000000; ++step) {
        const int which {pick(d.rng)};
        if (which < 7) {
            double r {-1.};
            switch (which) { case 0: r = addi.attempt(); break; case 1: r = rmi.attempt(); break; case 2: r = adde.attempt(); break;
                             case 3: r = rme.attempt(); break; case 4: r = chw.attempt(); break; case 5: r = mv.attempt(); break;
                             default: r = ch.attempt(); }
            if (!(r > 0. && u(d.rng) < r)) { continue; }
            switch (which) { case 0: addi.accept(); break; case 1: rmi.accept(); break; case 2: adde.accept(); break;
                             case 3: rme.accept(); break; case 4: chw.accept(); break; case 5: mv.accept(); break;
                             default: ch.accept(); }
            if (!numerical::sanitizeDiagram(cfg).clean()) { ++dirty; }
            continue;
        }

        const double T_before {cfg->diagram_head->right_component.trace()};
        const double S_before {cfg->logWeightScale()};
        const double P_before {internal_phonon_exponent(*cfg)};
        const int sign_before {cfg->current_sign};
        const double r {swp.attempt()};
        if (!(r > 0. && u(d.rng) < r)) { continue; }

        const int b {swp.ptr_one->type == swp.ptr_two->type ? 0 : 1};
        swp.accept();
        const int sign_tracked {cfg->current_sign};      // before the sanitizer re-derives it
        const numerical::SanitizeReport rep {numerical::sanitizeDiagram(cfg)};
        if (!rep.clean()) { ++dirty; }

        // band-normalised traces: the full ratio is (T~'/T~) e^{-(S' - S)}, times the change of the propagators
        const double expected {rep.trace_after / T_before * std::exp(-(cfg->logWeightScale() - S_before))
                               * std::exp(-(internal_phonon_exponent(*cfg) - P_before))};
        worst[b] = std::max(worst[b], std::abs(r / std::abs(expected) - 1.));
        const int expected_sign {expected < 0. ? -1 : 1};
        if (swp.sign.proposed_sign != expected_sign || sign_tracked != sign_before * expected_sign
            || sign_tracked != (rep.trace_after < 0. ? -1 : 1)) { ++sign_errors; }
        if (expected_sign < 0) { ++negative_moves; }
        ++checked[b];
    }

    for (int b {0}; b < 2; ++b) {
        check(checked[b] >= 100 && worst[b] < 1e-9 && dirty == 0,
              "swp_ph ratio vs rebuilt diagram, %s: %5ld accepted moves, worst relative deviation %.1e",
              name[b], checked[b], worst[b]);
    }
    check(sign_errors == 0, "swp_ph: sign of the ratio and tracked diagram sign vs rebuilt trace: %ld errors over %ld sign-flipping moves",
          sign_errors, negative_moves);
}

// scl_momenta alone on one line at fixed times: it keeps the direction w^ of the line's momentum, so along that ray
// the target is pi(r) dr ~ T(p, r w^) dr (the r^2 of the measure cancels the 1/|w|^2 of the coupling, and the phonon
// propagator does not depend on w), at any p. Each chain starts on its own direction: its averages are compared with
// its own 1D quadrature, and the per-chain differences pooled. At p = 0 one line kind is enough for the ray branch
// (the segment momenta of a single line are 0, -w or -2w, all along w^ with one basis, so T(r w^) is the same function
// of a rescaled r for every kind); at p != 0 the segments p - w, p - 2w rotate with r and the kinds differ.
// general = true forces the random-walk branch (automatic at p != 0): at p = 0 it must reproduce the same averages.
static void scl_w_case(test::Checks & check, const char * label, Line kind,
                       std::array<double, 3> p = {0., 0., 0.}, bool general = false){
    const double L {2.0}, t1 {0.6}, t2 {1.4};
    const std::array<double, 3> dur {t1, t2 - t1, L - t2};
    const int CHAINS {16};
    const long BURN {2000}, STEPS {200000};
    const double D {kind == Line::internal ? t2 - t1 : L - (t2 - t1)};
    const double pn {std::sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2])};
    // at p != 0 the segment directions vary with r: bound the width of T with the smallest LK eigenvalue over directions
    double lam_all {1e300};
    if (pn > 0.) {
        std::vector<double> xc, wc;
        gauss_legendre(48, -1., 1., xc, wc);
        for (double c : xc) {
            for (int j {0}; j < 96; ++j) {
                const double ph {2.*std::numbers::pi*j/96}, sn {std::sqrt(1. - c*c)};
                const Eigen::Matrix<double, 4, 3> eig {weight::LKMatrix::diagonalizeLKHamiltonian({sn*std::cos(ph), sn*std::sin(ph), c})};
                lam_all = std::min({lam_all, eig(0,0), eig(0,1), eig(0,2)});
            }
        }
    }

    std::vector<double> d2s, d1s;
    long accepted {0}, kept {0};
    for (int c {0}; c < CHAINS; ++c) {
        std::mt19937 start {static_cast<unsigned>(700 + c)};
        std::normal_distribution<double> g {0., 0.5};
        const std::array<double, 3> w0 {g(start), g(start), g(start)};
        const double n0 {std::sqrt(w0[0]*w0[0] + w0[1]*w0[1] + w0[2]*w0[2])};
        const std::array<double, 3> e {w0[0]/n0, w0[1]/n0, w0[2]/n0};

        // exact averages along the ray: the band energies along e bound the width of T in r
        const Eigen::Matrix<double, 4, 3> eig {weight::LKMatrix::diagonalizeLKHamiltonian(e)};
        const double lam_min {pn > 0. ? lam_all : std::min({eig(0,0), eig(0,1), eig(0,2)})};
        std::vector<double> xr, wr;
        gauss_legendre(400, 0., pn + std::sqrt(60. / (lam_min * D)), xr, wr);
        double Z {0.}, ex_r2 {0.}, ex_r {0.};
        for (std::size_t i {0}; i < xr.size(); ++i) {
            const double T {line_trace(kind, p, {xr[i]*e[0], xr[i]*e[1], xr[i]*e[2]}, dur)};
            if (T <= 0.) { continue; }
            Z += wr[i]*T; ex_r2 += wr[i]*T*xr[i]*xr[i]; ex_r += wr[i]*T*xr[i];
        }
        ex_r2 /= Z; ex_r /= Z;

        test::Diagram d {1900ULL + static_cast<unsigned long long>(c), p, 4, 4};
        build_line(d, kind, p, w0, t1, t2, L);
        scl_momenta_update sclw {&d.cfg, &d.rng, general};
        std::uniform_real_distribution<double> u {0., 1.};
        const Vertex * a {d.cfg.diagram_head->next};
        double s_r2 {0.}, s_r {0.}, worst_dir {0.};
        for (long s {-BURN}; s < STEPS; ++s) {
            const double r {sclw.attempt()};
            if (r > 0. && u(d.rng) < r) { sclw.accept(); if (s >= 0) { ++accepted; } } else { sclw.reject(); }
            if (s >= 0) {
                const std::array<double, 3> & w {a->w};
                const double r2 {w[0]*w[0] + w[1]*w[1] + w[2]*w[2]}, rr {std::sqrt(r2)};
                s_r2 += r2; s_r += rr;
                worst_dir = std::max({worst_dir, std::abs(w[0]/rr - e[0]), std::abs(w[1]/rr - e[1]), std::abs(w[2]/rr - e[2])});
            }
        }
        if (worst_dir < 1e-12) { ++kept; }
        d2s.push_back(s_r2 / STEPS / ex_r2 - 1.); d1s.push_back(s_r / STEPS / ex_r - 1.);
    }
    const MeanErr m2 {spread(d2s)}, m1 {spread(d1s)};
    check(kept == CHAINS && std::abs(m2.mean / m2.err) < 4.5 && std::abs(m1.mean / m1.err) < 4.5,
          "scl_momenta (%s), %s: <|w|^2>/exact - 1 = %+.5f +- %.5f (%+.1f sig)  <|w|>/exact - 1 = %+.5f +- %.5f (%+.1f sig), "
          "direction kept in %ld/%d chains, acceptance %.3f",
          general || pn > 0. ? "random walk" : "Gamma", label, m2.mean, m2.err, m2.mean / m2.err, m1.mean, m1.err, m1.mean / m1.err, kept, CHAINS,
          static_cast<double>(accepted) / (CHAINS * STEPS));
}

// scl_momenta's returned ratio on general p = 0 diagrams (internal and external lines, from a chain with all the
// fixed-p updates), against the Metropolis-Hastings ratio rebuilt from scratch. In u = ln s (s = lambda^2) the move
// (w, u) -> (lambda w, -u) has Jacobian s^{3N/2}; the couplings give s^{-N}; the proposal densities in u are
// q_f = Gamma(s; N/2, S) s and, for the reverse draw 1/s from the new diagram, q_r = Gamma(1/s; N/2, S') / s:
//     r = (T~'/T~) e^{-(S' - S)} s^{N/2} q_r / q_f,
// T~ and S' from the sanitizer's rebuild after accept(). Also: every vertex's coupling refreshed to its new w, the
// sign carried, and the diagram clean. With degenerate bands (A = B, C = 0) the ratio must be 1 and every move taken.
// The random-walk branch (p != 0, or general = true at p = 0): the proposal is symmetric in u = ln lambda, the move
// (w, u) -> (lambda w, -u) has Jacobian lambda^{3N} and the couplings give lambda^{-2N}, so
//     r = (T~'/T~) e^{-(S' - S)} lambda^N,
// with every segment re-diagonalised at k' = p + lambda (k - p).
static void scl_ratio_case(test::Checks & check, bool degenerate, std::array<double, 3> p = {0., 0., 0.}, bool general = false){
    if (degenerate) { test::setLK({0.5, 0.5, 0.}); }
    const bool rw {general || p[0] != 0. || p[1] != 0. || p[2] != 0.};
    test::Diagram d {degenerate ? 5151ULL : (rw ? 4545ULL : 4343ULL), p, 24, 8};
    diagram_cfg * cfg {&d.cfg};
    add_int_ph_update addi {cfg, &d.rng};  rm_int_ph_update rmi {cfg, &d.rng};
    add_ext_ph_update adde {cfg, &d.rng};  rm_ext_ph_update rme {cfg, &d.rng};
    swp_ph_update swp {cfg, &d.rng};       mv_tau_update mv {cfg, &d.rng};
    chg_tau_update ch {cfg, &d.rng};       chg_ph_momentum chw {cfg, &d.rng};
    scl_momenta_update sclw {cfg, &d.rng, general};
    std::uniform_real_distribution<double> u {0., 1.};
    std::uniform_int_distribution<int> pick {0, 8};

    long checked {0}, with_ext {0}, sign_errors {0}, dirty {0}, proposed {0}, taken {0};
    double worst {0.}, worst_coupling {0.}, worst_unit {0.};
    for (long step {0}; step < 400000; ++step) {
        const int which {pick(d.rng)};
        if (which < 8) {
            double r {-1.};
            switch (which) { case 0: r = addi.attempt(); break; case 1: r = rmi.attempt(); break; case 2: r = adde.attempt(); break;
                             case 3: r = rme.attempt(); break; case 4: r = swp.attempt(); break; case 5: r = mv.attempt(); break;
                             case 6: r = ch.attempt(); break; default: r = chw.attempt(); }
            if (!(r > 0. && u(d.rng) < r)) { continue; }
            switch (which) { case 0: addi.accept(); break; case 1: rmi.accept(); break; case 2: adde.accept(); break;
                             case 3: rme.accept(); break; case 4: swp.accept(); break; case 5: mv.accept(); break;
                             case 6: ch.accept(); break; default: chw.accept(); }
            continue;
        }

        const int n_lines {(d.internal.current_length + d.external.current_length) / 2};
        const double T_before {cfg->diagram_head->right_component.trace()};
        const double S_before {cfg->logWeightScale()};
        const int sign_before {cfg->current_sign};
        const double r {sclw.attempt()};
        if (r < 0.) { sclw.reject(); continue; }
        ++proposed;
        worst_unit = std::max(worst_unit, std::abs(r - 1.));
        if (!(u(d.rng) < r)) { sclw.reject(); continue; }
        ++taken;
        const double s {sclw.lambda * sclw.lambda};
        sclw.accept();
        const int sign_tracked {cfg->current_sign};
        const numerical::SanitizeReport rep {numerical::sanitizeDiagram(cfg)};
        if (!rep.clean()) { ++dirty; }
        const double S_after {cfg->logWeightScale()};
        const double k {0.5 * n_lines};
        const double log_qf {proposal::gammaLogDensity(s, k, S_before) + std::log(s)};
        const double log_qr {proposal::gammaLogDensity(1. / s, k, S_after) - std::log(s)};
        const double expected {rw ? rep.trace_after / T_before * std::exp(-(S_after - S_before) + n_lines * std::log(sclw.lambda))
                                  : rep.trace_after / T_before
                                    * std::exp(-(S_after - S_before) + k * std::log(s) + log_qr - log_qf)};
        worst = std::max(worst, std::abs(r / std::abs(expected) - 1.));
        const int expected_sign {expected < 0. ? -1 : 1};
        if (sclw.sign.proposed_sign != expected_sign || sign_tracked != sign_before * expected_sign
            || sign_tracked != (rep.trace_after < 0. ? -1 : 1)) { ++sign_errors; }
        for (VertexPointerManager * m : {&d.internal, &d.external}) {
            for (int i {0}; i < m->current_length; ++i) {
                const Vertex * v {m->selectVertex(i)};
                for (int b {0}; b < 3; ++b) {
                    const double g {Coupling::Strength::compute(v->w, v->ph_energy, v->diel_response, v->eff_masses[b])};
                    worst_coupling = std::max(worst_coupling, std::abs(v->vertex_strength_component(b, b) / g - 1.));
                }
            }
        }
        if (d.external.current_length > 0) { ++with_ext; }
        ++checked;
    }
    if (degenerate) {
        check(proposed >= 1000 && taken == proposed && worst_unit < 1e-12 && dirty == 0,
              "scl_momenta, degenerate bands (A = B, C = 0): %ld proposals, all taken, worst |ratio - 1| %.1e (exact heat bath)",
              proposed, worst_unit);
        test::setLK(test::AlAs);
    }
    else {
        check(checked >= 1000 && with_ext >= 100 && worst < 1e-9 && worst_coupling < 1e-12 && dirty == 0 && sign_errors == 0,
              "scl_momenta ratio vs rebuilt diagram (p = (%.2f, %.2f, %.2f), %s): %ld accepted moves (%ld with external lines), "
              "worst relative deviation %.1e, couplings refreshed to %.1e, %ld sign errors, acceptance %.3f",
              p[0], p[1], p[2], rw ? "random walk" : "Gamma", checked, with_ext, worst, worst_coupling, sign_errors, static_cast<double>(taken) / static_cast<double>(proposed));
    }
}

// cyc_shift on multi-line diagrams from a chain with the local updates: the returned ratio against the rebuilt diagram
// (e^{-(S' - S)} T'/T, which must also be 1 up to rounding), the sign, and a clean sanitizer report after every accept
static void cyc_ratio_case(test::Checks & check, bool degenerate, std::array<double, 3> p){
    if (degenerate) { test::setLK({0.5, 0.5, 0.}); }
    test::Diagram d {degenerate ? 6161ULL : 6262ULL, p, 24, 8};
    diagram_cfg * cfg {&d.cfg};
    add_int_ph_update addi {cfg, &d.rng};  rm_int_ph_update rmi {cfg, &d.rng};
    add_ext_ph_update adde {cfg, &d.rng};  rm_ext_ph_update rme {cfg, &d.rng};
    swp_ph_update swp {cfg, &d.rng};       mv_tau_update mv {cfg, &d.rng};
    chg_tau_update ch {cfg, &d.rng};       chg_ph_momentum chw {cfg, &d.rng};
    cyc_shift_update cyc {cfg, &d.rng};
    std::uniform_real_distribution<double> u {0., 1.};
    std::uniform_int_distribution<int> pick {0, 8};

    long checked {0}, impossible {0}, rejected {0}, changed_ext {0}, snapped {0}, sign_errors {0}, dirty {0};
    double worst {0.}, worst_unit {0.};
    for (long step {0}; step < 400000; ++step) {
        const int which {pick(d.rng)};
        if (which < 8) {
            double r {-1.};
            switch (which) { case 0: r = addi.attempt(); break; case 1: r = rmi.attempt(); break; case 2: r = adde.attempt(); break;
                             case 3: r = rme.attempt(); break; case 4: r = swp.attempt(); break; case 5: r = mv.attempt(); break;
                             case 6: r = ch.attempt(); break; default: r = chw.attempt(); }
            if (!(r > 0. && u(d.rng) < r)) { continue; }
            switch (which) { case 0: addi.accept(); break; case 1: rmi.accept(); break; case 2: adde.accept(); break;
                             case 3: rme.accept(); break; case 4: swp.accept(); break; case 5: mv.accept(); break;
                             case 6: ch.accept(); break; default: chw.accept(); }
            continue;
        }

        const double T_before {cfg->diagram_head->right_component.trace()};
        const double S_before {cfg->logWeightScale()};
        const int sign_before {cfg->current_sign};
        const int ext_before {d.external.current_length};
        const double r {cyc.attempt()};
        if (r < 0.) { ++impossible; cyc.reject(); continue; }
        worst_unit = std::max(worst_unit, std::abs(r - 1.));
        if (!(u(d.rng) < r)) { ++rejected; cyc.reject(); continue; }
        cyc.accept();
        const int sign_tracked {cfg->current_sign};
        const numerical::SanitizeReport rep {numerical::sanitizeDiagram(cfg)};
        if (!rep.clean()) { ++dirty; }
        const double expected {rep.trace_after / T_before * std::exp(-(cfg->logWeightScale() - S_before))};
        worst = std::max(worst, std::abs(r / std::abs(expected) - 1.));
        const int expected_sign {expected < 0. ? -1 : 1};
        if (cyc.sign.proposed_sign != expected_sign || sign_tracked != sign_before * expected_sign
            || sign_tracked != (rep.trace_after < 0. ? -1 : 1)) { ++sign_errors; }
        if (d.external.current_length != ext_before) { ++changed_ext; }
        if (ext_before > 0 && d.external.current_length == 0) { ++snapped; }
        ++checked;
    }
    check(checked >= 5000 && changed_ext >= 1000 && snapped >= 100 && worst < 1e-10 && worst_unit < 1e-8 && dirty == 0
          && sign_errors == 0,
          "cyc_shift ratio vs rebuilt diagram (p = (%.2f, %.2f, %.2f)%s): %ld accepted shifts (%ld changed n_ext, %ld left "
          "no external line), worst relative deviation %.1e, worst |ratio - 1| %.1e, %ld sign errors, %ld dirty, "
          "%ld impossible, %ld rejected",
          p[0], p[1], p[2], degenerate ? ", A = B, C = 0" : "", checked, changed_ext, snapped, worst, worst_unit,
          sign_errors, dirty, impossible, rejected);
    if (degenerate) { test::setLK(test::AlAs); }
}

// cyc_shift alone on a frozen diagram: a shift by a uniform delta composed with any rotation is again uniform, so the
// steps are independent uniform rotations of the same circle of vertices. A line is external exactly when the cut
// falls on its forward arc (creation -> annihilation around the circle): fraction arc / tau_D, exactly.
static void cyc_law_case(test::Checks & check, std::array<double, 3> p, unsigned long long seed){
    test::Diagram d {seed, p, 24, 12};
    diagram_cfg * cfg {&d.cfg};
    add_int_ph_update addi {cfg, &d.rng};  rm_int_ph_update rmi {cfg, &d.rng};
    add_ext_ph_update adde {cfg, &d.rng};  rm_ext_ph_update rme {cfg, &d.rng};
    mv_tau_update mv {cfg, &d.rng};        chg_ph_momentum chw {cfg, &d.rng};
    cyc_shift_update cyc {cfg, &d.rng};
    std::uniform_real_distribution<double> u {0., 1.};
    std::uniform_int_distribution<int> pick {0, 5};
    // grow a diagram with several lines of both kinds, none of them winding (an external line created before it is
    // annihilated forbids the cuts between its vertices, and the law below would then be conditional)
    const auto winding {[&](){
        for (int i {0}; i < d.external.current_length; i += 2) {
            const Vertex * c {d.external.selectVertex(i)};
            if (c->tau < c->conj_vertex->tau) { return true; }
        }
        return false;
    }};
    for (long step {0}; step < 200000 || d.internal.current_length < 6 || d.external.current_length < 2 || winding(); ++step) {
        const int which {pick(d.rng)};
        double r {-1.};
        switch (which) { case 0: r = addi.attempt(); break; case 1: r = rmi.attempt(); break; case 2: r = adde.attempt(); break;
                         case 3: r = rme.attempt(); break; case 4: r = mv.attempt(); break; default: r = chw.attempt(); }
        if (!(r > 0. && u(d.rng) < r)) { continue; }
        switch (which) { case 0: addi.accept(); break; case 1: rmi.accept(); break; case 2: adde.accept(); break;
                         case 3: rme.accept(); break; case 4: mv.accept(); break; default: chw.accept(); }
        if (step > 2000000) { break; }
    }

    const double tau_D {cfg->diagram_tail->tau};
    struct LineArc { const Vertex * creation; double arc; long external {0}; };
    std::vector<LineArc> lines;
    double arcs {0.};
    for (const VertexPointerManager * m : {&d.internal, &d.external}) {
        for (int i {0}; i < m->current_length; i += 2) {
            const Vertex * c {m->selectVertex(i)};
            const Vertex * a {c->conj_vertex};
            const double arc {std::abs(c->type) == 1 ? a->tau - c->tau : tau_D - c->tau + a->tau};
            lines.push_back({c, arc});
            arcs += arc;
        }
    }

    const long STEPS {200000};
    long not_taken {0};
    double sum_ext {0.};
    for (long step {0}; step < STEPS; ++step) {
        const double r {cyc.attempt()};
        if (r > 0. && u(d.rng) < r) { cyc.accept(); } else { cyc.reject(); ++not_taken; }
        for (auto & l : lines) { if (std::abs(l.creation->type) == 2) { ++l.external; } }
        sum_ext += 0.5 * d.external.current_length;
    }
    double worst_z {0.};
    for (const auto & l : lines) {
        const double f {static_cast<double>(l.external) / STEPS}, a {l.arc / tau_D};
        worst_z = std::max(worst_z, std::abs(f - a) / std::sqrt(a * (1. - a) / STEPS));
    }
    const double clean {numerical::sanitizeDiagram(cfg).clean() ? 1. : 0.};
    const double mean_ext {sum_ext / STEPS}, expected_ext {arcs / tau_D};
    check(lines.size() >= 4 && worst_z < 5. && not_taken < STEPS / 1000 && clean == 1.,
          "cyc_shift alone (p = (%.2f, %.2f, %.2f)): %zu lines, fraction external vs arc/tau_D: worst %.1f sigma; "
          "<n_ext> %.4f vs %.4f; %ld of %ld steps not taken",
          p[0], p[1], p[2], lines.size(), worst_z, mean_ext, expected_ext, not_taken, STEPS);
}

int main(){
    test::Checks check {"detailed balance of mv_tau, chg_tau, str_diagram, scl_diagram, chg_ph_momentum, chg_ph_energy, swp_ph, scl_momenta and cyc_shift"};
    test::setLK(test::AlAs);
    mv_case(check, "internal line, moderate w", false, {0.6, -0.4, 0.5});
    mv_case(check, "internal line, large w   ", false, {6.0, -4.0, 5.0});
    mv_case(check, "external line            ", true,  {0.6, -0.4, 0.5});
    chg_case(check, "bare propagator (mu cancellation)", false);
    chg_case(check, "external line, E_min tau_D ~ 1000", true);
    str_case(check, "internal line      ", Line::internal);
    str_case(check, "external, ann first", Line::ext_ann_first);
    str_case(check, "external, cre first", Line::ext_cre_first);
    scl_case(check, "internal line      ", Line::internal);
    scl_case(check, "external, ann first", Line::ext_ann_first);
    scl_case(check, "external, cre first", Line::ext_cre_first);
    str_case(check, "internal line      ", Line::internal, true);
    str_case(check, "external, cre first", Line::ext_cre_first, true);
    chg_e_case(check, "internal line      ", Line::internal);
    chg_e_case(check, "external, ann first", Line::ext_ann_first);
    chg_e_case(check, "external, cre first", Line::ext_cre_first);
    chg_w_case(check, "internal line      ", Line::internal);
    chg_w_case(check, "external, ann first", Line::ext_ann_first);
    chg_w_case(check, "external, cre first", Line::ext_cre_first);
    chg_w_ratio_case(check);
    swp_ratio_case(check);
    scl_w_case(check, "internal line      ", Line::internal);
    chg_w_case(check, "p = 0, internal line      ", Line::internal, {0., 0., 0.}, true);
    chg_w_case(check, "p = 0, external, cre first", Line::ext_cre_first, {0., 0., 0.}, true);
    scl_ratio_case(check, false);
    scl_ratio_case(check, true);
    // p != 0: the random-walk branch, and at p = 0 forced, against the same quadrature / rebuilt ratios
    scl_w_case(check, "p = 0 forced, internal  ", Line::internal, {0., 0., 0.}, true);
    scl_w_case(check, "p != 0, internal line  ", Line::internal, {0.30, -0.20, 0.25});
    scl_w_case(check, "p != 0, ext, ann first ", Line::ext_ann_first, {0.30, -0.20, 0.25});
    scl_w_case(check, "p != 0, ext, cre first ", Line::ext_cre_first, {0.30, -0.20, 0.25});
    chg_w_case(check, "p != 0, internal line      ", Line::internal, {0.30, -0.20, 0.25}, true);
    chg_w_case(check, "p != 0, external, cre first", Line::ext_cre_first, {0.30, -0.20, 0.25}, true);
    scl_ratio_case(check, false, {0., 0., 0.}, true);
    scl_ratio_case(check, false, {0.11, -0.07, 0.05});
    scl_ratio_case(check, false, {0.15, 0., 0.});
    cyc_ratio_case(check, false, {0., 0., 0.});
    cyc_ratio_case(check, false, {0.11, -0.07, 0.05});
    cyc_ratio_case(check, false, {0.15, 0., 0.});
    cyc_ratio_case(check, true, {0., 0., 0.});
    cyc_law_case(check, {0., 0., 0.}, 7171ULL);
    cyc_law_case(check, {0.12, -0.05, 0.08}, 7272ULL);
    return check.exit_code();
}
