#include "updates/scl_momenta.hpp"
#include <array>
#include <cassert>
#include <cmath>
#include <random>
#include "comp_method/segment_action.hpp"
#include "comp_method/vertex_coupling.hpp"
#include "comp_method/weight_computation.hpp"
#include "diagram/vertex.hpp"
#include "utils/prop_distribs.hpp"

namespace {
    // The segment momenta after w -> lambda w, head ... tail->prev, rebuilt from momentum conservation with the scaled
    // w (see the header). Head: every external line crosses tau = 0 once and carries -w there, so k_head = p - sum_ext w
    // (exactly p without external lines). Then k_v = k_prev - sgn(type) w_v at each vertex (the sanitizer's
    // conservation rule), with lambda * w as accept() will store it (bitwise the same product). The last segment is
    // set to the head bitwise: the ends are the same slice, and a rounding residual between them could flip the LK
    // gauge on a symmetry plane.
    void sweptMomenta(const diagram_cfg * cfg, double lambda, std::vector<std::array<double, 3>> & out){
        out.clear();
        std::array<double, 3> k {cfg->p_ext};
        const VertexPointerManager * ext {cfg->external_ph_manager};
        for (int i {0}; i < ext->current_length; i += 2) {      // even slots: one vertex per line
            const Vertex * v {ext->selectVertex(i)};
            for (int d {0}; d < 3; ++d) { k[d] -= lambda * v->w[d]; }
        }
        out.push_back(k);
        const Vertex * last {cfg->diagram_tail->prev};
        for (const Vertex * v {cfg->diagram_head->next}; v != cfg->diagram_tail; v = v->next) {
            if (v == last) { out.push_back(out.front()); break; }
            const double sgn {v->type > 0 ? 1. : -1.};
            for (int d {0}; d < 3; ++d) { k[d] -= sgn * (lambda * v->w[d]); }
            out.push_back(k);
        }
    }
}

double scl_momenta_update::attempt(){
    staged.clear();

    const int n_lines {(cfg->internal_ph_manager->current_length + cfg->external_ph_manager->current_length) / 2};
    if (n_lines == 0) {
        return -1.;     // nothing to scale (every k is p)
    }

    // the proposal: Gamma for s = lambda^2 at p = 0, a random walk in u = ln lambda otherwise (see the header)
    const bool p_zero {cfg->p_ext[0] == 0. && cfg->p_ext[1] == 0. && cfg->p_ext[2] == 0.};
    const bool gamma {p_zero && !force_general};
    const double S {cfg->logWeightScale()};
    double u {0.};
    if (gamma) {
        if (!(S > 0.)) {
            return -1.;
        }
        const double s {proposal::drawGamma(*rng, 0.5 * n_lines, S)};
        if (!(s > 0.) || !std::isfinite(s)) {
            return -1.;
        }
        u = 0.5 * std::log(s);
    }
    else {
        std::normal_distribution<double> step {0., c_rw / std::sqrt(2. * n_lines)};
        u = step(*rng);
    }
    lambda = std::exp(u);

    // every segment re-staged at its rebuilt k': masses, basis, overlap and action. The head keeps the identity as its
    // incoming overlap (ProposedVertexWeight's default), as chg_ph_momentum stages it.
    sweptMomenta(cfg, lambda, proposed_k);
    Eigen::Matrix3d product_proposed {Eigen::Matrix3d::Identity()};
    double S_new {0.};
    std::size_t j {0};
    for (const Vertex * ptr {cfg->diagram_head}; ptr != cfg->diagram_tail; ptr = ptr->next, ++j) {
        weight::ProposedVertexWeight seg;
        seg.k = proposed_k[j];
        const double k_sq {seg.k[0]*seg.k[0] + seg.k[1]*seg.k[1] + seg.k[2]*seg.k[2]};

        const Eigen::Matrix<double, 4, 3> eigen {weight::LKMatrix::diagonalizeLKHamiltonian(seg.k)};
        seg.eff_masses = weight::LKMatrix::computeEffMassfromEigenval(std::array<double, 3> {eigen(0,0), eigen(0,1), eigen(0,2)});
        seg.baseWF = eigen.block<3,3>(1,0);
        if (ptr != cfg->diagram_head) {
            seg.vertex_wf_component = Coupling::LKOverlap::computeMatrix(staged.back().baseWF, seg.baseWF);
        }
        weight::setSegmentAction(seg.el_prop_action, seg.action_shift, k_sq, seg.eff_masses, ptr->tau_next - ptr->tau);

        product_proposed = product_proposed * seg.vertex_wf_component * seg.el_prop_action.diagonal().asDiagonal();
        S_new += seg.action_shift;
        staged.push_back(seg);
    }

    // lambda^N (Jacobian lambda^{3N}, couplings lambda^{-2N}) and the band shifts, in the exponent (no overflow); for
    // the Gamma proposal also q_r/q_f in u = ln s (the reverse draw 1/s from the new diagram, rate S_new)
    double log_scalar {n_lines * u - (S_new - S)};
    if (gamma) {
        const double s {lambda * lambda}, k {0.5 * n_lines};
        log_scalar += (proposal::gammaLogDensity(1. / s, k, S_new) - std::log(s))
                    - (proposal::gammaLogDensity(s, k, S) + std::log(s));
    }
    return sign.take(std::exp(log_scalar) * product_proposed.trace() / cfg->diagram_head->right_component.trace());
}

void scl_momenta_update::accept(){
    std::size_t j {0};
    for (Vertex * ptr {cfg->diagram_head}; ptr != cfg->diagram_tail; ptr = ptr->next, ++j) {
        const weight::ProposedVertexWeight & seg {staged[j]};
        ptr->k = seg.k;
        ptr->eff_masses = seg.eff_masses;
        ptr->baseWF = seg.baseWF;
        ptr->vertex_wf_component = seg.vertex_wf_component;
        ptr->el_prop_action = seg.el_prop_action;
        ptr->action_shift = seg.action_shift;
    }
    assert(j == staged.size());

    // every phonon momentum times lambda (both ends of a line carry the same w), so every coupling changes: refresh
    // them all
    for (VertexPointerManager * manager : {cfg->internal_ph_manager, cfg->external_ph_manager}) {
        for (int i {0}; i < manager->current_length; ++i) {
            Vertex * v {manager->selectVertex(i)};
            for (int d {0}; d < 3; ++d) { v->w[d] *= lambda; }
            v->vertexStrength();
        }
    }

    weight::LKMatrix::computeRightSide(cfg->diagram_head, cfg->diagram_tail);
    weight::LKMatrix::computeLeftSide(cfg->diagram_tail, cfg->diagram_head);

    sign.accepted(cfg);
}
