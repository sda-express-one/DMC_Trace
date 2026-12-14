#include "updates/scl_momenta.hpp"
#include <array>
#include <cassert>
#include <cmath>
#include "comp_method/segment_action.hpp"
#include "comp_method/weight_computation.hpp"
#include "diagram/vertex.hpp"
#include "utils/prop_distribs.hpp"

double scl_momenta_update::attempt(){
    proposed_k.clear();
    // the dilation keeps k^ only at p = 0 (run_input refuses the update otherwise)
    assert(cfg->p_ext[0] == 0. && cfg->p_ext[1] == 0. && cfg->p_ext[2] == 0.);

    const int n_lines {(cfg->internal_ph_manager->current_length + cfg->external_ph_manager->current_length) / 2};
    if (n_lines == 0) {
        return -1.;     // nothing to scale (every k is p = 0)
    }
    // S = sum_i E_min,i D_i: the scalar part of the electronic weight, e^{-S s} along the ray
    const double S {cfg->logWeightScale()};
    if (!(S > 0.)) {
        return -1.;
    }

    // s = lambda^2 ~ Gamma(N/2, S): the weight s^{N/2 - 1} e^{-S s} along the ray, exactly (see the header)
    const double s {proposal::drawGamma(*rng, 0.5 * n_lines, S)};
    lambda = std::sqrt(s);
    if (!(lambda > 0.) || !std::isfinite(lambda)) {
        return -1.;
    }

    // every segment's k scaled by lambda; masses (functions of k^ only), bases and overlaps kept. The energies come
    // from the scaled k itself, so the ratio is the one of the diagram accept() leaves behind.
    Eigen::Matrix3d product_proposed {Eigen::Matrix3d::Identity()};
    Eigen::Matrix3d action {Eigen::Matrix3d::Identity()};
    double shift {0.};
    for (const Vertex * ptr {cfg->diagram_head}; ptr != cfg->diagram_tail; ptr = ptr->next) {
        const std::array<double, 3> k_new {lambda * ptr->k[0], lambda * ptr->k[1], lambda * ptr->k[2]};
        const double k_sq {k_new[0]*k_new[0] + k_new[1]*k_new[1] + k_new[2]*k_new[2]};
        weight::setSegmentAction(action, shift, k_sq, ptr->eff_masses, ptr->tau_next - ptr->tau);
        product_proposed = product_proposed * ptr->vertex_wf_component * action.diagonal().asDiagonal();
        proposed_k.push_back(k_new);
    }

    // Acceptance ratio. Along the ray the target is s^{N/2 - 1} e^{-S s} T~(s) (Jacobian lambda^{3N-1}, couplings
    // lambda^{-2N}, band shifts e^{-S s}; phonon propagators, overlaps and times unchanged) and the proposal
    // Gamma(N/2, S) is its scalar part, independent of the current point of the ray: everything but the
    // band-normalised traces cancels.
    return sign.take(product_proposed.trace() / cfg->diagram_head->right_component.trace());
}

void scl_momenta_update::accept(){
    // every segment takes its scaled momentum and the action of it (times, masses and bases unchanged)
    std::size_t j {0};
    for (Vertex * ptr {cfg->diagram_head}; ptr != cfg->diagram_tail; ptr = ptr->next, ++j) {
        ptr->k = proposed_k[j];
        ptr->computeElPropAction();
    }
    assert(j == proposed_k.size());
    // the tail carries no segment; at p = 0 its k is p = 0 and stays so
    for (int d {0}; d < 3; ++d) { cfg->diagram_tail->k[d] *= lambda; }

    // every phonon momentum scaled (both ends of a line carry the same w), so every coupling changes: refresh them all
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
