#include "updates/cyc_shift.hpp"
#include <array>
#include <cassert>
#include <cmath>
#include <random>
#include "comp_method/segment_action.hpp"
#include "comp_method/vertex_coupling.hpp"
#include "comp_method/weight_computation.hpp"
#include "diagram/vertex.hpp"

namespace {
    // copy of a segment's cached electronic state (the overlap and action are restaged by the caller where they change)
    weight::ProposedVertexWeight segmentOf(const Vertex * v){
        weight::ProposedVertexWeight seg;
        seg.k = v->k;
        seg.eff_masses = v->eff_masses;
        seg.baseWF = v->baseWF;
        seg.vertex_wf_component = v->vertex_wf_component;
        seg.el_prop_action = v->el_prop_action;
        seg.action_shift = v->action_shift;
        return seg;
    }

    void setAction(weight::ProposedVertexWeight & seg, double duration){
        const double k_sq {seg.k[0]*seg.k[0] + seg.k[1]*seg.k[1] + seg.k[2]*seg.k[2]};
        weight::setSegmentAction(seg.el_prop_action, seg.action_shift, k_sq, seg.eff_masses, duration);
    }

    // k = p exactly, with its masses and basis (the ends without external lines, see diagram_cfg::p_ext)
    void setToP(weight::ProposedVertexWeight & seg, const std::array<double, 3> & p){
        seg.k = p;
        const Eigen::Matrix<double, 4, 3> eigen {weight::LKMatrix::diagonalizeLKHamiltonian(p)};
        seg.eff_masses = weight::LKMatrix::computeEffMassfromEigenval(std::array<double, 3> {eigen(0,0), eigen(0,1), eigen(0,2)});
        seg.baseWF = eigen.block<3,3>(1,0);
    }
}

double cyc_shift_update::attempt(){
    order.clear();
    new_tau.clear();
    flips.clear();

    Vertex * const head {cfg->diagram_head};
    Vertex * const tail {cfg->diagram_tail};
    if (head->next == tail) {
        return -1.;     // no vertices: a shift changes nothing
    }

    const double tau_D {tail->tau};
    std::uniform_real_distribution<double> draw {0., tau_D};
    const double delta {draw(*rng)};

    // j = vertices before delta; the new order starts at v_{j+1}
    std::size_t j {0};
    Vertex * first_after {head->next};
    while (first_after != tail && first_after->tau < delta) { first_after = first_after->next; ++j; }
    if (first_after != tail && first_after->tau == delta) {
        return -1.;     // delta on a vertex: no valid cut there
    }
    const double wrap {tau_D - delta};
    for (Vertex * v {first_after}; v != tail; v = v->next) { order.push_back(v); new_tau.push_back(v->tau - delta); }
    for (Vertex * v {head->next}; v != first_after; v = v->next) { order.push_back(v); new_tau.push_back(v->tau + wrap); }
    const std::size_t n {order.size()};

    // the new times must stay strictly ordered inside (0, tau_D) after rounding
    double previous {0.};
    for (const double t : new_tau) {
        if (!(t > previous)) { return -1.; }
        previous = t;
    }
    if (!(previous < tau_D)) {
        return -1.;
    }

    // the lines with exactly one vertex before delta switch class; check both managers' capacity. An external line
    // created before it is annihilated winds once around the circle (length tau_D - tau_c + tau_a > tau_D): a cut
    // between its vertices would cross it twice, which no diagram represents, so that shift is impossible (the
    // condition is symmetric under the reverse shift, so detailed balance holds on the allowed set)
    int to_external {0}, to_internal {0};
    for (VertexPointerManager * manager : {cfg->internal_ph_manager, cfg->external_ph_manager}) {
        for (int i {0}; i < manager->current_length; i += 2) {     // even slots: the creation vertices
            Vertex * creation {manager->selectVertex(i)};
            if ((creation->tau < delta) != (creation->conj_vertex->tau < delta)) {
                if (manager == cfg->external_ph_manager && creation->tau < creation->conj_vertex->tau) {
                    return -1.;
                }
                flips.push_back(creation);
                (manager == cfg->internal_ph_manager ? to_external : to_internal) += 1;
            }
        }
    }
    const int new_internal {cfg->internal_ph_manager->current_length + 2 * (to_internal - to_external)};
    const int new_external {cfg->external_ph_manager->current_length + 2 * (to_external - to_internal)};
    if (new_internal > cfg->internal_ph_manager->max_length || new_external > cfg->external_ph_manager->max_length) {
        return -1.;
    }
    const bool snap {new_external == 0};    // the ends must then carry exactly p

    // every segment staged from its cached state, then restaged where it changes
    staged.clear();
    for (const Vertex * v : order) { staged.push_back(segmentOf(v)); }

    // the new head copies the segment that contains delta (v_j, or the old head if j = 0); the last segment ends at
    // the tail; both carry exactly p without external lines
    head_new = segmentOf(j > 0 ? order[n - 1] : head);
    head_new.vertex_wf_component = Eigen::Matrix3d::Identity();
    if (snap) {
        setToP(head_new, cfg->p_ext);
        staged[n - 1].k = head_new.k;
        staged[n - 1].eff_masses = head_new.eff_masses;
        staged[n - 1].baseWF = head_new.baseWF;
    }

    // overlaps: v_1 (at m = n - j) after the old head segment merged into its new predecessor (v_n, or the new head if
    // j = n), whose basis it must now start from; with snapped ends also the first segment after the head and the last
    const auto predecessorBasis {[&](std::size_t i) -> const Eigen::Matrix3d & {
        return i == 0 ? head_new.baseWF : staged[i - 1].baseWF;
    }};
    const std::size_t m {n - j};
    if (j > 0) {
        staged[m].vertex_wf_component = Coupling::LKOverlap::computeMatrix(predecessorBasis(m), staged[m].baseWF);
    }
    if (snap) {
        staged[0].vertex_wf_component = Coupling::LKOverlap::computeMatrix(head_new.baseWF, staged[0].baseWF);
        if (n > 1) {
            staged[n - 1].vertex_wf_component = Coupling::LKOverlap::computeMatrix(staged[n - 2].baseWF, staged[n - 1].baseWF);
        }
    }

    // every action from its new duration, S' and the new trace, head to tail (as computeLeftSide builds it)
    setAction(head_new, new_tau[0]);
    double S_new {head_new.action_shift};
    Eigen::Matrix3d product {head_new.el_prop_action.diagonal().asDiagonal()};
    for (std::size_t i {0}; i < n; ++i) {
        weight::ProposedVertexWeight & seg {staged[i]};
        setAction(seg, (i + 1 < n ? new_tau[i + 1] : tau_D) - new_tau[i]);
        S_new += seg.action_shift;
        product = product * seg.vertex_wf_component * seg.el_prop_action.diagonal().asDiagonal();
    }

    return sign.take(std::exp(-(S_new - cfg->logWeightScale())) * product.trace() / head->right_component.trace());
}

void cyc_shift_update::accept(){
    Vertex * const head {cfg->diagram_head};
    Vertex * const tail {cfg->diagram_tail};
    const double tau_D {tail->tau};
    const std::size_t n {order.size()};

    // relink head -> order -> tail with the new times
    head->next = order[0];
    order[0]->prev = head;
    head->tau_next = new_tau[0];
    for (std::size_t i {0}; i < n; ++i) {
        order[i]->tau = new_tau[i];
        if (i + 1 < n) {
            order[i]->next = order[i + 1];
            order[i + 1]->prev = order[i];
            order[i]->tau_next = new_tau[i + 1];
        }
        else {
            order[i]->next = tail;
            tail->prev = order[i];
            order[i]->tau_next = tau_D;
        }
    }

    // the staged segments
    const auto commit {[](Vertex * v, const weight::ProposedVertexWeight & seg){
        v->k = seg.k;
        v->eff_masses = seg.eff_masses;
        v->baseWF = seg.baseWF;
        v->vertex_wf_component = seg.vertex_wf_component;
        v->el_prop_action = seg.el_prop_action;
        v->action_shift = seg.action_shift;
    }};
    commit(head, head_new);
    for (std::size_t i {0}; i < n; ++i) { commit(order[i], staged[i]); }

    // the lines crossing delta switch manager and type (the emission vertex stays the emission vertex); their
    // propagator is the same e^{-omega l}, recomputed with the new convention. All removals first: a manager that is
    // full before the shift may only take a line once the lines leaving it are gone (addVertexPointers refuses
    // silently beyond capacity; attempt() checked the final counts)
    for (Vertex * creation : flips) {
        VertexPointerManager * from {std::abs(creation->type) == 1 ? cfg->internal_ph_manager : cfg->external_ph_manager};
        VertexPointer * slot {from->findPointer(creation)};
        from->removeVertexPointers(*slot, *slot->conjugated);
    }
    for (Vertex * creation : flips) {
        Vertex * annihilation {creation->conj_vertex};
        const bool was_internal {std::abs(creation->type) == 1};
        creation->type = was_internal ? 2 : 1;
        annihilation->type = was_internal ? -2 : -1;
        (was_internal ? cfg->external_ph_manager : cfg->internal_ph_manager)->addVertexPointers(creation, annihilation);
        was_internal ? creation->computeExternalPhPropAction(tau_D) : creation->computeInternalPhPropAction();
    }

    weight::LKMatrix::computeRightSide(head, tail);
    weight::LKMatrix::computeLeftSide(tail, head);

    sign.accepted(cfg);
}
