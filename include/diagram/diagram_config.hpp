#ifndef DIAGRAM_CONFIG_HPP
#define DIAGRAM_CONFIG_HPP

#include <cassert>
#include <array>
#include <cstdint>
#include "diagram/vertex.hpp"
#include "diagram/vertex_manager.hpp"
#include "diagram/phonon_manager.hpp"

struct diagram_cfg {
    Vertex * vertex_pool {nullptr}; // base of the new[]-allocated pool, kept only for cleanup
    Vertex * free_stack {nullptr};  // current head of the still-unused portion of the pool
    Vertex * diagram_head {nullptr};
    Vertex * diagram_tail {nullptr};

    VertexPointerManager * internal_ph_manager {nullptr};
    VertexPointerManager * external_ph_manager {nullptr};
    PhononModeManager * phonon_mode_manager {nullptr};

    const int max_order_int {0};
    const int max_order_ext {0};
    const int max_vertices {0}; // = max_order_int + max_order_ext + 2, computed once here so
                                 // every consumer reads the same bound instead of re-deriving it

    const double tau_max {50.};
    const double chem_pot {-1.};

    // The external momentum p. With no external phonon line the head and the last segment (diagram_tail->prev) carry
    // exactly p, bitwise, and the basis diagonalizeLKHamiltonian(p): the trace closes without an overlap between
    // them, which is exact only if their bases coincide, and on a symmetry plane of p (a zero component) the LK sign
    // gauge would flip for a rounding residual such as (p - w) + w. diagram_builder::assignMomenta and rm_external_ph
    // (removing the last external line) restore it; the sanitizer checks it (ends_not_at_p).
    const std::array<double, 3> p_ext {0., 0., 0.};

    // true when the ends must carry exactly p: no external phonon line
    bool endsAtP() const;

    double current_tau_length {1.};

    // Sign of the current diagram, sign(diagram_head->right_component.trace()) (every other factor of
    // the weight is positive). The updates return |ratio| and multiply it by the sign of their ratio
    // on accept (SignCounter, utils/sign_counter.hpp); the order-0 start is positive.
    int current_sign {1};
    // MC steps that ended on a negative diagram; positives = steps - n_negative. Incremented by
    // countSign(), to be called once per step, e.g. from simplemc's run loop:
    //     simplemc::run_callbacks{ .on_step = [&](const auto &){ cfg.countSign(); } }
    std::uint64_t n_negative {0};

    void countSign() { if (current_sign < 0) { ++n_negative; } }

    // Incremented on every accepted update (SignCounter::accepted, which all of them call): two equal values mean the
    // same diagram, so per-configuration work can be shared between estimators (lk_derivatives::product_cache). Code
    // that changes the diagram outside the updates (builder, checkpoint load, tests) does not bump it.
    std::uint64_t generation {0};

    // S = sum of the segments' action shifts: the diagram's full electronic trace is
    // diagram_head->right_component.trace() * e^{-S} (the cache holds band-normalised actions). O(N);
    // for tests and diagnostics - the updates only ever need differences of S over the segments they change.
    double logWeightScale() const {
        double S {0.};
        for (const Vertex * v {diagram_head}; v != diagram_tail; v = v->next) { S += v->action_shift; }
        return S;
    }

    diagram_cfg(
            std::array<double, 3> k_init = {0, 0, 0},
            double tau_max = 50.0,
            double chem_pot = -1.0,
            VertexPointerManager * internal_ph_manager = nullptr,
            VertexPointerManager * external_ph_manager = nullptr,
            PhononModeManager * phonon_mode_manager = nullptr
        );
    ~diagram_cfg();

    // vertex_pool is uniquely owned (delete[]'d in the destructor), so copying would
    // double-free; only moving it out is allowed. max_order_int/max_order_ext/tau_max/
    // chem_pot are const, so a move-assignment operator can't reinitialize them - only
    // move-construction is meaningful here.
    diagram_cfg(const diagram_cfg&) = delete;
    diagram_cfg& operator=(const diagram_cfg&) = delete;
    diagram_cfg& operator=(diagram_cfg&&) = delete;

    diagram_cfg(diagram_cfg&& other) noexcept;

    // true iff tau lies strictly inside the segment [seg->tau, seg->tau_next]: no tie with either vertex.
    // Comparisons between doubles are exact, so this needs no tolerance: a new time passing it leaves both
    // new segments at least one ulp long, with exactly computed (Sterbenz) positive durations. In the
    // negated-comparison sense a NaN tau is never inside.
    static bool strictlyInside(const Vertex * seg, double tau) { return seg->tau < tau && tau < seg->tau_next; }

    // The two searches below return the segment with seg->tau <= tau <= seg->tau_next: ties with either
    // end are possible, so every caller placing a new vertex must check strictlyInside afterwards.
    Vertex * findPositionFromLeft(Vertex * left_most, const double tau_pos_to_find){
        assert(left_most !=  nullptr);
        assert(tau_pos_to_find > 0);

        if(tau_pos_to_find < left_most->tau){
            return nullptr;
        }

        Vertex * ptr {left_most};

        while (tau_pos_to_find > ptr->tau_next) {
            ptr = ptr->next;
            assert(ptr != nullptr);
        }
        return ptr;
    }

    Vertex * findPositionFromRight(Vertex * right_most, const double tau_pos_to_find){
        assert(right_most != nullptr);
        assert(tau_pos_to_find > 0);

        if(tau_pos_to_find > right_most->tau_next){
            return nullptr;
        }

        Vertex * ptr {right_most};

        while (tau_pos_to_find < ptr->tau) {
            ptr = ptr->prev;
            assert(ptr != nullptr);
        }
        return ptr;
    }

    Vertex * drawVertexFromPool(){
        assert(free_stack != nullptr);
        Vertex * vertex_to_draw {free_stack};
        free_stack = free_stack->next;
        if (free_stack != nullptr) {
            free_stack->prev = nullptr;
        }
        vertex_to_draw->next = nullptr;
        return vertex_to_draw;
    }

    void addVertex(Vertex * vertex_to_add, Vertex * vertex_to_l){
        assert(vertex_to_add != nullptr);
        assert(vertex_to_l != nullptr);

        Vertex * vertex_to_r {vertex_to_l->next};
        assert(vertex_to_r != nullptr);

        vertex_to_r->prev = nullptr;
        vertex_to_l->next = nullptr;
        vertex_to_add->prev = vertex_to_l;
        vertex_to_l->next = vertex_to_add;
        vertex_to_add->next = vertex_to_r;
        vertex_to_r->prev = vertex_to_add;
    }
    
    Vertex * removeVertex(Vertex * vertex_to_rm){
        assert(vertex_to_rm != nullptr);

        Vertex * vertex_to_l {vertex_to_rm->prev};
        assert(vertex_to_l != nullptr);
        Vertex * vertex_to_r {vertex_to_rm->next};
        assert(vertex_to_r != nullptr);
        
        vertex_to_l->next = vertex_to_r;
        vertex_to_r->prev = vertex_to_l;

        vertex_to_rm->prev = nullptr;
        vertex_to_rm->next = nullptr;

        return vertex_to_rm;
    }
    
    void addVertexToPool(Vertex * vertex_to_pool){
        assert(vertex_to_pool != nullptr);
        assert(vertex_to_pool->prev == nullptr);
        assert(vertex_to_pool->next == nullptr);

        vertex_to_pool->next = free_stack;
        if (free_stack != nullptr) {
            free_stack->prev = vertex_to_pool;
        }
        free_stack = vertex_to_pool;
    }
};

#endif // !DIAGRAM_CONFIG_HPP
