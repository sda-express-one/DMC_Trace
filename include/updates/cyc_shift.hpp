#ifndef CYC_SHIFT_HPP
#define CYC_SHIFT_HPP

#include <cassert>
#include <random>
#include <simplemc/random/xoshiro256.hpp>
#include <vector>
#include "comp_method/weight_computation.hpp"
#include "diagram/diagram_config.hpp"
#include "utils/sign_counter.hpp"

// Cyclic shift of the time origin. The diagrams sample G = Tr_{P=p} e^{-tau_D H}, a trace over electron and phonons at
// fixed total momentum p: at every time slice k(tau) + sum of the w of the lines crossing tau = p (the head carries
// p - sum_ext w). Moving the cut from tau = 0 to any slice delta therefore gives another diagram of the same weight:
// the 3x3 orbital trace is cyclic, S = sum E_min Delta tau and every segment momentum are unchanged, the couplings are
// unchanged, and a line of forward length l (creation to annihilation, around the circle) has the propagator
// e^{-omega l} whether it is internal or external (Vertex::computeExternalPhPropAction). The lines that cross delta
// switch between internal and external (types +-1 <-> +-2, the emission vertex stays the emission vertex), so n_ext
// becomes "the lines crossing a random slice" in one step: the move targets the slow boundary-phonon mode.
//
// Proposal: delta uniform in (0, tau_D), every time tau -> tau - delta (tau > delta) or tau + (tau_D - delta). The
// reverse move is tau_D - delta with the same density: symmetric, no proposal factor. The ratio is 1 in exact
// arithmetic; it is computed anyway, e^{-(S' - S)} T~'/T~ from the staged segments, so rounding and the band gauge are
// accounted for exactly.
//
// The vertices v_1 ... v_n (head and tail excluded), j = #{tau < delta}; the new order is v_{j+1} ... v_n v_1 ... v_j.
// Segments (each belongs to its start vertex):
// - the new head copies the segment containing delta (v_j, or the old head if j = 0): k, masses, basis, bitwise;
// - the old head segment disappears into the segment before v_1 in the new order (v_n, or the new head if j = n),
//   whose momentum equals the old head's up to rounding; v_1's overlap is recomputed from that segment's basis;
// - the last segment (v_j, or v_n if j = 0) ends at the tail;
// - without external lines after the shift the ends must carry exactly p (diagram_cfg::endsAtP): the new head and
//   the last segment are then set to p_ext and re-diagonalised, with their adjacent overlaps.
// Every segment's action is restaged from its new duration: the endpoints of the other segments shift together, but
// the rounded difference of the shifted times differs from the cached duration by an ulp, which a high-energy segment
// turns into a relative action error of 1e-9 (O(N) exponentials). Impossible (-1): no vertices, delta on a vertex time, new times not
// strictly increasing in (0, tau_D) after rounding, a manager over capacity (so max_external_lines caps hold), or delta
// between the vertices of a winding external line (created before it is annihilated, length tau_D - tau_c + tau_a >
// tau_D): the new cut would cross it twice. That condition is symmetric under the reverse shift.
// Times only move cyclically and tau_D is unchanged: valid in fixed-length runs, independent of mu.
struct cyc_shift_update {
    diagram_cfg * const cfg {nullptr};
    simplemc::xoshiro256ss * rng {nullptr};
    mutable std::uniform_real_distribution<double> std_unif {0., 1.};
    SignCounter sign;

    // staged by attempt(), consumed by accept()
    std::vector<Vertex *> order;          // v_{j+1} ... v_n v_1 ... v_j
    std::vector<double> new_tau;          // their new times, same order
    std::vector<Vertex *> flips;          // creation vertex of every line that switches internal <-> external
    weight::ProposedVertexWeight head_new;
    std::vector<weight::ProposedVertexWeight> staged;   // the segment of every vertex of `order`, same order

    cyc_shift_update(diagram_cfg * cfg, simplemc::xoshiro256ss * rng)
        : cfg(cfg), rng(rng)
    {
        assert(cfg != nullptr);
        assert(rng != nullptr);

        order.reserve(cfg->max_vertices);
        new_tau.reserve(cfg->max_vertices);
        flips.reserve(cfg->max_vertices);
        staged.reserve(cfg->max_vertices);
    }

    cyc_shift_update(const cyc_shift_update&) = delete;
    cyc_shift_update& operator=(const cyc_shift_update&) = delete;
    cyc_shift_update& operator=(cyc_shift_update&&) = delete;
    cyc_shift_update(cyc_shift_update&& other) noexcept = default;

    double attempt();

    void accept();

    void reject(){ sign.rejected(cfg); }
};

#endif // !CYC_SHIFT_HPP
