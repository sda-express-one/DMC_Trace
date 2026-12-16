#ifndef SCL_MOMENTA_HPP
#define SCL_MOMENTA_HPP

#include <array>
#include <cassert>
#include <simplemc/random/xoshiro256.hpp>
#include <vector>
#include "comp_method/weight_computation.hpp"
#include "diagram/diagram_config.hpp"
#include "utils/sign_counter.hpp"

// Dilates every phonon momentum, w -> lambda w for all N lines (internal and external). The momentum-space twin of
// scl_diagram: it moves the diagram along the ray of its momentum scale in one step, the collective coordinate (polaron
// size) that local moves relax only one line at a time.
//
// The segment momenta. k - p = W is the sum of the phonon momenta crossing the segment's time slice, linear in the w,
// so the dilation gives k' = p + lambda (k - p) on every segment: momentum is conserved at every vertex and the total
// stays p. k' is rebuilt from conservation with the scaled w, not computed from the stored k: k and w agree only up to
// a rounding residual at each vertex, and scaling k would multiply that residual by lambda at every dilation (other
// moves only add to it), so over a run it would grow without bound. A component that is exactly zero in every w stays
// zero, so a segment on a symmetry plane stays on it. Every segment is re-diagonalised (masses, basis, overlap,
// action): at p != 0 k^ rotates; at p = 0 it changes only at rounding level, which a cached basis cannot follow near
// a degeneracy. O(N) diagonalisations per call: about 50 local steps at alpha = 10.
//
// The weight along the ray. With the measure d^3w per line (Jacobian lambda^{3N} of w -> lambda w), the couplings
// |g(w)|^2 ~ 1/|w|^2 per line (lambda^{-2N}) and the phonon propagators unchanged, the target ratio is
//     lambda^N e^{-(S' - S)} T~'/T~,   S = sum_i E_min,i D_i (cfg->logWeightScale()), T~ the band-normalised trace.
// - p = 0 (Gamma proposal): k -> lambda k, the masses depend on k^ only, so S' = s S with s = lambda^2 and the weight in
//   s is s^{N/2 - 1} e^{-S s} T~(s). s is drawn from Gamma(N/2, S); with the proposal densities in u = ln s,
//   q_f = Gamma(s; N/2, S) s and q_r = Gamma(1/s; N/2, S') / s, the ratio lambda^N e^{-(S' - S)} (T~'/T~) q_r/q_f is
//   T~'/T~ wherever S' = s S exactly: for degenerate bands an exact heat bath (ratio 1). The full expression is used,
//   so rounding in S' costs nothing.
// - p != 0 (or force_general in the constructor): S is no longer a lambda^2 law (a term linear in lambda,
//   sum D p.W/m, grows with N; the masses change with k^), so no exact heat bath exists. The proposal is a random walk in u = ln lambda,
//   u ~ Normal(0, c_rw/sqrt(2N)) (1/sqrt(2N): the spread of ln lambda along the ray at p = 0), symmetric in u: the
//   ratio is lambda^N e^{-(S' - S)} T~'/T~.
// Times untouched: valid in fixed-length runs, independent of mu.
struct scl_momenta_update {
    diagram_cfg * const cfg {nullptr};
    simplemc::xoshiro256ss * rng {nullptr};
    SignCounter sign;
    double lambda {1.};                               // the proposed factor, staged by attempt()
    std::vector<std::array<double, 3>> proposed_k;    // new segment momenta, head ... tail->prev
    std::vector<weight::ProposedVertexWeight> staged; // new segments, head ... tail->prev
    // the proposal kind, fixed for the run (p_ext is const): the Gamma heat bath at p = 0, the random walk otherwise
    // or when force_general is set (tests only: the random walk at p = 0 too)
    const bool gamma_proposal {false};

    static constexpr double c_rw {1.5};               // random-walk width in units of 1/sqrt(2N)

    scl_momenta_update(diagram_cfg * cfg, simplemc::xoshiro256ss * rng, bool force_general = false)
        : cfg(cfg), rng(rng),
          gamma_proposal(!force_general && cfg != nullptr
                         && cfg->p_ext[0] == 0. && cfg->p_ext[1] == 0. && cfg->p_ext[2] == 0.)
    {
        assert(cfg != nullptr);
        assert(rng != nullptr);

        proposed_k.reserve(cfg->max_vertices);
        staged.reserve(cfg->max_vertices);
    }

    scl_momenta_update(const scl_momenta_update&) = delete;
    scl_momenta_update& operator=(const scl_momenta_update&) = delete;
    scl_momenta_update& operator=(scl_momenta_update&&) = delete;
    scl_momenta_update(scl_momenta_update&& other) noexcept = default;

    double attempt();

    void accept();

    void reject(){ sign.rejected(cfg); }
};

#endif // !SCL_MOMENTA_HPP
