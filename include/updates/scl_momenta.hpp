#ifndef SCL_MOMENTA_HPP
#define SCL_MOMENTA_HPP

#include <array>
#include <cassert>
#include <simplemc/random/xoshiro256.hpp>
#include <vector>
#include "diagram/diagram_config.hpp"
#include "utils/sign_counter.hpp"

// Dilates every phonon momentum, w -> lambda w for all N lines (internal and external), at p = 0. The momentum-space
// twin of scl_diagram: it moves the diagram along the ray of its momentum scale in one step, the collective
// coordinate (polaron size) that local moves relax only one line at a time.
//
// At p = 0 every segment momentum is a sum of phonon momenta, so k -> lambda k on every segment, and the directions
// k^ do not change: the band masses (functions of k^ only), the bases and the overlaps stay, and the band energies
// E_n = k^2/(2 m_n) scale by s = lambda^2. Along the ray, with the measure d^3w per line (lambda^{3N-1} dlambda), the
// couplings |g(w)|^2 ~ 1/|w|^2 per line (lambda^{-2N}) and the phonon propagators unchanged, the weight in s is
//     s^{N/2 - 1} e^{-S s} T~(s),   S = sum_i E_min,i D_i (cfg->logWeightScale(), the band-normalisation shifts),
// T~ the band-normalised trace. s' is drawn from Gamma(N/2, S), that scalar part exactly; the proposal does not depend
// on the current point of the ray, so everything but T~ cancels and the ratio is T~(s')/T~(1). For degenerate bands
// T~ does not depend on s: the move is then an exact heat bath (ratio 1).
//
// Invariants: p = 0 (validated by run_input: at p != 0, k = p + lambda W changes direction); times untouched, so it
// is valid in fixed-length runs and does not involve mu. Multiplying every component by one factor keeps exactly-zero
// and equal components so, hence a segment on a symmetry plane stays on it bitwise.
struct scl_momenta_update {
    diagram_cfg * const cfg {nullptr};
    simplemc::xoshiro256ss * rng {nullptr};
    SignCounter sign;
    double lambda {1.};                               // the proposed factor, staged by attempt()
    std::vector<std::array<double, 3>> proposed_k;    // new segment momenta, head ... tail

    scl_momenta_update(diagram_cfg * cfg, simplemc::xoshiro256ss * rng)
        : cfg(cfg), rng(rng)
    {
        assert(cfg != nullptr);
        assert(rng != nullptr);

        proposed_k.reserve(cfg->max_vertices);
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
