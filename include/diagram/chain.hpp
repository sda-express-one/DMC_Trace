#ifndef CHAIN_HPP
#define CHAIN_HPP

#include <simplemc/random/xoshiro256.hpp>
#include "diagram/diagram_config.hpp"
#include "diagram/phonon_manager.hpp"
#include "diagram/vertex_manager.hpp"
#include "io/run_input.hpp"

// One Markov chain's state, as diagramc runs it on every MPI rank: its random number generator, the vertex pools,
// the phonon modes and the diagram configuration built from the input. Shared by diagramc (src/main.cpp) and the
// tools that drive chains themselves (tests/tools/mixing_trace.cpp), so both start from the same diagrams.
//
// Members in construction order (the managers and the config point at the members before them). A Chain is never
// copied or moved, since the updates and the estimators keep pointers to cfg.
struct Chain {
    simplemc::xoshiro256ss rng;
    VertexPointerManager internal;
    VertexPointerManager external;
    PhononModeManager modes;
    diagram_cfg cfg;

    // the rng is seeded from in.rng.seed and the rank (simplemc::seed_rng): one independent stream per chain
    Chain(const run_input & in, int rank);

    Chain(const Chain &) = delete;
    Chain & operator=(const Chain &) = delete;
};

// The starting diagram, of length diagram.tau_D_start: even ranks the bare propagator, odd ranks a random diagram
// (if start.random_start), so that the chains approach the target distribution from both sides. Throws if the
// diagram is not clean (a random start is drawn with its own generator, seeded from the rank and in.rng.seed).
void startChain(Chain & c, const run_input & in, int rank);

#endif // !CHAIN_HPP
