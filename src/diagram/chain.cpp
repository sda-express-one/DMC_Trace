#include "diagram/chain.hpp"
#include <cmath>
#include <stdexcept>
#include <string>
#include <simplemc/random/seed_rng.hpp>
#include "diagram/diagram_builder.hpp"

Chain::Chain(const run_input & in, int rank)
    : rng(),
      internal(2 * in.diagram.max_internal_lines, &rng),
      external(2 * in.diagram.max_external_lines, &rng),
      modes(static_cast<int>(in.model.ph_energy.size()), in.phononModes(), &rng),
      cfg(in.diagram.p, in.diagram.tau_max, in.diagram.mu, &internal, &external, &modes)
{
    simplemc::seed_rng(rng, rank, in.rng.seed);
}

void startChain(Chain & c, const run_input & in, int rank){
    const double tau_D {in.diagram.tau_D_start};
    if (in.start.random_start && rank % 2 == 1) {
        simplemc::xoshiro256ss builder;
        simplemc::seed_rng(builder, rank, in.rng.seed ^ 0x5bd1e9955bd1e995ULL);
        const numerical::SanitizeReport rep {diagram_builder::randomDiagram(c.cfg, builder, in.diagram.p, tau_D,
                                                                            in.randomDiagramSpec())};
        const double trace {c.cfg.diagram_head->right_component.trace()};
        if (!rep.clean() || !std::isfinite(trace) || trace == 0.) {
            throw std::runtime_error("rank " + std::to_string(rank) + ": no usable random start diagram (narrow the start ranges)");
        }
    }
    else {
        diagram_builder::reset(c.cfg, tau_D);
        diagram_builder::assignMomenta(c.cfg, in.diagram.p);
        if (!diagram_builder::finalize(c.cfg).clean()) {
            throw std::runtime_error("rank " + std::to_string(rank) + ": the bare propagator is not a clean diagram");
        }
    }
}
