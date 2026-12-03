#ifndef LK_DERIVATIVES_HPP
#define LK_DERIVATIVES_HPP

#include <array>
#include <cstdint>
#include <Eigen/Core>
#include "diagram/diagram_config.hpp"
#include "diagram/vertex.hpp"

// Derivatives of a diagram's electronic product with respect to a uniform shift d of every segment's momentum
// (latex_notes/eff_mass_lk_estimator.tex, Secs. 2-4). Shifting the total momentum p -> p + d at fixed phonon momenta
// shifts every segment, external lines included, and leaves the couplings and phonon propagators unchanged, so
//     W(p + d) = W_ph tr P(d),   P(d) = E_1 ... E_N,   E_i = e^{-dtau_i H(k_i + d)},
// in the orbital basis, time-ordered from the head. H is quadratic in k, so H(k + d) = H(k) + d_a V_a(k) +
// d_a d_b K_ab / 2 exactly, and the segment derivatives are the Duhamel integrals, elementary in the segment's band
// basis (U = baseWF, energies eps_n):
//     (U^T D_a U)_nm  = -dtau (U^T V_a U)_nm phi1(x_n, x_m),
//     (U^T D_ab U)_nm = -dtau (U^T K_ab U)_nm phi1(x_n, x_m)
//                       + dtau^2 sum_l [(V~_a)_nl (V~_b)_lm + (V~_b)_nl (V~_a)_lm] phi2(x_n, x_l, x_m),
// x_n = dtau eps_n, with phi1, phi2 the divided differences of e^{-x} (phi1 up to a sign). Everything is evaluated with
// the shifted arguments x_n - x_min, i.e. divided by the segment's e^{-action_shift}, exactly as el_prop_action: the
// common factor e^{-S} of P, P_a, P_ab cancels in every ratio. The matrices are returned in the ORBITAL basis, which
// makes them independent of the band gauge (also inside degenerate subspaces, where phi is constant on the block).
//
// The product derivatives follow from one forward pass (Eq. recursion of the note):
//     P_ab <- P_ab E + P_a D_b + P_b D_a + P D_ab,   P_a <- P_a E + P D_a,   P <- P E.
// Symmetric pairs ab are indexed as in eff_mass: xx yy zz xy xz yz.
namespace lk_derivatives {

inline constexpr std::array<std::array<int, 2>, 6> pairs {{{0,0}, {1,1}, {2,2}, {0,1}, {0,2}, {1,2}}};

// index of the pair (a, b) in `pairs`, either order
inline constexpr int pairIndex(int a, int b){
    if (a > b) { const int t {a}; a = b; b = t; }
    return a == b ? a : (a == 0 ? 2 + b : 5);
}

// H_LK(k) in the orbital basis, its momentum derivative V_a(k) and its (constant) second derivative K_ab, from the LK
// parameters currently set in weight::LKMatrix
Eigen::Matrix3d hamiltonian(const std::array<double, 3> & k);
Eigen::Matrix3d velocity(const std::array<double, 3> & k, int a);
Eigen::Matrix3d curvature(int a, int b);

// phi1(x, y) = (e^{-y} - e^{-x}) / (x - y), phi1(x, x) = e^{-x};
// phi2(x, y, z) = the second divided difference of e^{-x}, phi2(x, x, x) = e^{-x} / 2. Both symmetric, positive,
// accurate for close or equal arguments (expm1, and a Taylor series around the mean when all three are close).
double phi1(double x, double y);
double phi2(double x, double y, double z);

// one segment: E = e^{-dtau H} and its first and second derivatives, orbital basis, divided by e^{-dtau eps_min}
struct segment {
    Eigen::Matrix3d E;
    std::array<Eigen::Matrix3d, 3> Da;
    std::array<Eigen::Matrix3d, 6> Dab;
};
// from the momentum, the band basis (columns: eigenvectors), the band energies (same order) and the duration
segment segmentDerivatives(const std::array<double, 3> & k, const Eigen::Matrix3d & U,
                           const std::array<double, 3> & energies, double duration);
// from a vertex's cached state: k, baseWF, electronEnergy(), tau_next - tau
segment segmentDerivatives(const Vertex & v);

// the whole diagram: P and its derivatives, orbital basis, without the factor e^{-S}. tr P equals
// diagram_head->right_component.trace() up to rounding (the cache is in the band basis; the ends share k).
struct product {
    Eigen::Matrix3d P;
    std::array<Eigen::Matrix3d, 3> Pa;
    std::array<Eigen::Matrix3d, 6> Pab;
};
product productDerivatives(const diagram_cfg & cfg);

// productDerivatives of the current configuration, computed once per configuration and shared between the estimators
// that need it (eff_mass_lk and lk_params): valid while the diagram and diagram_cfg::generation are unchanged. Only for
// diagrams changed through the updates; after a direct change call invalidate().
class product_cache {
public:
    const product & get(const diagram_cfg & cfg){
        if (!valid || owner != &cfg || generation != cfg.generation) {
            value = productDerivatives(cfg);
            owner = &cfg;
            generation = cfg.generation;
            valid = true;
            ++n_computed;
        }
        else { ++n_hits; }
        return value;
    }
    void invalidate(){ valid = false; }

    std::uint64_t n_computed {0};
    std::uint64_t n_hits {0};

private:
    product value;
    const diagram_cfg * owner {nullptr};
    std::uint64_t generation {0};
    bool valid {false};
};

} // namespace lk_derivatives

#endif // !LK_DERIVATIVES_HPP
