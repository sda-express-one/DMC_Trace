#include "measurements/lk_derivatives.hpp"
#include <algorithm>
#include <cmath>
#include "comp_method/weight_computation.hpp"

namespace lk_derivatives {

Eigen::Matrix3d hamiltonian(const std::array<double, 3> & k){
    const double A {weight::LKMatrix::A_LK}, B {weight::LKMatrix::B_LK}, C {weight::LKMatrix::C_LK};
    const double k2 {k[0]*k[0] + k[1]*k[1] + k[2]*k[2]};
    Eigen::Matrix3d H;
    for (int i {0}; i < 3; ++i) {
        for (int j {0}; j < 3; ++j) {
            H(i, j) = i == j ? A * k[i] * k[i] + B * (k2 - k[i] * k[i]) : C * k[i] * k[j];
        }
    }
    return H;
}

Eigen::Matrix3d velocity(const std::array<double, 3> & k, int a){
    const double A {weight::LKMatrix::A_LK}, B {weight::LKMatrix::B_LK}, C {weight::LKMatrix::C_LK};
    Eigen::Matrix3d V;
    for (int i {0}; i < 3; ++i) {
        for (int j {0}; j < 3; ++j) {
            V(i, j) = i == j ? 2. * k[a] * (i == a ? A : B)
                             : C * ((i == a ? k[j] : 0.) + (j == a ? k[i] : 0.));
        }
    }
    return V;
}

Eigen::Matrix3d curvature(int a, int b){
    const double A {weight::LKMatrix::A_LK}, B {weight::LKMatrix::B_LK}, C {weight::LKMatrix::C_LK};
    Eigen::Matrix3d K;
    for (int i {0}; i < 3; ++i) {
        for (int j {0}; j < 3; ++j) {
            K(i, j) = i == j ? (a == b ? 2. * (i == a ? A : B) : 0.)
                             : C * ((i == a && j == b) || (i == b && j == a) ? 1. : 0.);
        }
    }
    return K;
}

namespace {
    // first divided difference of e^{-x} for u <= v: (e^{-u} - e^{-v}) / (u - v) = e^{-u} expm1(-(v - u)) / (v - u)
    // (negative); the factored form keeps every digit when v - u is small and never overflows
    double dd1(double u, double v){
        const double h {v - u};
        return h == 0. ? -std::exp(-u) : std::exp(-u) * std::expm1(-h) / h;
    }
}

double phi1(double x, double y){
    return x <= y ? -dd1(x, y) : -dd1(y, x);
}

double phi2(double x, double y, double z){
    double s[3] {x, y, z};
    std::sort(s, s + 3);
    const double spread {s[2] - s[0]};
    if (spread >= 0.1) {
        // f[x0, x1, x2] = (f[x1, x2] - f[x0, x1]) / (x2 - x0): both terms negative, their difference is spread times
        // the positive result, so at most ~1 digit is lost at the threshold
        return (dd1(s[1], s[2]) - dd1(s[0], s[1])) / spread;
    }
    // all three close: f[x0, x1, x2] = sum_k f^{(k+2)}(m) h_k(delta) / (k+2)!, with delta_i = x_i - m around the
    // mean m and h_k the complete homogeneous symmetric polynomial (h_1 = 0); f^{(j)} = (-1)^j e^{-m}.
    // |delta| < 0.1: the terms fall by > 10x each, 10 of them reach rounding.
    const double m {(s[0] + s[1] + s[2]) / 3.};
    const double d0 {s[0] - m}, d1 {s[1] - m}, d2 {s[2] - m};
    // h_k(d0, d1, d2) = sum_{i=0..k} d0^i h_{k-i}(d1, d2), h_j(d1, d2) = sum_{l=0..j} d1^l d2^{j-l}
    constexpr int K {10};
    double h2[K + 1];                       // h_j(d1, d2)
    for (int j {0}; j <= K; ++j) {
        double sum {0.}, p1 {1.};
        for (int l {0}; l <= j; ++l) { sum += p1 * std::pow(d2, j - l); p1 *= d1; }
        h2[j] = sum;
    }
    double result {0.}, factorial {2.}, sign {1.};
    for (int k {0}; k <= K; ++k) {
        double hk {0.}, p0 {1.};
        for (int i {0}; i <= k; ++i) { hk += p0 * h2[k - i]; p0 *= d0; }
        result += sign * hk / factorial;
        factorial *= static_cast<double>(k + 3);
        sign = -sign;
    }
    return std::exp(-m) * result;
}

segment segmentDerivatives(const std::array<double, 3> & k, const Eigen::Matrix3d & U,
                           const std::array<double, 3> & energies, double duration){
    const double e_min {std::min({energies[0], energies[1], energies[2]})};
    std::array<double, 3> x;
    for (int n {0}; n < 3; ++n) { x[n] = (energies[n] - e_min) * duration; }

    Eigen::Matrix3d f1;
    for (int n {0}; n < 3; ++n) {
        for (int m {n}; m < 3; ++m) { f1(n, m) = f1(m, n) = phi1(x[n], x[m]); }
    }
    double f2[3][3][3];
    for (int n {0}; n < 3; ++n) {                   // n <= l <= m: the 10 distinct triples, phi2 is symmetric
        for (int l {n}; l < 3; ++l) {
            for (int m {l}; m < 3; ++m) {
                const double v {phi2(x[n], x[l], x[m])};
                f2[n][l][m] = f2[n][m][l] = f2[l][n][m] = f2[l][m][n] = f2[m][n][l] = f2[m][l][n] = v;
            }
        }
    }

    std::array<Eigen::Matrix3d, 3> Vt;
    for (int a {0}; a < 3; ++a) { Vt[a] = U.transpose() * velocity(k, a) * U; }

    segment s;
    s.E = U * Eigen::Vector3d(std::exp(-x[0]), std::exp(-x[1]), std::exp(-x[2])).asDiagonal() * U.transpose();
    for (int a {0}; a < 3; ++a) {
        const Eigen::Matrix3d Dt {-duration * Vt[a].cwiseProduct(f1)};
        s.Da[a] = U * Dt * U.transpose();
    }
    for (int c {0}; c < 6; ++c) {
        const int a {pairs[c][0]}, b {pairs[c][1]};
        const Eigen::Matrix3d Kt {U.transpose() * curvature(a, b) * U};
        Eigen::Matrix3d Dt {-duration * Kt.cwiseProduct(f1)};
        for (int n {0}; n < 3; ++n) {
            for (int m {0}; m < 3; ++m) {
                double sum {0.};
                for (int l {0}; l < 3; ++l) {
                    sum += (Vt[a](n, l) * Vt[b](l, m) + Vt[b](n, l) * Vt[a](l, m)) * f2[n][l][m];
                }
                Dt(n, m) += duration * duration * sum;
            }
        }
        s.Dab[c] = U * Dt * U.transpose();
    }
    return s;
}

segment segmentDerivatives(const Vertex & v){
    return segmentDerivatives(v.k, v.baseWF, v.electronEnergy(), v.tau_next - v.tau);
}

product productDerivatives(const diagram_cfg & cfg){
    product r;
    r.P.setIdentity();
    for (auto & m : r.Pa) { m.setZero(); }
    for (auto & m : r.Pab) { m.setZero(); }
    for (const Vertex * v {cfg.diagram_head}; v != cfg.diagram_tail; v = v->next) {
        const segment s {segmentDerivatives(*v)};
        // each line uses the values from before the step: P_ab first, then P_a, then P
        for (int c {0}; c < 6; ++c) {
            const int a {pairs[c][0]}, b {pairs[c][1]};
            r.Pab[c] = r.Pab[c] * s.E + r.Pa[a] * s.Da[b] + r.Pa[b] * s.Da[a] + r.P * s.Dab[c];
        }
        for (int a {0}; a < 3; ++a) { r.Pa[a] = r.Pa[a] * s.E + r.P * s.Da[a]; }
        r.P = r.P * s.E;
    }
    return r;
}

} // namespace lk_derivatives
