// Spherical shell geometry for the ICDR kernel.
//
// V_i     = 4*pi/3 * (r_{i+1}^3 - r_i^3)
// A_face  = 4*pi*r_face^2
// r_cent  = volume centroid of the shell (used as the finite-volume node)
//
// The centre face has zero area by construction, which is the discretised form
// of the symmetry condition at r = 0.  A fictitious central sink would require a
// non-zero area there, so it cannot be introduced by accident.

#include <cmath>

#include "icdr_internal.h"

namespace icdr {

int build_geometry(int n_shells, const double* face_radii_m, ShellGeometry& out) {
    if (n_shells < 1 || face_radii_m == nullptr) {
        return ICDR_ERR_ARGUMENT;
    }
    const int face_count = n_shells + 1;
    out.face_radii.assign(face_radii_m, face_radii_m + face_count);

    if (!std::isfinite(out.face_radii[0]) || std::fabs(out.face_radii[0]) > 0.0) {
        return ICDR_ERR_GEOMETRY;  // face 0 must be the centre
    }
    for (int i = 0; i < face_count; ++i) {
        if (!std::isfinite(out.face_radii[i]) || out.face_radii[i] < 0.0) {
            return ICDR_ERR_GEOMETRY;
        }
        if (i > 0 && !(out.face_radii[i] > out.face_radii[i - 1])) {
            return ICDR_ERR_GEOMETRY;
        }
    }

    out.volume.resize(n_shells);
    out.centroid.resize(n_shells);
    out.face_area.resize(face_count);
    out.face_area[0] = 0.0;
    for (int f = 1; f < face_count; ++f) {
        out.face_area[f] = 4.0 * kPi * out.face_radii[f] * out.face_radii[f];
    }

    double total = 0.0;
    for (int i = 0; i < n_shells; ++i) {
        const double r_in = out.face_radii[i];
        const double r_out = out.face_radii[i + 1];
        const double r_in3 = r_in * r_in * r_in;
        const double r_out3 = r_out * r_out * r_out;
        out.volume[i] = 4.0 * kPi / 3.0 * (r_out3 - r_in3);
        // Volume centroid of a spherical shell: (3/4)(r_o^4 - r_i^4)/(r_o^3 - r_i^3).
        const double r_out4 = r_out3 * r_out;
        const double r_in4 = r_in3 * r_in;
        out.centroid[i] = 0.75 * (r_out4 - r_in4) / (r_out3 - r_in3);
        total += out.volume[i];
    }

    const double r_outer = out.face_radii[n_shells];
    const double exact = 4.0 * kPi / 3.0 * r_outer * r_outer * r_outer;
    const double tolerance = 1.0e-12 * std::fmax(exact, 1.0);
    if (std::fabs(total - exact) > tolerance) {
        return ICDR_ERR_GEOMETRY;  // shells must partition the sphere exactly
    }
    return ICDR_OK;
}

}  // namespace icdr
