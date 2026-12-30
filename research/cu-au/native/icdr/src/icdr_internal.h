// Internal declarations shared by the ICDR kernel translation units.
#ifndef ICDR_INTERNAL_H
#define ICDR_INTERNAL_H

#include <vector>

#include "icdr.h"

namespace icdr {

constexpr double kPi = 3.141592653589793238462643383279502884;

struct ShellGeometry {
    std::vector<double> face_radii;   // n+1 faces, face 0 at the centre
    std::vector<double> volume;       // n shell volumes (m3)
    std::vector<double> face_area;    // n+1 face areas (m2), face 0 area = 0
    std::vector<double> centroid;     // n volume centroids (m)
};

// Build and validate spherical shell geometry.  Returns ICDR_ERR_GEOMETRY on
// non-monotonic or non-finite radii, ICDR_ERR_ARGUMENT on bad sizes.
int build_geometry(int n_shells, const double* face_radii_m, ShellGeometry& out);

}  // namespace icdr

struct icdr_context {
    icdr::ShellGeometry geometry;
    int n_elements = 0;
    std::vector<double> porosity;          // n
    std::vector<double> water_mass_kg;     // n
    std::vector<double> totals;            // n * n_elements, mol/kgw (cell-major)
    std::vector<double> initial_inventory; // n_elements, mol
    std::vector<double> cumulative_out;    // n_elements, mol (positive = lost)
    std::vector<double> cumulative_in;     // n_elements, mol
    // Reaction source for the *next* step only: n * n_elements, mol (cell-major).
    // Nonzero entries represent material dissolved (positive) or precipitated
    // (negative) inside the cell during the step, so the transport solve sees the
    // reaction supply instead of being applied after it (operator splitting).
    std::vector<double> source_mol;
    double d_eff_m2_per_s = 0.0;
    double interfacial_k_m_per_s = 0.0;  // <= 0 disables interfacial resistance
    int boundary_mode = ICDR_BOUNDARY_CLOSED;
    std::vector<double> bath_totals;       // n_elements, mol/kgw
    double bath_water_kg = 0.0;
    double bath_volume_m3 = 0.0;
    double max_relative_drift = 0.0;
    bool elements_configured = false;
    bool boundary_configured = false;
};

#endif  // ICDR_INTERNAL_H
