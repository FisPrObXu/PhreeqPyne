// C++ self-test for the ICDR geometry/ledger/diffusion closure.
//
// It exercises the kernel through the public C API only, so the same checks can
// be replayed from Python.  Exit code 0 means every assertion passed.

#include <cmath>
#include <cstdio>
#include <vector>

#include "icdr.h"

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

bool close(double a, double b, double rel, double abs_tol = 0.0) {
    const double scale = std::fmax(std::fabs(a), std::fabs(b));
    return std::fabs(a - b) <= std::fmax(abs_tol, rel * scale);
}

}  // namespace

int main() {
    const int shells = 8;
    const double radius = 1.0e-3;  // 1 mm particle
    std::vector<double> faces(shells + 1);
    for (int i = 0; i <= shells; ++i) {
        faces[i] = radius * static_cast<double>(i) / shells;
    }

    icdr_context* ctx = icdr_create(shells, faces.data());
    check(ctx != nullptr, "context creation");
    if (ctx == nullptr) {
        return 1;
    }

    check(icdr_shell_count(ctx) == shells, "shell count");

    std::vector<double> volumes(shells);
    std::vector<double> areas(shells + 1);
    check(icdr_get_shell_volumes(ctx, volumes.data()) == ICDR_OK, "shell volumes");
    check(icdr_get_face_areas(ctx, areas.data()) == ICDR_OK, "face areas");

    double sum = 0.0;
    for (double value : volumes) {
        sum += value;
    }
    const double exact = 4.0 / 3.0 * 3.14159265358979323846 * radius * radius * radius;
    check(close(sum, exact, 1e-12), "shell volumes sum to the sphere volume");
    check(areas[0] == 0.0, "centre face has zero area");

    // ---- closed finite-bath diffusion ------------------------------------
    check(icdr_configure_elements(ctx, 2) == ICDR_OK, "configure elements");
    std::vector<double> porosity(shells, 0.2);
    std::vector<double> water(shells);
    for (int i = 0; i < shells; ++i) {
        water[i] = 1000.0 * porosity[i] * volumes[i];
    }
    check(icdr_set_porosity(ctx, porosity.data()) == ICDR_OK, "porosity");
    check(icdr_set_water_mass_kg(ctx, water.data()) == ICDR_OK, "water mass");
    check(icdr_set_diffusion(ctx, 1.0e-9) == ICDR_OK, "diffusivity");

    std::vector<double> totals(static_cast<size_t>(shells) * 2, 0.0);
    for (int i = 0; i < shells; ++i) {
        // Shell-to-core gradient in element 0; uniform element 1.
        totals[static_cast<size_t>(i) * 2 + 0] = 1.0e-3 * (1.0 - 0.9 * i / (shells - 1));
        totals[static_cast<size_t>(i) * 2 + 1] = 5.0e-4;
    }
    check(icdr_set_element_totals(ctx, totals.data()) == ICDR_OK, "totals");
    check(icdr_set_boundary_mode(ctx, ICDR_BOUNDARY_CLOSED) == ICDR_OK, "closed boundary");
    check(icdr_capture_initial_state(ctx) == ICDR_OK, "capture initial state");

    std::vector<double> before(2);
    check(icdr_get_element_inventory(ctx, before.data()) == ICDR_OK, "inventory before");

    for (int step = 0; step < 2000; ++step) {
        const int status = icdr_step(ctx, 10.0);
        if (status != ICDR_OK) {
            std::printf("FAIL: step %d returned %d\n", step, status);
            ++failures;
            break;
        }
    }

    std::vector<double> after(2);
    check(icdr_get_element_inventory(ctx, after.data()) == ICDR_OK, "inventory after");
    check(close(after[0], before[0], 1e-12), "closed system conserves element 0");
    check(close(after[1], before[1], 1e-12), "closed system conserves element 1");
    check(icdr_max_relative_drift(ctx) <= 1e-12, "closed system drift below tolerance");

    std::vector<double> values(shells * 2);
    check(icdr_get_element_totals(ctx, values.data()) == ICDR_OK, "totals after");
    double max_gap = 0.0;
    for (int i = 0; i < shells; ++i) {
        max_gap = std::fmax(max_gap, std::fabs(values[static_cast<size_t>(i) * 2] - values[0]));
    }
    check(max_gap < 0.05e-3, "closed system homogenises");

    icdr_destroy(ctx);

    // ---- fixed bath -------------------------------------------------------
    icdr_context* bath_ctx = icdr_create(shells, faces.data());
    check(bath_ctx != nullptr, "bath context creation");
    check(icdr_configure_elements(bath_ctx, 1) == ICDR_OK, "bath elements");
    check(icdr_set_porosity(bath_ctx, porosity.data()) == ICDR_OK, "bath porosity");
    check(icdr_set_water_mass_kg(bath_ctx, water.data()) == ICDR_OK, "bath water");
    check(icdr_set_diffusion(bath_ctx, 1.0e-9) == ICDR_OK, "bath diffusivity");
    std::vector<double> zeros(shells, 0.0);
    check(icdr_set_element_totals(bath_ctx, zeros.data()) == ICDR_OK, "bath totals");
    check(icdr_set_boundary_mode(bath_ctx, ICDR_BOUNDARY_FIXED_BATH) == ICDR_OK, "bath mode");
    const double bath_value[1] = {1.0e-3};
    check(icdr_set_bath(bath_ctx, bath_value, 1.0, 1.0e-3) == ICDR_OK, "bath composition");
    check(icdr_capture_initial_state(bath_ctx) == ICDR_OK, "bath initial state");

    for (int step = 0; step < 2000; ++step) {
        const int status = icdr_step(bath_ctx, 10.0);
        if (status != ICDR_OK) {
            std::printf("FAIL: bath step %d returned %d (drift %g)\n", step, status,
                        icdr_max_relative_drift(bath_ctx));
            ++failures;
            break;
        }
    }
    std::vector<double> gained(1);
    check(icdr_get_element_inventory(bath_ctx, gained.data()) == ICDR_OK, "bath inventory");
    check(close(gained[0], -icdr_cumulative_out_mol(bath_ctx, 0), 1e-9, 1e-15),
          "bath gain equals the cumulative inward flux");
    check(gained[0] > 0.0, "bath drives uptake");
    check(icdr_max_relative_drift(bath_ctx) <= 1e-10, "bath drift below tolerance");
    icdr_destroy(bath_ctx);

    // ---- finite boundary layer -------------------------------------------
    icdr_context* layer = icdr_create(shells, faces.data());
    check(layer != nullptr, "layer context creation");
    check(icdr_configure_elements(layer, 1) == ICDR_OK, "layer elements");
    check(icdr_set_porosity(layer, porosity.data()) == ICDR_OK, "layer porosity");
    check(icdr_set_water_mass_kg(layer, water.data()) == ICDR_OK, "layer water");
    check(icdr_set_diffusion(layer, 1.0e-9) == ICDR_OK, "layer diffusivity");
    std::vector<double> particle_totals(shells, 0.0);
    check(icdr_set_element_totals(layer, particle_totals.data()) == ICDR_OK, "layer totals");
    const double layer_totals[1] = {2.0e-3};
    check(icdr_set_boundary_mode(layer, ICDR_BOUNDARY_FINITE_BATH) == ICDR_OK, "finite layer mode");
    check(icdr_set_bath(layer, layer_totals, 1.0e-3, 1.0e-6) == ICDR_OK, "finite layer state");
    check(icdr_capture_initial_state(layer) == ICDR_OK, "layer initial state");
    const double total_before = icdr_bath_inventory_mol(layer, 0);
    for (int step = 0; step < 2000; ++step) {
        const int status = icdr_step(layer, 10.0);
        if (status != ICDR_OK) {
            std::printf("FAIL: layer step %d returned %d (drift %g)\n", step, status,
                        icdr_max_relative_drift(layer));
            ++failures;
            break;
        }
    }
    std::vector<double> particle_after(1);
    check(icdr_get_element_inventory(layer, particle_after.data()) == ICDR_OK, "layer inventory");
    const double layer_after = icdr_bath_inventory_mol(layer, 0);
    check(close(particle_after[0] + layer_after, total_before, 1e-10, 1e-18),
          "particle plus boundary layer conserves the element");
    check(particle_after[0] > 0.0, "boundary layer feeds the particle");
    check(layer_after < total_before, "boundary layer is depleted, not reset");
    icdr_destroy(layer);

    if (failures == 0) {
        std::printf("ICDR self-test: all checks passed\n");
        return 0;
    }
    std::printf("ICDR self-test: %d failure(s)\n", failures);
    return 1;
}
