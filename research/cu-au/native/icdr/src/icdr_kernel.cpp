// ICDR kernel: state management and the conservative diffusion step.
//
// The first delivered closure is *diffusion only with finite inventories*.  It
// is deliberately the auditable limit required by the acceptance plan: a common
// effective diffusivity for every element, spherical finite volumes, a no-flux
// centre, and an explicit boundary condition.  Reaction, flow and porosity
// feedback are added in later stages and must extend this same conservation
// bookkeeping rather than bypass it.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#include "icdr_internal.h"

namespace {

// Structured conservation diagnostics, enabled with
//     ICDR_DEBUG_CONSERVATION=1
// Printing every element of every step would be unusable in production, so the
// switch is read once and the values are only formatted when it is on.
bool debug_flag_set(const char* name) {
#if defined(_MSC_VER)
    char* buffer = nullptr;
    size_t size = 0;
    if (_dupenv_s(&buffer, &size, name) != 0 || buffer == nullptr) {
        return false;
    }
    const bool enabled = buffer[0] != '\0' && buffer[0] != '0';
    std::free(buffer);
    return enabled;
#else
    const char* flag = std::getenv(name);
    return flag != nullptr && flag[0] != '\0' && flag[0] != '0';
#endif
}

bool conservation_debug_enabled() {
    static const bool enabled = debug_flag_set("ICDR_DEBUG_CONSERVATION");
    return enabled;
}

bool valid_array(const double* values, int count) {
    if (values == nullptr) {
        return false;
    }
    for (int i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) {
            return false;
        }
    }
    return true;
}

// Thomas algorithm for a tridiagonal system with a single right-hand side.
// a: sub-diagonal (a[0] unused), b: diagonal, c: super-diagonal (c[n-1] unused).
void solve_tridiagonal(const std::vector<double>& a,
                       const std::vector<double>& b,
                       const std::vector<double>& c,
                       std::vector<double>& d) {
    const int n = static_cast<int>(b.size());
    std::vector<double> cp(n, 0.0);
    cp[0] = c[0] / b[0];
    d[0] = d[0] / b[0];
    for (int i = 1; i < n; ++i) {
        const double denom = b[i] - a[i] * cp[i - 1];
        cp[i] = c[i] / denom;
        d[i] = (d[i] - a[i] * d[i - 1]) / denom;
    }
    for (int i = n - 2; i >= 0; --i) {
        d[i] -= cp[i] * d[i + 1];
    }
}

double inventory_of_element(const icdr_context& ctx, int element) {
    double total = 0.0;
    for (int i = 0; i < static_cast<int>(ctx.geometry.volume.size()); ++i) {
        total += ctx.water_mass_kg[i] * ctx.totals[static_cast<size_t>(i) * ctx.n_elements + element];
    }
    return total;
}

double inventory_from(const std::vector<double>& totals,
                      const std::vector<double>& water_mass_kg,
                      int cells,
                      int n_elements,
                      int element) {
    double total = 0.0;
    for (int i = 0; i < cells; ++i) {
        total += water_mass_kg[i] * totals[static_cast<size_t>(i) * n_elements + element];
    }
    return total;
}

}  // namespace

extern "C" {

icdr_context* icdr_create(int n_shells, const double* face_radii_m) {
    if (n_shells < 1 || face_radii_m == nullptr) {
        return nullptr;
    }
    icdr::ShellGeometry geometry;
    if (icdr::build_geometry(n_shells, face_radii_m, geometry) != ICDR_OK) {
        return nullptr;
    }
    icdr_context* ctx = new (std::nothrow) icdr_context();
    if (ctx == nullptr) {
        return nullptr;
    }
    ctx->geometry = geometry;
    return ctx;
}

void icdr_destroy(icdr_context* ctx) {
    delete ctx;
}

int icdr_shell_count(const icdr_context* ctx) {
    return ctx == nullptr ? -1 : static_cast<int>(ctx->geometry.volume.size());
}

int icdr_face_count(const icdr_context* ctx) {
    return ctx == nullptr ? -1 : static_cast<int>(ctx->geometry.face_radii.size());
}

int icdr_get_shell_volumes(const icdr_context* ctx, double* out_m3) {
    if (ctx == nullptr || out_m3 == nullptr) {
        return ICDR_ERR_ARGUMENT;
    }
    std::copy(ctx->geometry.volume.begin(), ctx->geometry.volume.end(), out_m3);
    return ICDR_OK;
}

int icdr_get_face_areas(const icdr_context* ctx, double* out_m2) {
    if (ctx == nullptr || out_m2 == nullptr) {
        return ICDR_ERR_ARGUMENT;
    }
    std::copy(ctx->geometry.face_area.begin(), ctx->geometry.face_area.end(), out_m2);
    return ICDR_OK;
}

double icdr_total_volume(const icdr_context* ctx) {
    if (ctx == nullptr) {
        return 0.0;
    }
    double total = 0.0;
    for (double volume : ctx->geometry.volume) {
        total += volume;
    }
    return total;
}

int icdr_configure_elements(icdr_context* ctx, int n_elements) {
    if (ctx == nullptr || n_elements < 1) {
        return ICDR_ERR_ARGUMENT;
    }
    ctx->n_elements = n_elements;
    const size_t cells = ctx->geometry.volume.size();
    ctx->totals.assign(cells * static_cast<size_t>(n_elements), 0.0);
    ctx->initial_inventory.assign(static_cast<size_t>(n_elements), 0.0);
    ctx->cumulative_out.assign(static_cast<size_t>(n_elements), 0.0);
    ctx->cumulative_in.assign(static_cast<size_t>(n_elements), 0.0);
    ctx->bath_totals.assign(static_cast<size_t>(n_elements), 0.0);
    ctx->elements_configured = true;
    return ICDR_OK;
}

int icdr_set_porosity(icdr_context* ctx, const double* porosity) {
    if (ctx == nullptr || porosity == nullptr) {
        return ICDR_ERR_ARGUMENT;
    }
    const int cells = static_cast<int>(ctx->geometry.volume.size());
    if (!valid_array(porosity, cells)) {
        return ICDR_ERR_ARGUMENT;
    }
    for (int i = 0; i < cells; ++i) {
        if (porosity[i] <= 0.0 || porosity[i] > 1.0) {
            return ICDR_ERR_ARGUMENT;  // a zero-porosity cell has no pore fluid
        }
    }
    ctx->porosity.assign(porosity, porosity + cells);
    return ICDR_OK;
}

int icdr_set_water_mass_kg(icdr_context* ctx, const double* mass_kg) {
    if (ctx == nullptr || mass_kg == nullptr) {
        return ICDR_ERR_ARGUMENT;
    }
    const int cells = static_cast<int>(ctx->geometry.volume.size());
    if (!valid_array(mass_kg, cells)) {
        return ICDR_ERR_ARGUMENT;
    }
    for (int i = 0; i < cells; ++i) {
        if (mass_kg[i] <= 0.0) {
            return ICDR_ERR_ARGUMENT;
        }
    }
    ctx->water_mass_kg.assign(mass_kg, mass_kg + cells);
    return ICDR_OK;
}

int icdr_set_element_totals(icdr_context* ctx, const double* totals_mol_per_kgw) {
    if (ctx == nullptr || totals_mol_per_kgw == nullptr || !ctx->elements_configured) {
        return ICDR_ERR_ARGUMENT;
    }
    const size_t count = ctx->geometry.volume.size() * static_cast<size_t>(ctx->n_elements);
    if (!valid_array(totals_mol_per_kgw, static_cast<int>(count))) {
        return ICDR_ERR_ARGUMENT;
    }
    for (size_t i = 0; i < count; ++i) {
        if (totals_mol_per_kgw[i] < 0.0) {
            return ICDR_ERR_ARGUMENT;  // negative inventories are never clipped
        }
    }
    ctx->totals.assign(totals_mol_per_kgw, totals_mol_per_kgw + count);
    return ICDR_OK;
}

int icdr_set_diffusion(icdr_context* ctx, double d_eff_m2_per_s) {
    if (ctx == nullptr || !std::isfinite(d_eff_m2_per_s) || d_eff_m2_per_s < 0.0) {
        return ICDR_ERR_ARGUMENT;
    }
    ctx->d_eff_m2_per_s = d_eff_m2_per_s;
    return ICDR_OK;
}

int icdr_set_interfacial_transfer(icdr_context* ctx, double k_if_m_per_s) {
    if (ctx == nullptr || !std::isfinite(k_if_m_per_s)) {
        return ICDR_ERR_ARGUMENT;
    }
    ctx->interfacial_k_m_per_s = (k_if_m_per_s > 0.0) ? k_if_m_per_s : 0.0;
    return ICDR_OK;
}

int icdr_set_boundary_mode(icdr_context* ctx, int mode) {
    if (ctx == nullptr || (mode != ICDR_BOUNDARY_CLOSED && mode != ICDR_BOUNDARY_FIXED_BATH &&
                           mode != ICDR_BOUNDARY_FINITE_BATH)) {
        return ICDR_ERR_ARGUMENT;
    }
    ctx->boundary_mode = mode;
    ctx->boundary_configured = true;
    return ICDR_OK;
}

int icdr_set_bath(icdr_context* ctx, const double* totals_mol_per_kgw, double solvent_water_kg,
                  double volume_m3) {
    if (ctx == nullptr || totals_mol_per_kgw == nullptr || !ctx->elements_configured) {
        return ICDR_ERR_ARGUMENT;
    }
    if (!valid_array(totals_mol_per_kgw, ctx->n_elements)) {
        return ICDR_ERR_ARGUMENT;
    }
    if (!std::isfinite(solvent_water_kg) || solvent_water_kg <= 0.0) {
        return ICDR_ERR_ARGUMENT;
    }
    if (!std::isfinite(volume_m3) || volume_m3 <= 0.0) {
        return ICDR_ERR_ARGUMENT;
    }
    for (int e = 0; e < ctx->n_elements; ++e) {
        if (totals_mol_per_kgw[e] < 0.0) {
            return ICDR_ERR_ARGUMENT;
        }
    }
    ctx->bath_totals.assign(totals_mol_per_kgw, totals_mol_per_kgw + ctx->n_elements);
    ctx->bath_water_kg = solvent_water_kg;
    ctx->bath_volume_m3 = volume_m3;
    return ICDR_OK;
}

int icdr_capture_initial_state(icdr_context* ctx) {
    if (ctx == nullptr || !ctx->elements_configured) {
        return ICDR_ERR_ARGUMENT;
    }
    if (ctx->water_mass_kg.empty() || ctx->totals.empty()) {
        return ICDR_ERR_STATE;
    }
    for (int e = 0; e < ctx->n_elements; ++e) {
        ctx->initial_inventory[e] = inventory_of_element(*ctx, e);
        ctx->cumulative_out[e] = 0.0;
        ctx->cumulative_in[e] = 0.0;
    }
    ctx->max_relative_drift = 0.0;
    return ICDR_OK;
}

int icdr_step(icdr_context* ctx, double dt_s) {
    if (ctx == nullptr || !std::isfinite(dt_s) || dt_s <= 0.0) {
        return ICDR_ERR_ARGUMENT;
    }
    if (!ctx->elements_configured || ctx->porosity.empty() || ctx->water_mass_kg.empty() ||
        ctx->totals.empty()) {
        return ICDR_ERR_STATE;
    }

    const int cells = static_cast<int>(ctx->geometry.volume.size());
    const int n_elements = ctx->n_elements;
    const bool finite_bath = (ctx->boundary_mode == ICDR_BOUNDARY_FINITE_BATH);
    const bool external_bath = finite_bath || (ctx->boundary_mode == ICDR_BOUNDARY_FIXED_BATH);
    if (external_bath && ctx->bath_totals.empty()) {
        return ICDR_ERR_STATE;
    }
    if (finite_bath && !(ctx->bath_water_kg > 0.0 && ctx->bath_volume_m3 > 0.0)) {
        return ICDR_ERR_STATE;
    }

    // Pore volume per cell; no implicit water is ever added.
    std::vector<double> pore_volume(cells);
    for (int i = 0; i < cells; ++i) {
        pore_volume[i] = ctx->porosity[i] * ctx->geometry.volume[i];
        if (!(pore_volume[i] > 0.0)) {
            return ICDR_ERR_STATE;
        }
    }

    // Face conductances g = D * A / L (m3/s), evaluated on the fixed geometry.
    std::vector<double> conductance(cells + 1, 0.0);  // conductance[f] couples f-1 and f
    for (int f = 1; f < cells; ++f) {
        const double length = ctx->geometry.centroid[f] - ctx->geometry.centroid[f - 1];
        if (!(length > 0.0)) {
            return ICDR_ERR_GEOMETRY;
        }
        conductance[f] = ctx->d_eff_m2_per_s * ctx->geometry.face_area[f] / length;
    }
    double outer_conductance = 0.0;
    if (external_bath) {
        const double length = ctx->geometry.face_radii[cells] - ctx->geometry.centroid[cells - 1];
        if (!(length > 0.0)) {
            return ICDR_ERR_GEOMETRY;
        }
        const double outer_area = ctx->geometry.face_area[cells];
        if (ctx->interfacial_k_m_per_s > 0.0) {
            // Resistances in series: outer half-cell diffusion L/D_eff and
            // finite interfacial exchange 1/k_if (units s/m).
            const double diff_resistance = (ctx->d_eff_m2_per_s > 0.0)
                ? length / ctx->d_eff_m2_per_s
                : 0.0;
            const double total_resistance =
                diff_resistance + 1.0 / ctx->interfacial_k_m_per_s;
            outer_conductance = (ctx->d_eff_m2_per_s > 0.0)
                ? outer_area / total_resistance
                : 0.0;
        } else {
            outer_conductance = ctx->d_eff_m2_per_s * outer_area / length;
        }
    }

    // A finite boundary layer adds one unknown (its own concentration) to the
    // same implicit system, so particle/boundary exchange stays conservative and
    // stable without operator splitting.
    const int unknowns = cells + (finite_bath ? 1 : 0);
    std::vector<double> lower(unknowns, 0.0), diagonal(unknowns, 1.0), upper(unknowns, 0.0);
    for (int i = 0; i < cells; ++i) {
        const double inflow = conductance[i];
        // With a finite boundary layer the outer face couples to the layer
        // unknown instead of a prescribed concentration, so it must not also be
        // added here (that would double-count the outer conductance).
        const double outflow = (i == cells - 1)
            ? (finite_bath ? 0.0 : outer_conductance)
            : conductance[i + 1];
        diagonal[i] = 1.0 + dt_s * (inflow + outflow) / pore_volume[i];
        if (i > 0) {
            lower[i] = -dt_s * inflow / pore_volume[i];
        }
        if (i < cells - 1) {
            upper[i] = -dt_s * outflow / pore_volume[i];
        }
    }
    if (finite_bath) {
        // Couple the last cell to the boundary-layer unknown.
        const double bath_capacity = ctx->bath_volume_m3;
        upper[cells - 1] = -dt_s * outer_conductance / pore_volume[cells - 1];
        diagonal[cells - 1] += dt_s * outer_conductance / pore_volume[cells - 1];
        lower[cells] = -dt_s * outer_conductance / bath_capacity;
        diagonal[cells] = 1.0 + dt_s * outer_conductance / bath_capacity;
    }

    const std::vector<double> totals_before = ctx->totals;
    const std::vector<double> bath_before = ctx->bath_totals;
    const std::vector<double> out_before = ctx->cumulative_out;

    std::vector<double> out_delta(static_cast<size_t>(n_elements), 0.0);
    std::vector<double> rhs(static_cast<size_t>(unknowns), 0.0);
    const double bath_concentration_scale =
        (ctx->boundary_mode == ICDR_BOUNDARY_FIXED_BATH)
            ? ctx->bath_water_kg / ctx->bath_volume_m3
            : 0.0;

    for (int e = 0; e < n_elements; ++e) {
        for (int i = 0; i < cells; ++i) {
            // The transported variable is the element amount per pore volume,
            // c = m_water * b / V_pore (mol/m3).  Using the solvent-water mass as
            // the conserved capacity keeps N = sum(m_water * b) exact.
            rhs[i] = ctx->water_mass_kg[i] * ctx->totals[static_cast<size_t>(i) * n_elements + e] /
                     pore_volume[i];
            if (!ctx->source_mol.empty()) {
                // Reaction source for this step, in mol, applied inside the same
                // implicit solve so that reaction and transport are not split.
                rhs[i] += ctx->source_mol[static_cast<size_t>(i) * n_elements + e] /
                          pore_volume[i];
            }
        }
        double bath_concentration = 0.0;
        if (ctx->boundary_mode == ICDR_BOUNDARY_FIXED_BATH) {
            bath_concentration = ctx->bath_totals[e] * bath_concentration_scale;
            rhs[cells - 1] +=
                dt_s * outer_conductance * bath_concentration / pore_volume[cells - 1];
        } else if (finite_bath) {
            bath_concentration = ctx->bath_totals[e] * ctx->bath_water_kg / ctx->bath_volume_m3;
            rhs[cells] = bath_concentration;
        }
        solve_tridiagonal(lower, diagonal, upper, rhs);
        for (int i = 0; i < cells; ++i) {
            if (!std::isfinite(rhs[i])) {
                ctx->totals = totals_before;
                ctx->bath_totals = bath_before;
                ctx->cumulative_out = out_before;
                return ICDR_ERR_NONFINITE;
            }
            if (rhs[i] < 0.0) {
                ctx->totals = totals_before;
                ctx->bath_totals = bath_before;
                ctx->cumulative_out = out_before;
                return ICDR_ERR_NEGATIVE;
            }
            ctx->totals[static_cast<size_t>(i) * n_elements + e] =
                rhs[i] * pore_volume[i] / ctx->water_mass_kg[i];
        }
        if (finite_bath) {
            if (!std::isfinite(rhs[cells]) || rhs[cells] < 0.0) {
                ctx->totals = totals_before;
                ctx->bath_totals = bath_before;
                ctx->cumulative_out = out_before;
                return ICDR_ERR_NEGATIVE;
            }
            ctx->bath_totals[e] = rhs[cells] * ctx->bath_volume_m3 / ctx->bath_water_kg;
            const double flux_out = outer_conductance * (rhs[cells - 1] - rhs[cells]);
            out_delta[e] = dt_s * flux_out;
        } else if (ctx->boundary_mode == ICDR_BOUNDARY_FIXED_BATH) {
            const double flux_out = outer_conductance * (rhs[cells - 1] - bath_concentration);
            out_delta[e] = dt_s * flux_out;
        }
    }

    // Conservation gate ---------------------------------------------------
    //
    // Per element the step must satisfy, exactly,
    //
    //     R = (N_cell^{n+1} - N_cell^n - S) + E = 0
    //
    // where S is the reaction source injected into this step and E is either the
    // change of the finite bath inventory or the accumulated external flux when
    // the bath is an infinite reservoir.  The cell and bath equations are two
    // rows of one implicit system, so R vanishes by construction; only round-off
    // remains and this gate detects a genuine bookkeeping defect.
    //
    // R is a difference of numbers of order the *system* inventory, so the only
    // meaningful normalisation is that system inventory.  Normalising by the
    // cell inventory alone is a defect: in a finite bath the cell empties,
    // |N_cell| -> 0 while the bath keeps the material, and a pure round-off term
    // of order eps * |N_system| then divides by a vanishing number and trips any
    // tolerance.  The scale below is what the residual is supposed to preserve.
    double max_drift = 0.0;
    int worst_element = -1;
    for (int e = 0; e < n_elements; ++e) {
        const double before = inventory_from(totals_before, ctx->water_mass_kg, cells, n_elements, e);
        const double after = inventory_of_element(*ctx, e);
        double sourced = 0.0;
        if (!ctx->source_mol.empty()) {
            for (int i = 0; i < cells; ++i) {
                sourced += ctx->source_mol[static_cast<size_t>(i) * n_elements + e];
            }
        }
        const double bath_before_inventory = bath_before.empty()
            ? 0.0 : ctx->bath_water_kg * bath_before[static_cast<size_t>(e)];
        const double bath_after_inventory = ctx->bath_totals.empty()
            ? 0.0 : ctx->bath_water_kg * ctx->bath_totals[static_cast<size_t>(e)];
        // `sourced` is material injected by the reaction, accounted for by the
        // caller's solid-inventory ledger, not by the fluid ledger.
        const double exchange = finite_bath
            ? (bath_after_inventory - bath_before_inventory)
            : out_delta[e];
        const double residual = (after - before - sourced) + exchange;
        const double system_before = before + bath_before_inventory;
        const double system_after = after + bath_after_inventory;
        const double scale = std::fmax(
            std::fmax(std::fabs(system_before), std::fabs(system_after)),
            std::fmax(std::fabs(sourced), 1.0e-30));
        const double drift = std::fabs(residual) / scale;
        if (conservation_debug_enabled()) {
            std::fprintf(stderr,
                         "[icdr] e=%d dt=%.17g cell %.17g -> %.17g (d=%+.6e) sourced=%.6e "
                         "bath %.17g -> %.17g (d=%+.6e) out_delta=%+.6e residual=%+.6e "
                         "scale=%.6e drift=%.6e\n",
                         e, dt_s, before, after, after - before, sourced,
                         bath_before_inventory, bath_after_inventory,
                         bath_after_inventory - bath_before_inventory, out_delta[e],
                         residual, scale, drift);
        }
        if (drift > max_drift) {
            max_drift = drift;
            worst_element = e;
        }
    }
    (void)worst_element;
    if (!(max_drift <= 1.0e-10)) {
        ctx->totals = totals_before;
        ctx->bath_totals = bath_before;
        ctx->cumulative_out = out_before;
        ctx->max_relative_drift = max_drift;  // diagnostic for the rejected trial
        return ICDR_ERR_CONSERVATION;
    }

    for (int e = 0; e < n_elements; ++e) {
        ctx->cumulative_out[e] += out_delta[e];
    }
    // The reaction source is consumed by this step only.
    if (!ctx->source_mol.empty()) {
        std::fill(ctx->source_mol.begin(), ctx->source_mol.end(), 0.0);
    }
    ctx->max_relative_drift = 0.0;
    for (int e = 0; e < n_elements; ++e) {
        const double now = inventory_of_element(*ctx, e);
        const double expected = ctx->initial_inventory[e] + ctx->cumulative_in[e] - ctx->cumulative_out[e];
        const double scale = std::fmax(
            std::fmax(std::fabs(ctx->initial_inventory[e]), std::fabs(ctx->cumulative_out[e])),
            std::fmax(std::fabs(ctx->cumulative_in[e]), 1.0e-30));
        ctx->max_relative_drift = std::fmax(ctx->max_relative_drift, std::fabs(now - expected) / scale);
    }
    return ICDR_OK;
}

int icdr_set_source_mol(icdr_context* ctx, const double* source_mol) {
    if (ctx == nullptr || !ctx->elements_configured) {
        return ICDR_ERR_ARGUMENT;
    }
    const size_t count = static_cast<size_t>(ctx->geometry.volume.size()) *
                         static_cast<size_t>(ctx->n_elements);
    if (source_mol == nullptr) {
        ctx->source_mol.assign(count, 0.0);
        return ICDR_OK;
    }
    if (!valid_array(source_mol, static_cast<int>(count))) {
        return ICDR_ERR_ARGUMENT;
    }
    ctx->source_mol.assign(source_mol, source_mol + count);
    return ICDR_OK;
}

int icdr_get_element_totals(const icdr_context* ctx, double* out_mol_per_kgw) {
    if (ctx == nullptr || out_mol_per_kgw == nullptr || !ctx->elements_configured) {
        return ICDR_ERR_ARGUMENT;
    }
    std::copy(ctx->totals.begin(), ctx->totals.end(), out_mol_per_kgw);
    return ICDR_OK;
}

int icdr_get_element_inventory(const icdr_context* ctx, double* out_mol) {
    if (ctx == nullptr || out_mol == nullptr || !ctx->elements_configured) {
        return ICDR_ERR_ARGUMENT;
    }
    for (int e = 0; e < ctx->n_elements; ++e) {
        out_mol[e] = inventory_of_element(*ctx, e);
    }
    return ICDR_OK;
}

int icdr_get_initial_inventory(const icdr_context* ctx, double* out_mol) {
    if (ctx == nullptr || out_mol == nullptr || !ctx->elements_configured) {
        return ICDR_ERR_ARGUMENT;
    }
    std::copy(ctx->initial_inventory.begin(), ctx->initial_inventory.end(), out_mol);
    return ICDR_OK;
}

int icdr_get_bath_totals(const icdr_context* ctx, double* out_mol_per_kgw) {
    if (ctx == nullptr || out_mol_per_kgw == nullptr || !ctx->elements_configured ||
        ctx->bath_totals.empty()) {
        return ICDR_ERR_ARGUMENT;
    }
    std::copy(ctx->bath_totals.begin(), ctx->bath_totals.end(), out_mol_per_kgw);
    return ICDR_OK;
}

double icdr_bath_inventory_mol(const icdr_context* ctx, int element) {
    if (ctx == nullptr || element < 0 || element >= ctx->n_elements ||
        ctx->bath_totals.empty()) {
        return std::nan("");
    }
    return ctx->bath_water_kg * ctx->bath_totals[static_cast<size_t>(element)];
}

double icdr_bath_water_kg(const icdr_context* ctx) {
    return ctx == nullptr ? std::nan("") : ctx->bath_water_kg;
}

double icdr_cumulative_out_mol(const icdr_context* ctx, int element) {    if (ctx == nullptr || element < 0 || element >= ctx->n_elements) {
        return std::nan("");
    }
    return ctx->cumulative_out[static_cast<size_t>(element)];
}

double icdr_cumulative_in_mol(const icdr_context* ctx, int element) {
    if (ctx == nullptr || element < 0 || element >= ctx->n_elements) {
        return std::nan("");
    }
    return ctx->cumulative_in[static_cast<size_t>(element)];
}

double icdr_max_relative_drift(const icdr_context* ctx) {
    return ctx == nullptr ? std::nan("") : ctx->max_relative_drift;
}

}  // extern "C"
