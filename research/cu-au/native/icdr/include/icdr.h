/*
 * icdr.h -- C ABI of the native ICDR kernel.
 *
 * The kernel is shared by the Python workflow (through ctypes) and, later, by
 * the project PHREEQC branch's native ICDR input block.  Exactly one numerical
 * implementation exists; language bindings only marshal data.
 *
 * Conventions
 * -----------
 * * SI units everywhere: m, m3, s, mol, kg, K, Pa.
 * * Shells are indexed 0..n-1 from the particle centre outwards.
 * * face_radii_m has n+1 entries: face 0 is the centre (r = 0, zero area),
 *   face n is the external particle surface.
 * * Dissolved totals are mol per kg of solvent water (mol/kgw), matching
 *   PHREEQC SOLUTION totals.
 * * The boundary mode is explicit; there is no implicit sink anywhere.
 */
#ifndef ICDR_H
#define ICDR_H

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(ICDR_BUILD_SHARED)
#    define ICDR_API __declspec(dllexport)
#  else
#    define ICDR_API
#  endif
#else
#  define ICDR_API
#endif

#define ICDR_OK 0
#define ICDR_ERR_ARGUMENT 1
#define ICDR_ERR_STATE 2
#define ICDR_ERR_GEOMETRY 3
#define ICDR_ERR_NOT_IMPLEMENTED 4
#define ICDR_ERR_NONFINITE 5
#define ICDR_ERR_NEGATIVE 6
#define ICDR_ERR_CONSERVATION 7

typedef struct icdr_context icdr_context;

/* Boundary conditions at the external surface. */
#define ICDR_BOUNDARY_CLOSED 0      /* zero diffusive flux; no external reservoir   */
#define ICDR_BOUNDARY_FIXED_BATH 1  /* fixed bath molality at the outer face        */
#define ICDR_BOUNDARY_FINITE_BATH 2 /* finite reservoir updated by the same flux    */

/* ---- lifecycle --------------------------------------------------------- */
ICDR_API icdr_context *icdr_create(int n_shells, const double *face_radii_m);
ICDR_API void icdr_destroy(icdr_context *ctx);

/* ---- geometry ---------------------------------------------------------- */
ICDR_API int icdr_shell_count(const icdr_context *ctx);
ICDR_API int icdr_face_count(const icdr_context *ctx);
ICDR_API int icdr_get_shell_volumes(const icdr_context *ctx, double *out_m3);
ICDR_API int icdr_get_face_areas(const icdr_context *ctx, double *out_m2);
ICDR_API double icdr_total_volume(const icdr_context *ctx);

/* ---- state ------------------------------------------------------------- */
ICDR_API int icdr_configure_elements(icdr_context *ctx, int n_elements);
ICDR_API int icdr_set_porosity(icdr_context *ctx, const double *porosity);
ICDR_API int icdr_set_water_mass_kg(icdr_context *ctx, const double *mass_kg);
ICDR_API int icdr_set_element_totals(icdr_context *ctx, const double *totals_mol_per_kgw);
ICDR_API int icdr_set_diffusion(icdr_context *ctx, double d_eff_m2_per_s);
/* Optional finite interfacial exchange coefficient k_if (m/s, > 0).  It adds a
 * linear transfer resistance 1/(k_if * A_outer) in series with the outer
 * half-cell diffusive resistance L/D/A_outer, so the boundary conductance is
 * A_outer / (L/D_eff + 1/k_if).  A value <= 0 disables the extra resistance
 * (historical fixed-bath behaviour).  This is a single shared exchange
 * velocity for all elements, not a phase-specific reaction law. */
ICDR_API int icdr_set_interfacial_transfer(icdr_context *ctx, double k_if_m_per_s);
ICDR_API int icdr_set_boundary_mode(icdr_context *ctx, int mode);
/* Fixed-composition external reservoir: mol/kgw totals, its solvent-water mass
 * and its own fluid volume (m3).  The bath concentration used at the boundary is
 * c_bath = totals * solvent_water_kg / volume_m3; the volume is never assumed. */
ICDR_API int icdr_set_bath(icdr_context *ctx, const double *totals_mol_per_kgw,
                           double solvent_water_kg, double volume_m3);
/* Freeze the current state as the conservation reference N(0). */
ICDR_API int icdr_capture_initial_state(icdr_context *ctx);

/* Reaction source for the NEXT step only, n_shells * n_elements mol, cell-major.
 * Positive = dissolved into the cell fluid, negative = precipitated out of it.
 * The source is applied inside the same implicit transport solve, so reaction and
 * transport are not operator-split.  It is cleared automatically after a step and
 * is excluded from the fluid conservation gate because the solid-inventory ledger
 * of the caller accounts for it.  Pass NULL to clear it explicitly. */
ICDR_API int icdr_set_source_mol(icdr_context *ctx, const double *source_mol);

/* ---- time integration -------------------------------------------------- */
/* Returns ICDR_OK when the step was accepted.  Rejected steps leave every
 * state variable and every cumulative boundary ledger untouched. */
ICDR_API int icdr_step(icdr_context *ctx, double dt_s);

/* ---- diagnostics ------------------------------------------------------- */
ICDR_API int icdr_get_element_totals(const icdr_context *ctx, double *out_mol_per_kgw);
/* Bath (boundary layer) state; meaningful for FIXED_BATH and FINITE_BATH modes. */
ICDR_API int icdr_get_bath_totals(const icdr_context *ctx, double *out_mol_per_kgw);
ICDR_API double icdr_bath_inventory_mol(const icdr_context *ctx, int element);
ICDR_API double icdr_bath_water_kg(const icdr_context *ctx);
ICDR_API int icdr_get_element_inventory(const icdr_context *ctx, double *out_mol);
ICDR_API int icdr_get_initial_inventory(const icdr_context *ctx, double *out_mol);
ICDR_API double icdr_cumulative_out_mol(const icdr_context *ctx, int element);
ICDR_API double icdr_cumulative_in_mol(const icdr_context *ctx, int element);
/* max over elements of |N(t)-N(0) - (in-out)| / max(|N(0)|, 1e-30) */
ICDR_API double icdr_max_relative_drift(const icdr_context *ctx);

#ifdef __cplusplus
}
#endif

#endif /* ICDR_H */
