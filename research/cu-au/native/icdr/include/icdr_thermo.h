/*
 * icdr_thermo.h -- temperature functions for Pitzer interaction parameters.
 *
 * Two dialects are provided side by side and never mixed:
 *
 *   phreescale_2016 : Y(T) = a1 + a2 T + a3 T^2 + a4 T^3 + a5/T + a6 ln T
 *                          + a7/(T-263) + a8/(680-T) + a9/(T-227)
 *   native_phreeqc  : p(T) = a0 + a1(1/T - 1/TR) + a2 ln(T/TR) + a3(T - TR)
 *                          + a4(T^2 - TR^2) + a5(1/T^2 - 1/TR^2),  TR = 298.15 K
 *
 * The native form is the one implemented by Phreeqc::calc_pitz_param in the
 * pinned official source; it is reproduced here so that the same numbers can be
 * checked from tests without a full PHREEQC run.
 */
#ifndef ICDR_THERMO_H
#define ICDR_THERMO_H

#ifdef __cplusplus
extern "C" {
#endif

#include "icdr.h"

#define ICDR_THERMO_MIN_T_K 263.0
#define ICDR_THERMO_MAX_T_K 680.0

/* Evaluate the nine-coefficient PhreeSCALE function and its derivative. */
ICDR_API int icdr_phreescale_value(double temperature_k, const double *coefficients9,
                                   double *out_value);
ICDR_API int icdr_phreescale_derivative(double temperature_k, const double *coefficients9,
                                        double *out_value);

/* Evaluate the six-coefficient native PHREEQC deviation form and its derivative. */
ICDR_API int icdr_native_pitzer_value(double temperature_k, const double *coefficients6,
                                      double reference_temperature_k, double *out_value);
ICDR_API int icdr_native_pitzer_derivative(double temperature_k, const double *coefficients6,
                                           double reference_temperature_k, double *out_value);

#ifdef __cplusplus
}
#endif

#endif /* ICDR_THERMO_H */
