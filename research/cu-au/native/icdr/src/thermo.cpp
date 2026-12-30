// Temperature functions for Pitzer interaction parameters (see icdr_thermo.h).

#include <cmath>

#include "icdr_thermo.h"

namespace {

bool finite_array(const double* values, int count) {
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

bool valid_temperature(double temperature_k) {
    return std::isfinite(temperature_k) && temperature_k > ICDR_THERMO_MIN_T_K + 1.0e-6 &&
           temperature_k < ICDR_THERMO_MAX_T_K - 1.0e-6;
}

}  // namespace

extern "C" {

int icdr_phreescale_value(double temperature_k, const double* a, double* out_value) {
    if (out_value == nullptr || !finite_array(a, 9) || !valid_temperature(temperature_k)) {
        return ICDR_ERR_ARGUMENT;
    }
    const double t = temperature_k;
    *out_value = a[0] + a[1] * t + a[2] * t * t + a[3] * t * t * t + a[4] / t +
                 a[5] * std::log(t) + a[6] / (t - 263.0) + a[7] / (680.0 - t) +
                 a[8] / (t - 227.0);
    return ICDR_OK;
}

int icdr_phreescale_derivative(double temperature_k, const double* a, double* out_value) {
    if (out_value == nullptr || !finite_array(a, 9) || !valid_temperature(temperature_k)) {
        return ICDR_ERR_ARGUMENT;
    }
    const double t = temperature_k;
    *out_value = a[1] + 2.0 * a[2] * t + 3.0 * a[3] * t * t - a[4] / (t * t) + a[5] / t -
                 a[6] / ((t - 263.0) * (t - 263.0)) +
                 a[7] / ((680.0 - t) * (680.0 - t)) -
                 a[8] / ((t - 227.0) * (t - 227.0));
    return ICDR_OK;
}

int icdr_native_pitzer_value(double temperature_k, const double* a, double reference_temperature_k,
                             double* out_value) {
    if (out_value == nullptr || !finite_array(a, 6) || !std::isfinite(reference_temperature_k) ||
        !(reference_temperature_k > 0.0) || !std::isfinite(temperature_k) || !(temperature_k > 0.0)) {
        return ICDR_ERR_ARGUMENT;
    }
    const double t = temperature_k;
    const double tr = reference_temperature_k;
    *out_value = a[0] + a[1] * (1.0 / t - 1.0 / tr) + a[2] * std::log(t / tr) +
                 a[3] * (t - tr) + a[4] * (t * t - tr * tr) +
                 a[5] * (1.0 / (t * t) - 1.0 / (tr * tr));
    return ICDR_OK;
}

int icdr_native_pitzer_derivative(double temperature_k, const double* a,
                                  double reference_temperature_k, double* out_value) {
    if (out_value == nullptr || !finite_array(a, 6) || !std::isfinite(reference_temperature_k) ||
        !(reference_temperature_k > 0.0) || !std::isfinite(temperature_k) || !(temperature_k > 0.0)) {
        return ICDR_ERR_ARGUMENT;
    }
    const double t = temperature_k;
    *out_value = -a[1] / (t * t) + a[2] / t + a[3] + 2.0 * a[4] * t - 2.0 * a[5] / (t * t * t);
    return ICDR_OK;
}

}  // extern "C"
