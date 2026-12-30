"""Analytic dissolution cap used by the finite-rate Hematite mechanism."""

def permitted_amount(stored: float, rate_area: float, u: float,
                     dt: float) -> float:
    """Analytic shrinking-sphere update; composable for constant k, A0, u."""
    if stored <= 0.0 or rate_area <= 0.0 or u <= 0.0 or dt <= 0.0:
        return 0.0
    c = rate_area * u / (3.0 * stored ** (2.0 / 3.0))
    remaining = max(0.0, stored ** (1.0 / 3.0) - c * dt) ** 3
    return min(stored, max(0.0, stored - remaining))
