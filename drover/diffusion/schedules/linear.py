"""Linear guidance schedule -- the historical NEXCO gamma sweep."""

from .base import GuidanceSchedule, register_schedule


@register_schedule("linear")
class LinearGuidanceSchedule(GuidanceSchedule):
    """Straight-line interpolation from ``gamma_start`` to ``gamma_end``.

        gamma(t) = gamma_start + (gamma_end - gamma_start) * t / (num_steps - 1)

    This reproduces the exact sweep NEXCO used before configurable schedules
    were introduced (``gamma0 + (gammaT - gamma0) * k / max(1, K - 1)``), so it
    is the default and keeps existing runs bit-for-bit identical.
    """

    def gamma(self, step, num_steps, gamma_start, gamma_end):
        frac = step / max(1, num_steps - 1)
        return gamma_start + (gamma_end - gamma_start) * frac
