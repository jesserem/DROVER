"""Guidance (gamma) schedules for NEXCO classifier-free-guidance sampling.

Import surface::

    from drover.diffusion.schedules import (
        GuidanceSchedule, build_guidance_schedule,
        LinearGuidanceSchedule,
    )

Adding a new schedule:
  1. Drop a module beside ``linear.py`` defining a :class:`GuidanceSchedule`
     subclass decorated with ``@register_schedule('name')``.
  2. Import it below so the class registers on package import.
"""

from .base import (
    GUIDANCE_SCHEDULES,
    GuidanceSchedule,
    build_guidance_schedule,
    register_schedule,
)
from .linear import LinearGuidanceSchedule

__all__ = [
    "GuidanceSchedule",
    "GUIDANCE_SCHEDULES",
    "build_guidance_schedule",
    "register_schedule",
    "LinearGuidanceSchedule",
]
