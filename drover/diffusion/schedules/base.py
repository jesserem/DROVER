"""Abstract base class + registry for CFG guidance (gamma) schedules.

A *guidance schedule* maps a diffusion / NAE step index to the scalar guidance
weight ``gamma`` used by the NEXCO classifier-free-guidance combination (the
blend of the language-guided and optimal-guided directions in the dual variant,
and the cond/uncond blend in the 2-way variant).

Concrete schedules live in sibling modules (``linear.py``)
and register themselves with :func:`register_schedule`;
:func:`build_guidance_schedule` instantiates one by name from CLI-style
configuration. To add a schedule, drop a new module beside ``linear.py`` with a
:class:`GuidanceSchedule` subclass decorated with ``@register_schedule('name')``
and import it from this package's ``__init__`` so the registration runs.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import Dict, Type, Union


class GuidanceSchedule(ABC):
    """Base class for guidance-weight (gamma) schedules over sampling steps.

    Subclasses implement :meth:`gamma`, returning the guidance weight at a
    given 0-indexed ``step`` out of ``num_steps`` total. Every schedule
    interpolates between ``gamma_start`` -- the weight at the first step -- and
    ``gamma_end`` -- the weight at the last step; *how* it moves between them is
    the schedule's defining behaviour. Instances are callable, so a schedule
    can be used as a drop-in replacement for the old inline gamma formula::

        gamma = schedule(step, num_steps, gamma_start, gamma_end)
    """

    #: Registry key; set by :func:`register_schedule`.
    name: str = ""


    @abstractmethod
    def gamma(
        self,
        step: int,
        num_steps: int,
        gamma_start: float,
        gamma_end: float,
    ) -> float:
        """Return gamma at ``step`` (0-indexed) of ``num_steps`` total steps."""
        raise NotImplementedError

    def __call__(
        self,
        step: int,
        num_steps: int,
        gamma_start: float,
        gamma_end: float,
    ) -> float:
        return self.gamma(step, num_steps, gamma_start, gamma_end)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}()"


# Name -> class registry, populated by the @register_schedule decorator.
GUIDANCE_SCHEDULES: Dict[str, Type[GuidanceSchedule]] = {}


def register_schedule(name: str):
    """Class decorator: register a :class:`GuidanceSchedule` under ``name``."""

    def _wrap(cls: Type[GuidanceSchedule]) -> Type[GuidanceSchedule]:
        key = name.strip().lower()
        existing = GUIDANCE_SCHEDULES.get(key)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Guidance schedule {key!r} is already registered to "
                f"{existing.__name__}."
            )
        cls.name = key
        GUIDANCE_SCHEDULES[key] = cls
        return cls

    return _wrap


def build_guidance_schedule(
    name: Union[str, GuidanceSchedule, None] = "linear",
    **kwargs,
) -> GuidanceSchedule:
    """Instantiate a registered guidance schedule by ``name``.

    ``kwargs`` may be the *union* of every schedule's hyperparameters (for
    example the sigmoid schedule's ``k`` and ``m``); each schedule constructor
    receives only the kwargs it actually declares, so a caller can forward all
    of its CLI settings without branching per schedule. Passing an existing
    :class:`GuidanceSchedule` instance (or ``None`` -> the linear default)
    returns a schedule directly.
    """
    if isinstance(name, GuidanceSchedule):
        return name
    key = (name or "linear").strip().lower()
    if key not in GUIDANCE_SCHEDULES:
        raise ValueError(
            f"Unknown guidance schedule {name!r}; "
            f"registered: {sorted(GUIDANCE_SCHEDULES)}"
        )
    cls = GUIDANCE_SCHEDULES[key]
    # A schedule that doesn't declare its own __init__ (inherits object's)
    # takes no configuration, so drop every kwarg. Otherwise keep only the
    # kwargs its constructor actually names -- unless it opts into **kwargs.
    if cls.__init__ is object.__init__:
        return cls()
    params = inspect.signature(cls.__init__).parameters
    accepts_var_kw = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    valid = kwargs if accepts_var_kw else {
        k: v for k, v in kwargs.items() if k in params
    }
    return cls(**valid)
