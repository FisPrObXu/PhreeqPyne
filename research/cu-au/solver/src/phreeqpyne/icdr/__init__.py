"""ICDR package: native kernel binding and configuration.

The Python layer never re-implements the numerical model.  It marshals
configuration and state to ``icdr.dll`` through the C ABI declared in
``native/icdr/include/icdr.h``.  When the library is missing or was built without
a required capability the caller gets an explicit error instead of a degraded
simulation.
"""

from .chemistry import BatchInput, BatchOutput, PhreeqcBatchReactor, ReactionError
from .coupling import ParticleState, ReactiveParticle, StepReport
from .native import (
    NativeKernelUnavailable,
    SphericalDiffusion,
    available_kernel_path,
    load_kernel,
)

__all__ = [
    "BatchInput",
    "BatchOutput",
    "NativeKernelUnavailable",
    "ParticleState",
    "PhreeqcBatchReactor",
    "ReactionError",
    "ReactiveParticle",
    "SphericalDiffusion",
    "StepReport",
    "available_kernel_path",
    "load_kernel",
]
