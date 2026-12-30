"""Deformation-aware nearest-neighbor label transfer for 3-D volumes."""

from .registration import Registration
from .sampling import Patch

__all__ = ["Patch", "Registration"]
