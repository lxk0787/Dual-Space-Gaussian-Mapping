"""Compact spatial representation layers built on stable GMMap components."""

from .responsibility import (
    ComponentResponsibility,
    ResponsibilityConfig,
    ResponsibilityField,
    ResponsibilityState,
)
from .lineage_gmm import LineageGaussianBank, LineageGMMConfig

__all__ = [
    "ComponentResponsibility",
    "ResponsibilityConfig",
    "ResponsibilityField",
    "ResponsibilityState",
    "LineageGaussianBank",
    "LineageGMMConfig",
]
