"""Category-agnostic structural segmentation on continuous GMMap geometry."""

from .gmmap_structure import (
    EntityFusionConfig,
    EntityFusionResult,
    GMMapStructureConfig,
    GMMapStructureCache,
    StructuralRegionResult,
    fuse_cropformer_with_structure,
    project_gaussian_structure,
)

__all__ = [
    "EntityFusionConfig",
    "EntityFusionResult",
    "GMMapStructureConfig",
    "GMMapStructureCache",
    "StructuralRegionResult",
    "fuse_cropformer_with_structure",
    "project_gaussian_structure",
    "SoftBoundaryConfig",
    "soft_boundary_assignment",
]
from .soft_boundary import SoftBoundaryConfig, soft_boundary_assignment
from .prior_refinement import (
    PriorRefinementConfig,
    PriorRefinementResult,
    RefinedEntityMask,
    refine_masks_with_prior_projection,
)

__all__.extend([
    "PriorRefinementConfig",
    "PriorRefinementResult",
    "RefinedEntityMask",
    "refine_masks_with_prior_projection",
])
