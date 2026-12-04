from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np


@dataclass(frozen=True)
class LiftedEntity:
    entity_id: int
    mask: np.ndarray
    points_world: np.ndarray
    is_thing: bool = True
    upstream_segment: Optional[Any] = None


@dataclass(frozen=True)
class FrameInput:
    frame_id: int
    rgb: np.ndarray
    depth_m: np.ndarray
    world_from_camera: np.ndarray
    intrinsics: np.ndarray
    entity_masks: np.ndarray
    entities: Tuple[LiftedEntity, ...] = ()
    # Optional frozen 2-D partition used only as a cannot-link source.  This is
    # deliberately separate from entity_masks, whose geometry-fused regions
    # provide positive association evidence.
    constraint_masks: Optional[np.ndarray] = None


@dataclass
class GaussianComponent:
    component_id: int
    mean_xyz: np.ndarray
    covariance_xyz: np.ndarray
    occupancy_mean: float
    occupancy_variance: float
    is_free: bool
    measurement_count: int = 0
    mixture_weight: float = 0.0
    boundary_strength: float = 0.0
    bounds_min_xyz: Optional[np.ndarray] = None
    bounds_max_xyz: Optional[np.ndarray] = None
    instance_evidence: Dict[int, float] = field(default_factory=dict)


@dataclass
class InstanceSpatialAnchor:
    """Lightweight instance-only support inside an ambiguous occupied Gaussian.

    Anchors deliberately carry no language feature and do not participate in
    occupancy/free-space estimation.  Their diagonal covariance keeps the
    representation compact while allowing two object IDs to split the spatial
    support of one otherwise useful large Gaussian.
    """

    anchor_id: int
    instance_id: int
    mean_xyz: np.ndarray
    variance_xyz: np.ndarray
    evidence_weight: float
    observations: int
    last_observed_frame: int
    source_component_id: int = 0


@dataclass
class EvidencePartitionChild:
    """Reversible instance-only child lineage of one occupied Gaussian.

    The parent Gaussian remains the sole geometry/occupancy representation.
    A child stores only a compact spatial likelihood and an instance ID; it
    never owns a language embedding or free-space evidence.  Rolled-back
    children remain serializable so an online decision can be audited.
    """

    child_id: int
    parent_component_id: int
    instance_id: int
    mean_xyz: np.ndarray
    covariance_xyz: np.ndarray
    evidence_weight: float
    positive_observations: int
    contradiction_observations: int
    consecutive_positive: int
    consecutive_contradictions: int
    revision: int
    state: str
    last_observed_frame: int
    independent_view_observations: int = 0
    depth_consistent_observations: int = 0
    likelihood_ratio_sum: float = 0.0


@dataclass
class InstanceState:
    instance_id: int
    component_ids: List[int] = field(default_factory=list)
    centroid_xyz: Optional[np.ndarray] = None
    bounds_min_xyz: Optional[np.ndarray] = None
    bounds_max_xyz: Optional[np.ndarray] = None
    semantic_embedding: Optional[np.ndarray] = None
    semantic_weight: float = 0.0
    view_coverage: Optional[np.ndarray] = None


@dataclass(frozen=True)
class AssociationResult:
    instance_id: int
    score: float
    is_new_instance: bool
    component_votes: Tuple[Tuple[int, float], ...]


class InstanceMapBackend(Protocol):
    def integrate(self, frame: FrameInput) -> Tuple[AssociationResult, ...]: ...

    def raycast_instances(self, frame: FrameInput) -> np.ndarray: ...

    def instances(self) -> Dict[int, InstanceState]: ...

    def update_semantics(
        self,
        instance_id: int,
        embedding: np.ndarray,
        weight: float,
        view_coverage: Optional[np.ndarray] = None,
    ) -> None: ...

    def export_evaluation_surface(self, output_path: str) -> None: ...

    def memory_bytes(self) -> int: ...
