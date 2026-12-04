"""Category-agnostic multi-view instance-track stabilization."""

from .observation_graph import (
    ObservationGraphConfig,
    TrackGeometry,
    TrackObservationGraph,
    TrackOptimization,
    merge_instance_semantics,
)

__all__ = [
    "ObservationGraphConfig",
    "TrackGeometry",
    "TrackObservationGraph",
    "TrackOptimization",
    "merge_instance_semantics",
    "ObservationReplayCache",
    "ObservationReplayPacket",
    "TrackFirstAssociation",
    "TrackFirstConfig",
    "TrackObservation",
    "ProjectionContext",
]
from .track_first import (
    ProjectionContext, TrackFirstAssociation, TrackFirstConfig, TrackObservation,
)
from .replay import ObservationReplayCache, ObservationReplayPacket
from .sparse_ot import (
    SparseTransportConfig, SparseTransportResult, SparseWindowTransport,
)
from .gaussian_trace import GaussianInstanceTrace, GaussianInstanceTraceConfig
from .lineage_merge_auditor import (
    LineageAuditObservation,
    LineageMergeAuditConfig,
    ReversibleLineageMergeAuditor,
)

__all__.extend([
    "SparseTransportConfig", "SparseTransportResult", "SparseWindowTransport",
    "GaussianInstanceTrace", "GaussianInstanceTraceConfig",
    "LineageAuditObservation", "LineageMergeAuditConfig",
    "ReversibleLineageMergeAuditor",
])
