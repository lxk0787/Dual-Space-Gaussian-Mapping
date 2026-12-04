"""Dataset-neutral outdoor semantic mapping utilities."""

from .semantic_map import (
    GeometryView,
    GaussianSemanticConfig,
    GaussianSemanticMap,
    SemanticFrame,
    SemanticPrediction,
    SparseVoxelSemanticMap,
    aggregate_rayfronts_voxel_labels,
    align_prediction_knn,
    semantic_metrics,
)
from .lidar_geometry import (
    OrganizedLidarConfig,
    OrganizedLidarProjector,
    organized_lidar_config_from_mapping,
)
from .tartanground import TartanGroundDataset, TartanGroundDatasetConfig
from .ovi_adapter import OviOutdoorProtocol, encode_depth_uint16
from .kitti360 import (
    KITTI360_URLS,
    Kitti360Dataset,
    Kitti360DatasetConfig,
    kitti360_remote_archives,
    kitti360_subset_members,
    sequence_name,
)
from .semantic_kitti import (
    SEMANTICKITTI_MOVING_RAW_IDS,
    SEMANTICKITTI_OTHER_RAW_IDS,
    SEMANTICKITTI_TEST_SEQUENCES,
    SEMANTICKITTI_THING_RAW_IDS,
    SEMANTICKITTI_TRAIN_SEQUENCES,
    SEMANTICKITTI_VALID_SEQUENCES,
    SemanticKittiDataset,
    SemanticKittiDatasetConfig,
    pack_panoptic_labels,
    semantic_kitti_sequence_name,
    unpack_panoptic_labels,
)
from .mask_refinement import (
    MaskRefinementConfig,
    pack_binary_masks,
    refine_with_class_agnostic_masks,
    unpack_binary_masks,
)
from .region_semantic_fusion import (
    RegionSemanticFusionConfig,
    fuse_radseg_ovo_regions,
)
from .semantic_hypotheses import reversible_top2_hypotheses
from .config import (
    gaussian_semantic_config_from_mapping,
    load_extended_benchmark_json,
)
from .proposals import (
    OutdoorProposalConfig,
    OutdoorProposalFrame,
    findanything_official_nms,
    load_proposal_frame,
    save_proposal_frame,
    select_overlapping_proposals,
)

__all__ = [
    "GaussianSemanticConfig",
    "GaussianSemanticMap",
    "SemanticFrame",
    "GeometryView",
    "OrganizedLidarConfig",
    "OrganizedLidarProjector",
    "organized_lidar_config_from_mapping",
    "SemanticPrediction",
    "SparseVoxelSemanticMap",
    "aggregate_rayfronts_voxel_labels",
    "align_prediction_knn",
    "TartanGroundDataset",
    "TartanGroundDatasetConfig",
    "OviOutdoorProtocol",
    "encode_depth_uint16",
    "KITTI360_URLS",
    "Kitti360Dataset",
    "Kitti360DatasetConfig",
    "kitti360_remote_archives",
    "kitti360_subset_members",
    "sequence_name",
    "SEMANTICKITTI_MOVING_RAW_IDS",
    "SEMANTICKITTI_OTHER_RAW_IDS",
    "SEMANTICKITTI_TEST_SEQUENCES",
    "SEMANTICKITTI_THING_RAW_IDS",
    "SEMANTICKITTI_TRAIN_SEQUENCES",
    "SEMANTICKITTI_VALID_SEQUENCES",
    "SemanticKittiDataset",
    "SemanticKittiDatasetConfig",
    "pack_panoptic_labels",
    "semantic_kitti_sequence_name",
    "unpack_panoptic_labels",
    "MaskRefinementConfig",
    "pack_binary_masks",
    "refine_with_class_agnostic_masks",
    "unpack_binary_masks",
    "RegionSemanticFusionConfig",
    "fuse_radseg_ovo_regions",
    "reversible_top2_hypotheses",
    "gaussian_semantic_config_from_mapping",
    "load_extended_benchmark_json",
    "semantic_metrics",
    "OutdoorProposalConfig",
    "OutdoorProposalFrame",
    "findanything_official_nms",
    "load_proposal_frame",
    "save_proposal_frame",
    "select_overlapping_proposals",
]
