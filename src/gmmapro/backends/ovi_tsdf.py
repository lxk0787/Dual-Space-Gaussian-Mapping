from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from gmmapro.contracts import AssociationResult, FrameInput, InstanceState


class OviTsdfBackend:
    """Thin adapter preserving the official OVI-MAP TSDF execution path."""

    def __init__(
        self,
        gsm_node,
        mesh_exporter: Optional[Callable[[str], None]] = None,
        memory_reporter: Optional[Callable[[], int]] = None,
        instance_validity_threshold: float = 0.1,
    ) -> None:
        self._gsm_node = gsm_node
        self._mesh_exporter = mesh_exporter
        self._memory_reporter = memory_reporter
        self._instance_validity_threshold = float(instance_validity_threshold)
        if self._instance_validity_threshold < 0.0:
            raise ValueError("instance validity threshold must be non-negative")
        self._instances: Dict[int, InstanceState] = {}
        self._semantic_sums: Dict[int, np.ndarray] = {}
        self._last_frame: Optional[FrameInput] = None
        self._last_frame_associations: Dict[str, object] = {}

    def integrate(self, frame: FrameInput) -> Tuple[AssociationResult, ...]:
        if not frame.entities:
            raise ValueError(
                "OVI TSDF backend requires the unchanged upstream lifted segments"
            )
        for entity in frame.entities:
            segment = entity.upstream_segment
            if segment is None:
                raise ValueError("lifted entity is missing its upstream OVI segment")
            self._gsm_node.insertSegmentsOpen(
                segment.points,
                segment.box_points,
                segment.instance_label,
                segment.class_label,
                segment.sem_feat,
                segment.inst_confidence,
                segment.overlap_ratio,
                frame.world_from_camera,
                segment.is_thing,
                segment.segment_label,
            )
        known_instances = set(self._instances)
        self._gsm_node.integrateFrame()
        self._last_frame = frame
        # Newer bindings expose the exact global instance chosen for every
        # inserted segment.  The reference OVI path does not consume this
        # return value; the controlled OVI-association/GMMap-representation
        # condition does.  Never approximate this with a LabelVoxel raycast.
        if not hasattr(self._gsm_node, "frameInstanceAssociations"):
            self._last_frame_associations = {}
            return ()
        packet = dict(self._gsm_node.frameInstanceAssociations(
            self._instance_validity_threshold
        ))
        ids = tuple(int(value) for value in packet["segment_global_instance_ids"])
        if len(ids) != len(frame.entities):
            raise RuntimeError(
                "OVI association packet has {} IDs for {} inserted segments".format(
                    len(ids), len(frame.entities)
                )
            )
        self._last_frame_associations = packet
        results = []
        for entity, instance_id in zip(frame.entities, ids):
            if instance_id <= 0:
                continue
            self._instances.setdefault(instance_id, InstanceState(instance_id))
            results.append(AssociationResult(
                instance_id=instance_id,
                score=1.0,
                is_new_instance=instance_id not in known_instances,
                component_votes=(),
            ))
        return tuple(results)

    def frame_instance_associations(self) -> Dict[str, object]:
        """Return a defensive copy of the latest exact OVI ID decision."""
        return dict(self._last_frame_associations)

    def raycast_instances(self, frame: FrameInput) -> np.ndarray:
        labels = self._gsm_node.raycastInstancePredictions(
            frame.world_from_camera,
            np.asarray(frame.entity_masks, dtype=np.int32),
            np.asarray(frame.depth_m, dtype=np.float32),
        )
        labels = np.asarray(labels)
        for instance_id in np.unique(labels):
            if int(instance_id) != 0:
                self._instances.setdefault(
                    int(instance_id), InstanceState(int(instance_id))
                )
        return labels

    def instances(self) -> Dict[int, InstanceState]:
        return self._instances

    def update_semantics(
        self,
        instance_id: int,
        embedding: np.ndarray,
        weight: float,
        view_coverage: Optional[np.ndarray] = None,
    ) -> None:
        state = self._instances.setdefault(instance_id, InstanceState(instance_id))
        embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if embedding.size == 0 or not np.all(np.isfinite(embedding)) or weight <= 0.0:
            raise ValueError("semantic observation must be finite and positively weighted")
        semantic_sum = self._semantic_sums.get(instance_id)
        if semantic_sum is None:
            semantic_sum = np.zeros_like(embedding, dtype=np.float64)
        if semantic_sum.shape != embedding.shape:
            raise ValueError("semantic embedding dimension changed for an object")
        semantic_sum += embedding.astype(np.float64) * float(weight)
        self._semantic_sums[instance_id] = semantic_sum
        state.semantic_weight += float(weight)
        state.semantic_embedding = (
            semantic_sum / max(float(np.linalg.norm(semantic_sum)), 1.0e-12)
        ).astype(np.float32)
        if view_coverage is not None:
            coverage = np.asarray(view_coverage, dtype=np.uint8)
            if state.view_coverage is None:
                state.view_coverage = coverage.copy()
            elif state.view_coverage.shape != coverage.shape:
                raise ValueError("view coverage shape changed for an object")
            else:
                np.maximum(state.view_coverage, coverage, out=state.view_coverage)

    def export_evaluation_surface(self, output_path: str) -> None:
        if self._mesh_exporter is None:
            raise RuntimeError("OVI mesh exporter callback was not configured")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        self._mesh_exporter(output_path)

    def memory_bytes(self) -> int:
        return int(self.memory_breakdown()["total_accounted"])

    def memory_breakdown(self) -> Dict[str, int]:
        native = 0
        if hasattr(self._gsm_node, "mapStatistics"):
            native = int(self._gsm_node.mapStatistics()["total_accounted_bytes"])
        elif self._memory_reporter is not None:
            native = int(self._memory_reporter())
        object_table = 0
        for state in self._instances.values():
            object_table += 8  # instance ID and semantic weight accounting.
            if state.semantic_embedding is not None:
                object_table += int(state.semantic_embedding.nbytes)
            if state.view_coverage is not None:
                object_table += int(state.view_coverage.nbytes)
        return {
            "tsdf_label_layers": native,
            "object_table": object_table,
            "total_accounted": native + object_table,
        }

    def statistics(self) -> Dict[str, int]:
        if not hasattr(self._gsm_node, "mapStatistics"):
            return {"objects": len(self._instances)}
        result = dict(self._gsm_node.mapStatistics())
        result["objects"] = len(self._instances)
        return result

    def save_artifacts(self, output_directory: str) -> Dict[str, int]:
        if not hasattr(self._gsm_node, "saveMapState"):
            raise RuntimeError("consistent_gsm lacks benchmark map serialization")
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        native_path = output_directory / "map.ovi_tsdf"
        native_result = dict(self._gsm_node.saveMapState(str(native_path)))

        instance_ids = np.asarray(sorted(self._instances), dtype=np.uint32)
        embedding_dimension = max(
            (
                state.semantic_embedding.size
                for state in self._instances.values()
                if state.semantic_embedding is not None
            ),
            default=0,
        )
        coverage_shape = next(
            (
                state.view_coverage.shape
                for state in self._instances.values()
                if state.view_coverage is not None
            ),
            (0, 0),
        )
        embeddings = np.zeros((len(instance_ids), embedding_dimension), np.float32)
        semantic_weights = np.zeros(len(instance_ids), np.float64)
        coverages = np.zeros((len(instance_ids),) + tuple(coverage_shape), np.uint8)
        for row, instance_id in enumerate(instance_ids):
            state = self._instances[int(instance_id)]
            semantic_weights[row] = state.semantic_weight
            if state.semantic_embedding is not None:
                embeddings[row] = state.semantic_embedding
            if state.view_coverage is not None:
                if state.view_coverage.shape != coverage_shape:
                    raise ValueError("object view coverage shapes differ at serialization")
                coverages[row] = state.view_coverage
        object_path = output_directory / "object_table.npz"
        np.savez(
            object_path,
            format_version=np.asarray([1], dtype=np.uint32),
            instance_ids=instance_ids,
            semantic_weights=semantic_weights,
            semantic_embeddings=embeddings,
            view_coverage=coverages,
        )
        native_bytes = int(native_result["map_state_bytes"])
        object_bytes = object_path.stat().st_size
        return {
            "native_map_serialized": native_bytes,
            "object_table_serialized": object_bytes,
            "total_serialized": native_bytes + object_bytes,
            "native_map_format": native_result["map_state_format"],
        }

    def clear_temporary_memory(self) -> None:
        self._gsm_node.clearTemporaryMemory()
