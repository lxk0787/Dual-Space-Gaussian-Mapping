"""Deterministic, pickle-free observation replay cache."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gmmapro.contracts import AssociationResult, FrameInput, LiftedEntity


@dataclass(frozen=True)
class ObservationReplayPacket:
    frame: FrameInput
    component_ids: np.ndarray
    component_scores: np.ndarray
    native_raycast: np.ndarray
    decoded_raycast: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint32))
    component_offsets: np.ndarray = field(default_factory=lambda: np.zeros(1, np.uint64))
    association_instance_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint32))
    association_scores: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    association_is_new: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint8))
    depth_consistency: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    visible_fraction: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))


class ObservationReplayCache:
    """One compressed NPZ per frame, containing no Python object arrays."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def write(self, packet: ObservationReplayPacket) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        frame = packet.frame
        entities = tuple(frame.entities)
        point_offsets = [0]
        points = []
        masks = []
        source_ids = []
        region_offsets = [0]
        region_ids = []
        for entity in entities:
            entity_points = np.asarray(entity.points_world, np.float32).reshape(-1, 3)
            points.append(entity_points)
            point_offsets.append(point_offsets[-1] + len(entity_points))
            masks.append(np.asarray(entity.mask, np.uint8))
            upstream = entity.upstream_segment
            source_ids.append(int(getattr(upstream, "source_cropformer_id", 0) or 0))
            regions = tuple(int(value) for value in getattr(upstream, "structural_region_ids", ()))
            region_ids.extend(regions)
            region_offsets.append(region_offsets[-1] + len(regions))
        path = self.root / f"frame-{int(frame.frame_id):06d}.npz"
        np.savez_compressed(
            path,
            schema_version=np.asarray([2], np.uint32),
            frame_id=np.asarray([frame.frame_id], np.int64),
            depth_m=np.asarray(frame.depth_m, np.float32),
            pose=np.asarray(frame.world_from_camera, np.float32),
            intrinsics=np.asarray(frame.intrinsics, np.float32),
            entity_masks=np.asarray(frame.entity_masks, np.int32),
            constraint_masks=(np.asarray(frame.constraint_masks, np.int32) if frame.constraint_masks is not None else np.empty(0, np.int32)),
            entity_ids=np.asarray([item.entity_id for item in entities], np.int64),
            entity_is_thing=np.asarray([item.is_thing for item in entities], np.uint8),
            entity_points=(np.concatenate(points) if points else np.empty((0, 3), np.float32)),
            entity_point_offsets=np.asarray(point_offsets, np.uint64),
            entity_mask_values=(np.stack(masks) if masks else np.empty((0,) + frame.depth_m.shape, np.uint8)),
            source_cropformer_ids=np.asarray(source_ids, np.int32),
            structural_region_ids=np.asarray(region_ids, np.int32),
            structural_region_offsets=np.asarray(region_offsets, np.uint64),
            component_ids=np.asarray(packet.component_ids, np.uint64),
            component_scores=np.asarray(packet.component_scores, np.float32),
            component_offsets=np.asarray(packet.component_offsets, np.uint64),
            association_instance_ids=np.asarray(packet.association_instance_ids, np.uint32),
            association_scores=np.asarray(packet.association_scores, np.float32),
            association_is_new=np.asarray(packet.association_is_new, np.uint8),
            depth_consistency=np.asarray(packet.depth_consistency, np.float32),
            visible_fraction=np.asarray(packet.visible_fraction, np.float32),
            native_raycast=np.asarray(packet.native_raycast, np.uint32),
            decoded_raycast=np.asarray(packet.decoded_raycast, np.uint32),
        )
        return path

    def read(self, frame_id: int) -> ObservationReplayPacket:
        data = np.load(self.root / f"frame-{int(frame_id):06d}.npz", allow_pickle=False)
        if int(data["schema_version"][0]) != 2:
            raise ValueError("unsupported observation replay schema")
        point_offsets = data["entity_point_offsets"]
        region_offsets = data["structural_region_offsets"]
        entities = []
        for index, entity_id in enumerate(data["entity_ids"]):
            point_slice = slice(int(point_offsets[index]), int(point_offsets[index + 1]))
            region_slice = slice(int(region_offsets[index]), int(region_offsets[index + 1]))
            upstream = SimpleNamespace(
                source_cropformer_id=int(data["source_cropformer_ids"][index]),
                structural_region_ids=tuple(int(value) for value in data["structural_region_ids"][region_slice]),
            )
            entities.append(LiftedEntity(
                int(entity_id), data["entity_mask_values"][index].astype(bool),
                data["entity_points"][point_slice], bool(data["entity_is_thing"][index]),
                upstream,
            ))
        constraint = data["constraint_masks"]
        shape = data["depth_m"].shape
        frame = FrameInput(
            int(data["frame_id"][0]), np.empty(shape + (3,), np.uint8),
            data["depth_m"], data["pose"], data["intrinsics"], data["entity_masks"],
            tuple(entities), constraint if constraint.size else None,
        )
        return ObservationReplayPacket(
            frame=frame,
            component_ids=data["component_ids"],
            component_scores=data["component_scores"],
            native_raycast=data["native_raycast"],
            decoded_raycast=data["decoded_raycast"],
            component_offsets=data["component_offsets"],
            association_instance_ids=data["association_instance_ids"],
            association_scores=data["association_scores"],
            association_is_new=data["association_is_new"],
            depth_consistency=data["depth_consistency"],
            visible_fraction=data["visible_fraction"],
        )

    @staticmethod
    def associations(packet: ObservationReplayPacket):
        offsets = np.asarray(packet.component_offsets, np.uint64)
        if len(offsets) != len(packet.association_instance_ids) + 1:
            raise ValueError("replay association/component offsets differ")
        results = []
        for index, instance_id in enumerate(packet.association_instance_ids):
            start, end = int(offsets[index]), int(offsets[index + 1])
            results.append(AssociationResult(
                int(instance_id), float(packet.association_scores[index]),
                bool(packet.association_is_new[index]),
                tuple(
                    (int(component_id), float(score))
                    for component_id, score in zip(
                        packet.component_ids[start:end], packet.component_scores[start:end]
                    )
                ),
            ))
        return tuple(results)
