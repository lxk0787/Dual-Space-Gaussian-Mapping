#!/usr/bin/env python3
"""Matched seq08 100-frame retrospective diagnostic; never a causal main table."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np

from gmmapro.evaluation.outdoor_common import (CommonSurfaceEvaluator, OutdoorCommonProtocol,
    COMMON_TAXONOMY, common_semantic_ids, assert_comparable)
from gmmapro.evaluation.outdoor_queries import semantickitti_packet
from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES, remap_official, semantic_metrics_from_confusion
from gmmapro.evaluation.findanything_native import (load_findanything_native_surface,
    load_findanything_text_queries, categorize_findanything_objects)
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig
from gmmapro.outdoor.findanything_gt_input import record

GM = Path("/runs/semantickitti-v46-committed-support-dev100/seq08/seed-0")
RAY = Path("/runs/semantickitti-rayfronts-80m-dev100/seq08")
FEATURE_SHA = "fbd6423f00f9389a3c9ada9d5b49205ac935afcc6a32230d2c061f057e3907fa"
TEXT = Path("/runs/findanything-text/semantickitti19-official-weight-local-prompt-v1.npz")


def read(path): return json.loads(Path(path).read_text())


def write(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")


def summarize(rows, class_count, native_instances):
    result = {}
    for scope in rows[0]["scopes"]:
        valid = [row["scopes"][scope] for row in rows if row["scopes"][scope]["status"] == "complete"]
        if not valid:
            result[scope] = dict(status="no_eligible_queries", frames=0)
            continue
        confusion = np.sum([np.asarray(row["semantic"]["confusion"], np.int64) for row in valid], axis=0)
        semantic = semantic_metrics_from_confusion(confusion, class_count=class_count)
        semantic["miou_fixed_taxonomy"] = float(np.mean(semantic["class_iou"]))
        semantic["miou_gt_present_diagnostic"] = semantic.pop("miou")
        count = sum(row["evaluated_points"] for row in valid)
        semantic["unknown_prediction_fraction"] = sum(row["semantic"]["unknown_prediction_fraction"]*row["evaluated_points"] for row in valid)/count
        instance = None
        if native_instances:
            objects = [row["instance"] for row in valid]
            miou = [r["matched_instance_miou"] for r in objects if r["matched_instance_miou"] is not None]
            instance = dict(matched_instance_miou=float(np.mean(miou)) if miou else None,
                frames_with_gt_instances=len(miou),
                metrics={key:float(np.mean([r["metrics"][key] for r in objects])) for key in objects[0]["metrics"]})
        result[scope] = dict(status="complete", frames=len(valid), evaluated_points=count,
            semantic=semantic, instance=instance, instance_status="native output IDs; no semantic gate" if native_instances else "not implemented by native method; NOT measured as zero")
    return result


def main(args):
    gm_root=args.gmmap_run
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    manifest = dict(schema="outdoor-common-dev100-v1", status="running", failures=[],
        scope="SemanticKITTI08 frames0-99 seed0 retrospective development diagnostic",
        causal_evaluation=False, scene_bootstrap_ci=None, seed_std=None,
        method_comparison="same raw sensor availability, poses, frames, query/eval; method-native frontend and depth allowed",
        paper_reproduction=False, sources=[], code=[record(__file__),
            record(Path(__file__).parents[1]/"src/gmmapro/evaluation/outdoor_queries.py"),
            record(Path(__file__).parents[1]/"src/gmmapro/evaluation/outdoor_common.py")])
    try:
        native = read(args.findanything_run/"manifest.json")
        if native["status"] != "complete" or native["completion"]["selected_frames"] != 100 or native["completion"]["async_frame_drops"]:
            raise ValueError("complete native 100-frame run required")
        native_input = read(native["input"]["path"])
        if [r["frame_id"] for r in native_input["frames"]] != list(range(100)) or native_input["max_depth_m"] != 80:
            raise ValueError("FindAnything input frames/range mismatch")
        for source in (gm_root/"manifest.json", RAY/"manifest.json"):
            if read(source)["selected_frames"] != list(range(100)): raise ValueError("baseline frame mismatch")
        surface = load_findanything_native_surface(args.findanything_run/"native", query_from_mesh=np.eye(4),
            mesh_coordinate_frame="semantickitti_world", query_coordinate_frame="semantickitti_world",
            allow_orphan_objects=args.allow_orphan_findanything_objects)
        queries = load_findanything_text_queries(TEXT, feature_model_sha256=FEATURE_SHA)
        category, confidence = categorize_findanything_objects(surface.bank, queries)
        raw_labels = np.r_[np.uint32(0), category][surface.bank_indices]
        native_surface = args.output/"findanything_surface.npz"
        np.savez_compressed(native_surface, xyz=surface.xyz, labels=raw_labels, instance_ids=surface.bank_indices)
        find_name="findanything_canonical_80m" if native.get("network_input")=="canonical-640x480" else "findanything_native_80m"
        methods = {args.gmmap_name: gm_root/"raw_predictions/gmmap.npz", "rayfronts_80m": RAY/"rayfronts_surface.npz",
                   find_name: native_surface}
        manifest.update(sources=[record(p) for p in (gm_root/"manifest.json", RAY/"manifest.json", args.findanything_run/"manifest.json", TEXT)],
                        method_sources={key:record(path) for key,path in methods.items()},
                        findanything_objects=len(category), findanything_source_artifacts=[record(p) for p in surface.source_paths],
                        findanything_orphan_csv_objects=list(surface.orphan_object_identities),
                        orphan_policy="all CSV features/IDs retained in bank; absent mesh support is unqueryable, not fabricated or silently deleted",
                        findanything_text_query_note="official vision-aligned local prompt v1, not unpublished paper adapter",
                        missing_baselines=["OVI and NACLIP on this matched seq08 100-frame prefix"])
        dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(root=args.dataset_root, sequence=8, start=0, end=100, max_depth_m=80.))
        vocabularies = {"native19": ({i:OFFICIAL_CLASS_NAMES[i] for i in range(1,20)}, tuple(range(1,9))),
                        "common13_secondary": (COMMON_TAXONOMY, (9,10,11,12,13))}
        mapping = {"native19": remap_official, "common13_secondary": lambda x:common_semantic_ids(x,"semantickitti")}
        engines = {}
        for method,path in methods.items():
            with np.load(path, allow_pickle=False) as data:
                ids = data["instance_ids"] if "instance_ids" in data else np.zeros(len(data["xyz"]),np.uint32)
                engines[method] = CommonSurfaceEvaluator(data["xyz"], data["labels"], ids)
        rows = {}; query_records=[]
        query_dir=args.output/"queries";query_dir.mkdir()
        row_dir=args.output/"frame_metrics";row_dir.mkdir()
        for frame in range(100):
            packet, provenance = semantickitti_packet(dataset, frame, depth_tolerance_m=.5)
            query_path=query_dir/f"{frame:06d}.npz";np.savez_compressed(query_path,**packet)
            query_records.append(dict(packet=record(query_path), provenance=provenance))
            raw = packet.pop("gt_semantic_raw")
            for vocab,(taxonomy,things) in vocabularies.items():
                p=dict(packet,gt_semantic=mapping[vocab](raw),taxonomy=taxonomy,thing_ids=things,
                    dataset="semantickitti",sequence="08",frame_id=frame,snapshot_last_frame=99)
                for radius in (.25,.5,1.):
                    protocol=OutdoorCommonProtocol(temporal_mode="retrospective",max_projection_distance_m=radius)
                    reference=None
                    for method in methods:
                        start=time.perf_counter();row=engines[method].evaluate(**p,protocol=protocol,semantic_mapping=mapping[vocab])
                        if reference is not None: assert_comparable(reference,row)
                        reference=row
                        if method=="rayfronts_80m":
                            for scope in row["scopes"].values():scope["instance"]=None
                        row["evaluation_wall_s"]=time.perf_counter()-start
                        key=f"{method}/{vocab}/radius-{radius:g}m"
                        rows.setdefault(key,[]).append(row)
                        write(row_dir/f"{frame:06d}-{key.replace('/','--')}.json",row)
            if frame%20==0: print(f"evaluated common queries {frame+1}/100",flush=True)
        aggregate={key:summarize(value,19 if "/native19/" in key else 13,not key.startswith("rayfronts_")) for key,value in rows.items()}
        write(args.output/"aggregate.json",aggregate)
        write(args.output/"query_manifest.json",query_records)
        manifest.update(status="complete", frames=100, depth_visibility_tolerance_m=.5,
            instance_caveat="common category-agnostic no-semantic-gate diagnostic; official semantic-gated instance/PQ separate",
            aggregate=record(args.output/"aggregate.json"), query_manifest=record(args.output/"query_manifest.json"))
    except BaseException as error:
        manifest.update(status="failed",failures=[dict(type=type(error).__name__,message=str(error))]);raise
    finally: write(args.output/"manifest.json",manifest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",type=Path,default=Path("/data/datasets/semantic_kitti"))
    parser.add_argument("--findanything-run",type=Path,default=Path("/runs/findanything-foundation-dev100/runtime-80m-r2"))
    parser.add_argument("--gmmap-run",type=Path,default=GM)
    parser.add_argument("--rayfronts-run",type=Path,default=RAY,
        help="completed RayFronts-family SemanticKITTI run containing rayfronts_surface.npz")
    parser.add_argument("--gmmap-name",default="gmmap_v46")
    parser.add_argument("--allow-orphan-findanything-objects",action="store_true",
        help="explicit diagnostic mode: retain unqueryable CSV objects and report every orphan ID")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    # Keep the original pinned default but permit a separately manifested
    # external encoder condition; the protocol and all query packets remain
    # identical.
    globals()["RAY"] = args.rayfronts_run
    main(args)
