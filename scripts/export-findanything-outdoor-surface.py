#!/usr/bin/env python3
"""Decode exact native identities on one registered full outdoor scene."""
import argparse
import json
from pathlib import Path
import numpy as np
from gmmapro.evaluation.findanything_native import load_findanything_native_surface, load_findanything_text_queries, categorize_findanything_objects
from gmmapro.outdoor.findanything_gt_input import record

COMMON_SUITE=Path(__file__).resolve().parents[1]/'configs/benchmark/outdoor_common_environments_v1.json'


def validate(info, scene):
    if info.get('gt_semantics_instances_accessed') is not False or info.get('status') != 'complete':
        raise ValueError('complete sensor-only input required')
    ids = [r['frame_id'] for r in info['frames']]
    if scene == 'semantickitti_08':
        okay = info['sequence'] == 8 and info['max_depth_m'] == 80 and ids == list(range(4071))
    elif scene == 'kitti360_0000':
        expected = json.loads(Path('/runs/kitti360-v22-public9/seq0000/seed-0/manifest.json').read_text())['selected_frames']
        okay = info.get('dataset') == 'KITTI-360' and info['sequence'] == 0 and info['max_depth_m'] == 80 and ids == expected
    elif scene.startswith('tartanground_') and scene.endswith('_P0000'):
        name=scene.split('_')[1]
        ends={'Downtown':1125,'ConstructionSite':621,'AbandonedCable':1587}
        common=json.loads(COMMON_SUITE.read_text())
        ends.update({name:entry['end'] for name,entry in common['scenes'].items()})
        if name not in ends:raise ValueError('unregistered full source scene')
        end=ends[name]
        okay = info.get('dataset') == 'TartanGround' and info.get('scene') == name and info.get('trajectory') == 'Data_omni/P0000' and info['max_depth_m'] == 100 and ids == list(range(0,end,11))
    else:
        okay = False
    if not okay:
        raise ValueError('full registered source mismatch')
    return len(ids)


def main():
    script_at_start = record(__file__)
    import gmmapro.evaluation.findanything_native as native_module
    decoder_at_start = record(native_module.__file__)
    p = argparse.ArgumentParser()
    p.add_argument('--source-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--text-queries', type=Path, required=True)
    p.add_argument('--scene', required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    source_path = a.source_run/'manifest.json'
    source = json.loads(source_path.read_text())
    input_path = Path(source['input']['path'])
    if record(input_path)['sha256'] != source['input']['sha256']:
        raise ValueError('input changed')
    info = json.loads(input_path.read_text())
    count = validate(info, a.scene)
    c = source['completion']
    if source['status'] != 'complete' or c['selected_frames'] != count or c['async_frame_drops'] != 0 or source['network_input'] != 'canonical-640x480':
        raise ValueError('complete no-drop canonical native run required')
    feature_sha = source['models']['vl-vision-model.pt']['sha256']
    if feature_sha != 'fbd6423f00f9389a3c9ada9d5b49205ac935afcc6a32230d2c061f057e3907fa':
        raise ValueError('frozen feature model mismatch')
    surface = load_findanything_native_surface(a.source_run/'native', query_from_mesh=np.eye(4),
        mesh_coordinate_frame=info['coordinate_frame'], query_coordinate_frame=info['coordinate_frame'], allow_orphan_objects=True,
        invalid_feature_policy='unknown', fast_ascii=True)
    queries = load_findanything_text_queries(a.text_queries, feature_model_sha256=feature_sha)
    category, confidence = categorize_findanything_objects(surface.bank, queries, invalid_feature_policy='unknown')
    labels = np.r_[np.uint32(0), category][surface.bank_indices]
    a.output.mkdir(parents=True)
    out = a.output/'surface.npz'
    np.savez_compressed(out, xyz=surface.xyz, labels=labels, instance_ids=surface.bank_indices)
    np.savez_compressed(a.output/'object_bank.npz', submap_ids=surface.bank.submap_ids,
        object_ids=surface.bank.object_ids, features=surface.bank.features, category=category, confidence=confidence)
    manifest = dict(status='complete', scene=a.scene, frames=count, selected_frames=[r['frame_id'] for r in info['frames']],
        native_instance_ids=True, gt_used=False, input=record(input_path), source=record(source_path),
        surface=record(out), script=script_at_start, decoder=decoder_at_start, text_queries=record(a.text_queries),
        vertices=len(surface.xyz), objects=len(category), orphan_identities=list(surface.orphan_object_identities),
        invalid_feature_identities=list(surface.invalid_feature_identities),
        invalid_feature_policy='Native nonfinite/zero-norm features decode to unknown; retain all geometry and identities, no fabricated descriptor',
        mesh_reader='native scalar ASCII vertex-only fast path; same float32 XYZ/int IDs; faces not consumed by point evaluator',
        unknown_feature_objects=int(np.count_nonzero(category == 0)),
        orphan_policy='retain CSV-only object identities but never invent missing geometry',
        protocol_note='Retrospective native object mesh export. Dataset-adapted sensor input, no claim of unpublished paper protocol reproduction')
    if a.scene.startswith('tartanground_'):manifest['registered_common_suite']=record(COMMON_SUITE)
    (a.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(vertices=len(surface.xyz), objects=len(category), frames=count)))


if __name__ == '__main__':
    main()
