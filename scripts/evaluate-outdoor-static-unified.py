#!/usr/bin/env python3
"""Frozen static protocol trial on reused full maps, no model/geometry execution."""
import argparse
import json
import subprocess
from pathlib import Path
import sys
import numpy as np

from gmmapro.evaluation.outdoor_static import FiveNeighborProjector, score_packet, aggregate_packets, static_mask
from gmmapro.evaluation.outdoor_queries import kitti360_packet, semantickitti_packet
from gmmapro.evaluation.outdoor_common import COMMON_TAXONOMY, common_semantic_ids, _array_digest
from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES, remap_official
from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig, SEMANTICKITTI_MOVING_RAW_IDS
from gmmapro.outdoor.kitti360 import Kitti360Dataset, Kitti360DatasetConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, '/data/external/kitti360Scripts')


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def surfaces(dataset):
    u18 = Path('/runs/outdoor-u18-road-odds-20260922/full-'+dataset)
    base = Path('/runs/outdoor-fullscene-baselines-20260914')
    return {
        'U18': (u18/'raw_predictions/gmmap.npz', True),
        'U7': (Path('/runs/outdoor-common-environments-v1/full-U7-'+dataset)/'raw_predictions/gmmap.npz', True),
        'RayFronts': (Path('/runs/postdeadline-20260912-baselines/kitti360-public9-v22-matched/seq0000/rayfronts/raw_predictions.npz')
            if dataset == 'kitti360' else Path('/runs/deadline-20260912-outdoor-baselines/rayfronts-public-full80m/seq08/rayfronts_surface.npz'), False),
        'OVI-adapted': (base/'ovi-kitti360-evaluation/raw_predictions.npz'
            if dataset == 'kitti360' else base/'ovi-semantickitti-evaluation/ovi_native_semantickitti_surface.npz', True),
        'FindAnything-adapted': (base/('findanything-'+dataset+'-surface')/'surface.npz', True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['kitti360','semantickitti'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--moving-ids', type=Path,
        help='KITTI packed global ID JSON list from XML audit; forbidden for SemanticKITTI (upper IDs reused)')
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    config_path = ROOT/'configs/benchmark/outdoor_static_unified_v2.json'
    config = json.loads(config_path.read_text())
    if (a.dataset == 'kitti360') != (a.moving_ids is not None):
        raise ValueError('XML moving-ID audit required only for KITTI; global upper16 exclusion forbidden for SK')
    moving_ids = json.loads(a.moving_ids.read_text()) if a.moving_ids else []
    if not isinstance(moving_ids, list):
        raise ValueError('moving IDs must be a JSON list')
    source = Path('/runs/outdoor-u18-road-odds-20260922/full-'+a.dataset)/'manifest.json'
    full_frames = json.loads(source.read_text())['selected_frames']
    chosen = [full_frames[i] for i in np.rint(np.linspace(0, len(full_frames)-1, config['pilot_frames_per_sequence'])).astype(int)]
    manifest = dict(status='running', dataset=a.dataset, temporal_mode='retrospective',
        selected_frames=chosen, full_input_frames=len(full_frames), snapshot_last_frame=max(full_frames),
        missing_frames=[], failures=[], sources={}, query_packets=[],
        frozen_config=record(config_path), mapping_manifest=record(source), moving_id_audit=record(a.moving_ids) if a.moving_ids else None,
        integration_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
        evaluation_code=[record(__file__), record(ROOT/'src/gmmapro/evaluation/outdoor_static.py'),
            record(ROOT/'src/gmmapro/evaluation/outdoor_queries.py')],
        software=dict(python=sys.version, numpy=np.__version__), gpu_used=False,
        seed=0, seed_std=None, scene_bootstrap_ci=None,
        limitations=['not full-sequence evaluation','final-map future evidence allowed',
            'adapted baselines, not authors native leaderboard scores','native surface densities differ',
            'static GT filtering does not remove dynamic geometry from saved predicted maps',
            'KITTI PLY and SK scan annotation densities differ; no cross-dataset pooled score'])
    write(a.output/'resolved_config.json',config)
    write(a.output/'manifest.json',manifest)
    try:
        if a.dataset == 'kitti360':
            data = Kitti360Dataset(Kitti360DatasetConfig(Path('/data/datasets/kitti360'), end=11468))
            from kitti360scripts.helpers.labels import labels
            taxonomy = {l.id:l.name for l in labels if not l.ignoreInEval and l.name not in ('sky','rider','bus','train')}
            things = [11,24,25,26,27,28,31,32,33]
            mapping = lambda raw: raw
        else:
            data = SemanticKittiDataset(SemanticKittiDatasetConfig(Path('/data/datasets/semantic_kitti'), end=4071, max_depth_m=80))
            taxonomy = {i:OFFICIAL_CLASS_NAMES[i] for i in range(1,20)}
            things, mapping = list(range(1,9)), remap_official
        packets = []
        for frame in chosen:
            try:
                packet, metadata = (kitti360_packet(data, frame) if a.dataset == 'kitti360' else semantickitti_packet(data, frame))
            except (ValueError, KeyError, FileNotFoundError) as exc:
                manifest['missing_frames'].append(dict(frame=frame,error=str(exc)))
                continue
            raw, ids = packet['gt_semantic_raw'], packet['gt_instance']
            keep_static = static_mask(raw, ids, SEMANTICKITTI_MOVING_RAW_IDS if a.dataset == 'semantickitti' else [], moving_ids)
            packet['static_mask'] &= keep_static
            if a.dataset == 'kitti360':
                packet['gt_instance'] = np.where(ids % 1000 > 0, ids, 0).astype(np.uint32)
            else:
                # Official panoptic evaluator uses full packed label, NOT just
                # upper16. In particular upper16=0 is valid for thing classes.
                packet['gt_instance'] = ((ids.astype(np.uint32) << 16) | raw.astype(np.uint32))
            keep = packet['observed_mask'] & (packet['ranges_m'] <= 80)
            metadata.update(static_visible80_points=int((keep & packet['static_mask']).sum()),
                            evaluation_only_dynamic_excluded_visible80=int((keep & ~packet['static_mask']).sum()))
            packet = {k:v[keep] for k,v in packet.items()}
            path = a.output/'queries'/f'{frame:06d}.npz'
            path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path, **packet)
            metadata['packet_hash'] = _array_digest(packet)
            write(path.with_suffix('.json'),metadata)
            manifest['query_packets'].append(record(path))
            packets.append((frame,path))
            print(f'{a.dataset} query {frame}: {len(packet["query_xyz"])} visible80 points', flush=True)
        if not packets:
            raise ValueError('no valid query packets')
        write(a.output/'manifest.json',manifest)
        all_results = {}
        for method,(path, native) in surfaces(a.dataset).items():
            try:
                manifest['sources'][method] = record(path)
                with np.load(path, allow_pickle=False) as z:
                    engine = FiveNeighborProjector(z['xyz'],z['labels'],
                        z['instance_ids'] if native else np.zeros(len(z['xyz']),np.uint32))
                manifest['sources'][method]['surface_points'] = len(engine.xyz)
                collected = {}
                for frame,query_path in packets:
                    with np.load(query_path) as z:
                        packet = {k:z[k] for k in z.files}
                    neighbors = engine.neighbors(packet['query_xyz'])
                    for radius in [config['primary_radius_m']]+config['sensitivity_radii_m']:
                        ps, pi = engine.decode(neighbors, radius)
                        pred_path = a.output/'projected_predictions'/method/f'{frame:06d}-{radius}m.npz'
                        pred_path.parent.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(pred_path,semantic=ps,instance=pi)
                        for vocab,tax,thi,fn in [('native',taxonomy,things,mapping),
                            ('common13',COMMON_TAXONOMY,[9,10,11,12,13],lambda x:common_semantic_ids(x,a.dataset))]:
                            current = dict(packet,gt_semantic=fn(packet['gt_semantic_raw']))
                            row = score_packet(current,fn(ps),pi,tax,thi,native)
                            key = f'{method}/{vocab}/{radius}m'
                            collected.setdefault(key,[]).append(row)
                            write(a.output/'frame_metrics'/method/f'{frame:06d}-{vocab}-{radius}m.json',row)
                for key,rows in collected.items():
                    all_results[key] = aggregate_packets(rows,len(taxonomy) if '/native/' in key else 13)
                del engine
                write(a.output/'aggregate.json',all_results)
                print(f'{a.dataset}: {method} complete',flush=True)
            except Exception as exc:
                manifest['failures'].append(dict(method=method,type=type(exc).__name__,message=str(exc)))
                write(a.output/'manifest.json',manifest)
                print(f'{method} FAILED: {exc}',flush=True)
        manifest.update(status='complete' if not manifest['failures'] else 'partial',
            evaluated_frames=len(packets), native_taxonomy=taxonomy, native_thing_ids=things,
            aggregate=record(a.output/'aggregate.json'))
    except BaseException as exc:
        manifest.update(status='failed')
        manifest['failures'].append(dict(type=type(exc).__name__,message=str(exc)))
        raise
    finally:
        write(a.output/'manifest.json',manifest)


if __name__ == '__main__':
    main()
