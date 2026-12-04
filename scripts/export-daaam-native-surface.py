#!/usr/bin/env python3
"""Decode official DAAAM mesh support with its own object-level PE features.

This is a dense benchmark adapter, not DAAAM's native NaVQA/SG3D evaluator.
Unannotated native background stays unknown. No nearest-object fill or GT crop.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.unified_candidate import UnifiedCandidateAdapter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--dataset', choices=['kitti360', 'semantickitti', 'tartanground'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    status = json.loads((a.run / 'status.json').read_text())
    if status['status'] != 'mapping_complete_needs_evaluation' or status['frames_processed'] != status['expected_frames']:
        raise ValueError('Complete native mapping required')
    if 'native_world_from_protocol' not in status:
        raise ValueError('Missing verified coordinate adapter')
    if status.get('timestamp_epoch_offset_s', 0.) < 100.:
        raise ValueError('Native uint64 temporal window requires a verified positive timestamp epoch')
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'; os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
    os.environ.setdefault('HF_HOME', '/checkpoints/huggingface'); os.environ.setdefault('HF_HUB_OFFLINE', '1')
    import torch
    import spark_dsg
    import core.vision_encoder.pe as pe
    import core.vision_encoder.transforms as transforms
    a.output.mkdir(parents=True)
    source = a.run / 'final_drained/dsg.json'
    graph = spark_dsg.DynamicSceneGraph.load(str(source))
    native_mesh = a.run / 'hydra_output/backend/dsg_with_mesh.json'
    native_graph = spark_dsg.DynamicSceneGraph.load(str(native_mesh))
    adapter = UnifiedCandidateAdapter(a.dataset, 'U7', a.output, a.gpu)
    names = list(adapter.class_names); ids = np.asarray(adapter.label_ids, np.int32)
    prompts = ['a photo of a ' + n.replace('-', ' ') + '.' for n in names]
    checkpoint = Path('/checkpoints/DAAAM/PE-Core-L14-336/PE-Core-L14-336.pt')
    model = pe.CLIP.from_config('PE-Core-L14-336', pretrained=True, checkpoint_path=str(checkpoint)).cuda().eval()
    tokenizer = transforms.get_text_tokenizer(model.context_length)
    with torch.inference_mode(), torch.autocast('cuda'):
        text = model.encode_text(tokenizer(prompts).cuda()).float()
    text = torch.nn.functional.normalize(text, dim=-1).cpu().numpy()
    features = graph.metadata.get().get('features', {})
    label_map = {}; decisions = []
    for pseudo, value in sorted(features.items(), key=lambda x: int(x[0])):
        feature = value.get('clip_feature')
        if not feature:
            continue
        feature = np.asarray(feature, np.float32)
        if feature.shape != (text.shape[1],) or not np.isfinite(feature).all():
            raise ValueError('Invalid native PE feature')
        norm = np.linalg.norm(feature)
        if norm == 0:
            continue
        scores = text @ (feature / norm)
        best = int(np.argmax(scores))
        label_map[int(pseudo)] = int(ids[best])
        decisions.append(dict(pseudo_id=int(pseudo), label_id=int(ids[best]), name=names[best], cosine=float(scores[best])))
    xyz = []; labels = []; instances = []; colors = []; objects = []
    # Native full background support is kept, including its unknown labels.
    mesh = native_graph.mesh
    if mesh is not None and mesh.num_vertices():
        v = np.asarray(mesh.get_vertices()).T
        pseudo = np.asarray(mesh.get_labels())
        semantic = np.zeros(len(v), np.int32)
        for key, label in label_map.items():
            semantic[pseudo == key] = label
        xyz.append(v[:, :3]); colors.append(v[:, 3:6]); labels.append(semantic)
        instances.append(np.zeros(len(v), np.int32))
    for index, node in enumerate(sorted(graph.get_layer(spark_dsg.DsgLayers.OBJECTS).nodes, key=lambda n: n.id.value), 1):
        attr = node.attributes
        if not hasattr(attr, 'mesh'):
            raise ValueError('Native object has no mesh; refuse a guessed bounding-box surface')
        m = attr.mesh()
        v = np.asarray(m.get_vertices()).T
        q = attr.world_R_object
        rotation = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        points = v[:, :3] @ rotation.T + np.asarray(attr.position)
        semantic = label_map.get(int(attr.semantic_label), 0)
        xyz.append(points); colors.append(v[:, 3:6]); labels.append(np.full(len(v), semantic, np.int32))
        instances.append(np.full(len(v), index, np.int32))
        objects.append(dict(native_node_id=str(node.id), instance_id=index, pseudo_id=int(attr.semantic_label),
                            label_id=semantic, vertices=len(v), faces=m.num_faces()))
    if not xyz or not sum(map(len, xyz)):
        raise ValueError('Native DAAAM returned no surface')
    points = np.concatenate(xyz)
    world = np.asarray(status['native_world_from_protocol'])
    # Invert the proper rigid world-coordinate adapter, without GT alignment.
    points = (points - world[:3, 3]) @ world[:3, :3]
    semantic = np.concatenate(labels); instance = np.concatenate(instances)
    if not np.isfinite(points).all():
        raise ValueError('Invalid native mesh coordinates')
    surface = a.output / 'surface.npz'
    np.savez_compressed(surface, xyz=points.astype(np.float32), labels=semantic,
                        instance_ids=instance, rgb=(np.clip(np.concatenate(colors), 0, 1) * 255).astype(np.uint8))
    input_manifest = json.loads(Path(status['input']['path']).read_text())
    manifest = dict(status='complete', selected_frames=input_manifest['selected_frames'], dataset=a.dataset,
                    input_manifest=record(Path(status['input']['path'])),
                    depth_input='FoundationStereo-Small cached dense depth' if input_manifest.get('stereo_input') else 'Registered sensor depth (sparse projected LiDAR for KITTI)',
                    method='DAAAM-native-ROSfree-PE-query', source=record(source), native_mesh=record(native_mesh),
                    run_status=record(a.run / 'status.json'), checkpoint=record(checkpoint), surface=record(surface),
                    script=record(Path(__file__)), gpu=a.gpu, prompts=prompts, class_names=names, class_ids=ids.tolist(),
                    points=len(points), unlabeled_fraction=float(np.mean(semantic == 0)),
                    native_layers=[dict(layer_id=int(layer.id), nodes=len(list(layer.nodes))) for layer in graph.layers],
                    body_frame_condition='Official Python camera-as-body RGB-D integration; no robot-base/ground extrinsic calibration supplied. Native traversability counts must be checked, not presumed complete.',
                    described_labels=len(label_map), stored_annotations=len(features), decisions=decisions, objects=objects,
                    point_sampling='Native background mesh vertices + native local object mesh vertices; no synthetic AABB support or GT-based selection',
                    condition='Dense evaluation adapter, not published DAAAM metrics. Frozen vocabulary cosine queries on native object PE features. Background without native labels is unknown; no nearest-object filling. Original depth limit20m.')
    (a.output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: manifest[k] for k in ('status', 'points', 'unlabeled_fraction', 'described_labels')}))


if __name__ == '__main__':
    main()
