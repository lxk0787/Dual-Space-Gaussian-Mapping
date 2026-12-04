#!/usr/bin/env python3
"""Full-trajectory 2D diagnostic, not the official 3D mapping benchmark.

Run the frozen shared encoder once per keyframe; compare U1/U2 routing on
identical evidence. No GT is opened until every prediction has been saved.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np


def metrics(cm, names):
    cm = np.asarray(cm, np.int64)
    gt = cm.sum(1)[1:]; predicted = cm.sum(0)[1:]; tp = cm.diagonal()[1:]
    union = gt + predicted - tp
    iou = np.divide(tp, union, out=np.zeros(len(gt), float), where=union > 0)
    recall = np.divide(tp, gt, out=np.zeros(len(gt), float), where=gt > 0)
    total = int(gt.sum())
    return dict(fixed_vocabulary_miou=float(iou.mean()),
        gt_present_miou=float(iou[gt > 0].mean()) if np.any(gt) else None,
        fmiou=float(np.dot(gt, iou) / total) if total else None,
        macc=float(recall.mean()), accuracy=float(tp.sum() / total) if total else None,
        unlabeled=float(cm[1:, 0].sum() / total) if total else None,
        classes=[dict(name=n, gt=int(g), predicted=int(p), tp=int(t), fp=int(p-t), fn=int(g-t),
                      iou=float(i), recall=float(r))
                 for n, g, p, t, i, r in zip(names, gt, predicted, tp, iou, recall)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', choices=('Downtown', 'ConstructionSite', 'AbandonedCable'), required=True)
    p.add_argument('--proposals', type=Path, required=True)
    p.add_argument('--u1-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
    import cv2
    import torch
    from gmmapro.outdoor import load_extended_benchmark_json
    from gmmapro.outdoor.findanything_gt_input import record
    from gmmapro.outdoor.segmentation import (
        ProposalCLIPSemanticProvider, CityscapesSegFormerProvider,
        KeyframeSemanticProvider, HybridLightweightSemanticProvider)
    from gmmapro.outdoor.tartanground import TartanGroundDataset, TartanGroundDatasetConfig
    from gmmapro.outdoor.unified_candidate import ROOT, BASES, resolve_policy, SensorOnlyDataset, validate_proposals, digest
    torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)
    old_status = json.loads((a.u1_run/'unified_status.json').read_text())
    if old_status['status'] != 'complete' or old_status['candidate'] != 'U1':
        raise ValueError('requires the complete frozen U1 reference')
    old_manifest = json.loads((a.u1_run/'manifest.json').read_text())
    frames = old_manifest['selected_frames']
    data = TartanGroundDataset(TartanGroundDatasetConfig(Path('/data/datasets/tartanground'),
        scene=a.scene, end=frames[-1]+1, step=11, max_depth_m=100.))
    names = data.class_names[1:]; ids = tuple(range(1, len(names)+1))
    sensor = SensorOnlyDataset(data, frames)
    scope = dict(max_depth_m=100., start=0, end=frames[-1]+1, step=11, expected_frames=len(frames),
                 evaluation='frontend diagnostic only; not official 3D grid/k5 metrics')
    if list(data.selected_indices()) != frames:
        raise ValueError('frame scope mismatch')
    validate_proposals(json.loads((a.proposals/'manifest.json').read_text()), scope, sensor, a.proposals, 'tartanground')
    configs = {c: resolve_policy(load_extended_benchmark_json(ROOT/'configs/benchmark'/BASES[c]),
        names, ids, scope, 'tartanground', c) for c in ('U1', 'U2', 'U3')}
    light = configs['U1']['segmentation']['lightweight']
    structure = CityscapesSegFormerProvider(names, ids, model_name=light['structure_model'],
        cache_dir=Path(light['structure_cache_dir']), device='cuda')
    raw = ProposalCLIPSemanticProvider(names, a.proposals, ids,
        model_name=light['model'], pretrained=light['pretrained'], cache_dir=Path(light['cache_dir']),
        maximum_regions=light['maximum_regions'], minimum_confidence=light['minimum_confidence'],
        persist_region_features=True, crop_box_policy=light['crop_box_policy'],
        retain_region_class_scores=light['retain_region_class_scores'],
        region_descriptor_provider=light['region_descriptor_provider'], dense_gaussian_sigma=light['dense_gaussian_sigma'],
        dense_local_completion=light['dense_local_completion'], local_prompt_overrides=light['local_prompt_overrides'],
        local_encoder_provider=light['local_encoder_provider'], local_encoder_checkpoint=light['local_encoder_checkpoint'],
        local_encoder_sliding=light['local_encoder_sliding'])
    keyframes = KeyframeSemanticProvider(raw, stride=light['keyframe_stride'])
    # Materialize each model output once. Both real Hybrid.predict paths below
    # consume exactly the same observation, with independent routing state.
    structure_proxy = SimpleNamespace(reachable_class_names=structure.reachable_class_names)
    proposal_proxy = SimpleNamespace(**{k:getattr(keyframes, k) for k in (
        'target_class_names','target_label_ids','minimum_confidence','retain_region_class_scores','dense_local_completion')})
    fusion = {}
    for c, config in configs.items():
        kw = config['segmentation']['lightweight']
        fusion[c] = HybridLightweightSemanticProvider(structure_proxy, proposal_proxy,
            proposal_label_ids=kw['proposal_override_label_ids'], override_margin=kw['proposal_override_margin'],
            **{k:kw.get(k) for k in ('fusion_policy','minimum_log_likelihood_ratio',
                'require_unique_region_winner','require_complete_taxonomy','local_support_policy',
                'local_parent_taxonomy','recent_fine_support')})
    a.output.mkdir(parents=True)
    (a.output/'predictions').mkdir()
    def save(name, value):
        (a.output/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    manifest = dict(status='running', scene=a.scene, frames=frames, gpu=a.gpu, seed=0, failures=[],
        gt_used_in_inference=False, geometry_rerun=False, frontends_shared=True,
        protocol=scope, model=raw.feature_provenance, configs=configs,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
        source_files=[record(__file__), record(ROOT/'src/gmmapro/outdoor/segmentation.py'),
                      record(ROOT/'src/gmmapro/outdoor/unified_candidate.py')],
        torch_version=torch.__version__, cuda_version=torch.version.cuda,
        gpu_snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv'], text=True),
        structure_checkpoint_files=[record(p) for p in Path(light['structure_cache_dir']).glob(
            'models--nvidia--segformer-b0-finetuned-cityscapes-1024-1024/snapshots/*/*') if p.is_file()],
        proposal_manifest=record(a.proposals/'manifest.json'), u1_reference=record(a.u1_run/'manifest.json'),
        u1_base_sha=digest(load_extended_benchmark_json(ROOT/'configs/benchmark'/BASES['U1'])),
        routes={c:f.reachable_taxonomy() for c,f in fusion.items()})
    save('manifest.json', manifest)
    rows=[]
    try:
        for frame in sensor:
            start = time.perf_counter()
            base = structure.predict(frame); proposals = keyframes.predict(frame)
            torch.cuda.synchronize()
            model_s = time.perf_counter()-start
            structure_proxy.predict = lambda _: base
            proposal_proxy.predict = lambda _: proposals
            for key in ('last_region_features','last_region_class_evidence','last_local_class_evidence'):
                setattr(proposal_proxy, key, getattr(keyframes, key))
            start=time.perf_counter(); results={c:f.predict(frame) for c,f in fusion.items()}
            fusion_s=time.perf_counter()-start
            reference=a.u1_run/'frozen_predictions'/f'{frame.frame_id:06d}.npz'
            with np.load(reference) as z:
                equal=np.array_equal(results['U1'].labels,z['labels'])
                confidence_equal=np.array_equal(results['U1'].confidence,z['confidence'])
            if not equal or not confidence_equal:
                raise ValueError(f'U1 replay parity failed frame {frame.frame_id}: labels={equal}, confidence={confidence_equal}')
            evidence = keyframes.last_local_class_evidence
            path=a.output/'predictions'/f'{frame.frame_id:06d}.npz'
            payload = dict(U1=results['U1'].labels,U2=results['U2'].labels,U3=results['U3'].labels, structure=base.labels,
                           proposal=proposals.labels, depth_valid=np.isfinite(frame.depth_m)&(frame.depth_m>0))
            if evidence is not None:
                payload.update(raw=np.asarray(ids,np.uint16)[evidence.class_indices],
                    probability=evidence.confidence, logit_gap=evidence.top2_logit_gap, quality=evidence.proposal_quality)
            np.savez_compressed(path,**payload)
            rows.append(dict(frame_id=frame.frame_id,keyframe=evidence is not None,model_s=model_s,fusion_pair_s=fusion_s,
                u1_labels_bitwise_equal=equal,u1_confidence_bitwise_equal=confidence_equal,
                rgb=record(data._image_path(frame.frame_id,'image','.png')),
                depth=record(data._image_path(frame.frame_id,'depth','_depth.png')),
                proposal=record(a.proposals/f'{frame.frame_id:06d}.npz'), reference=record(reference), prediction=record(path)))
            if len(rows)%25==0:
                save('progress.json',dict(processed=len(rows),total=len(frames)))
        # Evaluation only: all saved predictions precede any segmentation PNG.
        cms={c:np.zeros((len(names)+1, len(names)+1),np.int64) for c in ('U1','U2','U3','structure')}
        local_cm=np.zeros_like(cms['U1'])
        for row in rows:
            gt_path=data._image_path(row['frame_id'],'seg','_seg.png')
            gt=cv2.resize(data._decode_semantics(gt_path),(sensor.image_size[1], sensor.image_size[0]),interpolation=cv2.INTER_NEAREST)
            row['gt']=record(gt_path)
            with np.load(a.output/'predictions'/f"{row['frame_id']:06d}.npz") as z:
                valid=z['depth_valid']&(gt>0)
                for c in cms:
                    cms[c]+=np.bincount(gt[valid].astype(np.int64)*(len(names)+1)+z[c][valid],
                        minlength=(len(names)+1)**2).reshape(cms[c].shape)
                if row['keyframe']:
                    local_cm+=np.bincount(gt[valid].astype(np.int64)*(len(names)+1)+z['raw'][valid],
                        minlength=(len(names)+1)**2).reshape(local_cm.shape)
        np.savez_compressed(a.output/'confusions.npz',**cms,raw_keyframes=local_cm)
        result=dict(scene=a.scene,scope='FULL trajectory 2D depth-valid diagnostic, not 3D official map score',
            frames=len(rows),keyframes=sum(r['keyframe'] for r in rows),
            metrics={c:metrics(cm,names) for c,cm in cms.items()},raw_keyframes=metrics(local_cm,names),
            routing={c:f.routing_statistics() for c,f in fusion.items()},
            timing=dict(model_mean_s=float(np.mean([r['model_s'] for r in rows])),
                        paired_fusion_mean_s=float(np.mean([r['fusion_pair_s'] for r in rows]))),
            peak_torch_vram_bytes=torch.cuda.max_memory_allocated(), frames_manifest=rows)
        save('audit.json', result); manifest['status']='complete'
        print(json.dumps({c:{k:v for k,v in m.items() if k!='classes'} for c,m in result['metrics'].items()},indent=2))
    except BaseException as e:
        manifest.update(status='failed',failures=[dict(type=type(e).__name__,message=str(e))]);raise
    finally:
        save('manifest.json', manifest)


if __name__=='__main__': main()
