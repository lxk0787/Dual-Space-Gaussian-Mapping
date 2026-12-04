"""Text/GT-free SAM3 prompt geometry and strict frontend ablation provenance."""
import hashlib
from pathlib import Path

import numpy as np


def fixed_point_grid(height, width, rows, columns):
    if min(height, width, rows, columns) <= 0:
        raise ValueError('positive image/grid dimensions required')
    x = (np.arange(columns, dtype=np.float32) + .5) * width / columns
    y = (np.arange(rows, dtype=np.float32) + .5) * height / rows
    xx, yy = np.meshgrid(x, y)
    return np.stack((xx.ravel(), yy.ravel()), axis=-1)[:, None, :]


def best_prompt_masks(masks, scores, height, width):
    masks, scores = np.asarray(masks), np.asarray(scores)
    if scores.ndim == 1:
        scores, masks = scores[None], masks[None]
    if masks.shape != (*scores.shape, height, width) or not np.isfinite(scores).all():
        raise ValueError('SAM3 masks/scores shape or finite-value contract failed')
    choice = np.argmax(scores, axis=1)  # first index is deterministic tie break
    index = np.arange(len(scores))
    return masks[index, choice].astype(bool), np.clip(scores[index, choice], 0., 1.).astype(np.float32)


def mask_boxes(masks):
    boxes = np.zeros((len(masks), 4), np.float32)
    for i, mask in enumerate(masks):
        y, x = np.nonzero(mask)
        if len(x):
            boxes[i] = (x.min(), y.min(), x.max() + 1, y.max() + 1)
    return boxes


def validate_sam3_manifest(manifest, config, selected_frames, *, smoke=False):
    expected = dict(schema=config['schema'], gt_used=False, semantic_labels_used=False,
                    seed=config['seed'], upstream_commit=config['upstream_commit'],
                    prompt_strategy=config['prompt_strategy'])
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError('SAM3 proposal contract mismatch: ' + key)
    if manifest.get('config') != config:
        raise ValueError('SAM3 frozen config mismatch')
    if manifest['checkpoint']['sha256'] != config['checkpoint_sha256']:
        raise ValueError('SAM3 checkpoint mismatch')
    if manifest.get('failures') or manifest.get('status') not in (('complete', 'smoke_complete') if smoke else ('complete',)):
        raise ValueError('SAM3 cache failed/incomplete')
    rows = [r['frame_id'] for r in manifest['frames']]
    expected_frames = list(selected_frames)
    if rows != manifest['selected_frames'] or rows != expected_frames:
        raise ValueError('SAM3 frame list mismatch')


def validate_sam3_proposals(manifest, config, scope, data, directory, dataset_name, *, smoke=False):
    selected = (list(data.selected_indices()) if smoke and manifest.get('status') == 'smoke_complete'
                else list(data.data.selected_indices()))
    validate_sam3_manifest(manifest, config, selected, smoke=smoke)
    if manifest.get('dataset') != dataset_name:
        raise ValueError('SAM3 dataset mismatch')
    if not smoke and len(selected) != scope['expected_frames']:
        raise ValueError('SAM3 trajectory incomplete')
    def check(path, item):
        path = Path(path)
        if path.stat().st_size != item['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('SAM3 sensor/cache bytes changed: ' + str(path))
    check(config['checkpoint'], manifest['checkpoint'])
    sensor = data.data
    for row in manifest['frames']:
        fid = row['frame_id']
        if fid not in data.selected:
            continue
        if dataset_name == 'semantickitti': rgb = sensor.image_path(fid)
        elif dataset_name == 'kitti360': rgb = sensor._image_path(fid)
        else: rgb = sensor._image_path(fid, 'image', '.png')
        check(rgb, row['rgb'])
        check(Path(directory) / f'{fid:06d}.npz', row['output'])
