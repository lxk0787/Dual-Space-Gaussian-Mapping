"""Shared, lossless metadata adaptation for common outdoor held-out scenes.

No image GT is consumed here. Aliases never merge/drop classes or alter palette
values; native RayFronts, FindAnything and our sensor adapter see one taxonomy.
"""
import json
from pathlib import Path

import numpy as np

from .findanything_gt_input import record


def aliased_name_map(raw, aliases):
    if not raw or any(not isinstance(v, int) or v <= 0 for v in raw.values()):
        raise ValueError('expected positive ordinal raw labels')
    if len(set(raw.values())) != len(raw):
        raise ValueError('duplicate raw ordinal')
    result = {aliases.get(name, name): ordinal for name, ordinal in raw.items()}
    if len(result) != len(raw) or set(result.values()) != set(raw.values()):
        raise ValueError('aliases must preserve every class one-to-one')
    return result


def verify_palette(raw, palette, colors):
    """RayFronts uses seg_rgbs ordinals; our adapter uses released palette JSON."""
    for name, ordinal in raw.items():
        if ordinal >= len(colors)-1 or int(palette[name]) != int(colors[ordinal, 2]):
            raise ValueError('official and local palette differ: ' + name)


def prepare_common_environments(config_path):
    cfg = json.loads(Path(config_path).read_text())
    output = Path(cfg['prepared_root'])
    if output.exists():
        raise FileExistsError(output)
    colors = np.loadtxt(cfg['palette_source'], delimiter=',', dtype=int)
    plans = []
    # Validate the entire contract before creating any output.
    for scene, entry in cfg['scenes'].items():
        source = Path(cfg['source_root']) / scene
        raw = json.loads((source/'seg_label.json').read_text())['name_map']
        palette = json.loads((source/'seg_label_map.json').read_text())['name_map']
        clean = aliased_name_map(raw, cfg['label_aliases'])
        verify_palette(raw, palette, colors)
        if len(clean) != entry['expected_classes']:
            raise ValueError('class count mismatch: ' + scene)
        poses = source/cfg['partition']/cfg['sequence']/('pose_'+cfg['camera']+'.txt')
        if len(np.loadtxt(poses)) != entry['end']:
            raise ValueError('full trajectory length mismatch: ' + scene)
        if len(range(cfg['start'],entry['end'],cfg['step'])) != entry['expected_frames']:
            raise ValueError('selected frame count mismatch: ' + scene)
        plans.append((scene, source, clean, poses))
    output.mkdir(parents=True)
    (output/'seg_rgbs.txt').symlink_to(Path(cfg['palette_source']).resolve())
    manifest = dict(schema='lossless-tartanground-metadata-overlay-v1',
                    suite=record(config_path), palette=record(cfg['palette_source']),
                    gt_images_read=False, classes_merged_or_dropped=False, scenes={})
    for scene, source, clean, poses in plans:
        dest = output/scene
        dest.mkdir()
        for name in ('seg_label.json','seg_label_map.json',cfg['partition']):
            (dest/name).symlink_to((source/name).resolve())
        label_file = dest/'seg_label_clean.json'
        label_file.write_text(json.dumps(dict(name_map=clean),indent=2)+'\n')
        manifest['scenes'][scene] = dict(
            sources=[record(source/'seg_label.json'),record(source/'seg_label_map.json'),record(poses)],
            clean=record(label_file), classes=sorted(clean),
            aliases=cfg['label_aliases'], raw_data_duplicated=False)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest
