#!/usr/bin/env python3
"""Resolve only paths/backend format for DAAAM's official CODa configuration."""
import argparse
import json
from pathlib import Path
import yaml
from gmmapro.outdoor.findanything_gt_input import record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    root = Path('/data/external/DAAAM')
    source = root / 'config/pipeline_config_coda.yaml'
    d = yaml.safe_load(source.read_text())
    d['segmentation']['model_name'] = '/checkpoints/DAAAM/fastsam/FastSAM-x.pt'
    d['segmentation']['model_config_path'] = str(root / 'config/fastsam/fastsam_config.yaml')
    d['tracking']['reid_weights'] = '/checkpoints/DAAAM/reid/clip_general.pt'
    d['workers']['dam_grounding_config']['dam_model_path'] = '/checkpoints/DAAAM/DAM-3B'
    for key in ('semantic_config_path', 'labelspace_colors_path'):
        d[key] = str(root / d[key])
    d['grounding']['group_prompt_file'] = str(root / d['grounding']['group_prompt_file'])
    d['output_dir'] = str(a.output / 'output')
    a.output.mkdir(parents=True)
    config = a.output / 'pipeline.yaml'
    config.write_text(yaml.safe_dump(d, sort_keys=False))
    metadata = dict(source=record(source), resolved=record(config),
                    changes=['Absolute paths', 'Official supported PyTorch checkpoint backend instead of host-specific TensorRT engines'],
                    unchanged='CODa thresholds, FastSAM-x, BoTSORT, DAM-3B, PE-Core-L14-336, native depth limit20m, query120/minobs8. No disabling ROS sinks here.',
                    warning='Not a paper reproduction until ROS metadata feedback and all native stages validate; no score from dry-run/help.')
    (a.output / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(config)


if __name__ == '__main__':
    main()
