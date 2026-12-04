#!/usr/bin/env python3
"""Prepare small symlink metadata overlay; never copy/download image data."""
import argparse
import json
from pathlib import Path
from gmmapro.outdoor.common_environments import prepare_common_environments

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/benchmark/outdoor_common_environments_v1.json'))
    print(json.dumps(prepare_common_environments(p.parse_args().config),indent=2))
