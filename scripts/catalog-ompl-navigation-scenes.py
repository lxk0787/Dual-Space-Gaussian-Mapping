#!/usr/bin/env python3
"""Register public OMPL.app 3-D navigation scenes without copying source data.

The catalog is intentionally metadata-only.  It records the official world,
robot, start/goal and benchmark budget; converting Collada to Gaussian geometry
and running a planner is a separate, auditable experiment.
"""
import argparse, configparser, hashlib, json, re
from pathlib import Path


def parse_cfg(path):
    text=path.read_text()
    def value(key):
        m=re.search(r'^\s*'+re.escape(key)+r'\s*=\s*(.*?)\s*$',text,re.M)
        return m.group(1) if m else None
    def vec(prefix):
        vals=[value(prefix+'.'+axis) for axis in ('x','y','z')]
        return [float(x) for x in vals] if all(x is not None for x in vals) else None
    return dict(name=value('name') or path.stem, world=value('world'), robot=value('robot'),
                start=vec('start'), goal=vec('goal'), volume_min=vec('volume.min'),
                volume_max=vec('volume.max'), time_limit=float(value('time_limit') or 0),
                run_count=int(float(value('run_count') or 0)))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('/data/external/navigation_benchmarks/omplapp'))
    p.add_argument('--out',type=Path,required=True); a=p.parse_args(); source=a.root/'resources/3D'
    records=[]
    for cfg in sorted(source.glob('*.cfg')):
        d=parse_cfg(cfg)
        if not d['world'] or not d['start'] or not d['goal']: continue
        files=[cfg,source/d['world']]
        if d['robot'] and (source/d['robot']).exists(): files.append(source/d['robot'])
        d.update(scene_id=cfg.stem, source_files=[dict(path=str(x),bytes=x.stat().st_size,sha256=hashlib.sha256(x.read_bytes()).hexdigest()) for x in files],
                 protocol='OMPL.app 3-D configuration metadata; planner metrics not run by this catalog')
        records.append(d)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(source=str(source),scenes=records),indent=2)+'\n')
    print('registered',len(records),'scenes')


if __name__=='__main__':
    main()
