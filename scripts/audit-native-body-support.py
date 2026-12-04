#!/usr/bin/env python3
"""Separate witnessed model-threshold violations from inconclusive region bounds.

Dense samples can REJECT a body but cannot certify its entire volume.
"""
import json
from pathlib import Path
import numpy as np
from gmmapro.navigation.native_geometry import load_geometry_map


def main():
    out=Path('/runs/native-body-support-20261014');out.mkdir(exist_ok=True)
    i=np.arange(64);z=1-2*(i+.5)/64;angle=np.pi*(3-np.sqrt(5))*i
    sphere=np.c_[np.sqrt(1-z*z)*np.cos(angle),np.sqrt(1-z*z)*np.sin(angle),z]
    directions=np.vstack([np.zeros((1,3)),sphere,.5*sphere])
    for scene in ['office0','room0','kitti360-0000','semantickitti-0008']:
        marker=out/(scene+'.json')
        if marker.exists():raise ValueError('existing audit; refuse overwrite')
        audit=json.loads((Path('/runs/native-navigation-evidence-20261014-v2')/(scene+'.json')).read_text())
        native=load_geometry_map(audit['assets']['sources'][0]['path'])
        points=np.array([r['point'] for r in audit['rows']]);rows=[]
        for radius in (.05,.1,.2):
            xyz=(points[:,None,:]+radius*directions).reshape(-1,3).astype(np.float32)
            mean,var=native.query_occupancy_batch(xyz)
            mean=np.asarray(mean).reshape(len(points),len(directions));var=np.asarray(var).reshape(mean.shape)
            for index in range(len(points)):
                finite=np.isfinite(mean[index]).all() and np.isfinite(var[index]).all()
                maximum=float(np.max(mean[index])) if finite else None
                rows.append(dict(index=index,radius=radius,finite=bool(finite),max_sampled_occupancy=maximum,
                    witnessed_threshold_violation=bool(not finite or maximum>=.2),
                    original_single_region_bound_accepted=audit['rows'][index]['bounds'][str(radius)]['accepted']))
        packet=dict(scene=scene,scope='model-threshold diagnostic, sample passing NOT a safety certificate',
            samples_per_body=len(directions),threshold=.2,source='/runs/native-navigation-evidence-20261014-v2/'+scene+'.json',rows=rows)
        marker.write_text(json.dumps(packet,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(scene=scene,counts={str(r):sum(x['witnessed_threshold_violation'] for x in rows if x['radius']==r) for r in (.05,.1,.2)})),flush=True)


if __name__=='__main__':main()
