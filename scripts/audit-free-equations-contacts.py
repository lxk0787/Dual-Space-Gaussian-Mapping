#!/usr/bin/env python3
"""Post-hoc millimetre-scale witnesses; never tune or change a planner."""
import json
from pathlib import Path
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from gmmapro.navigation.ompl_common import save,sha,ray_scene
from gmmapro.navigation.trajectory_metrics import clearance_samples
from gmmapro.navigation.se3_body import SE3Collision,EllipsoidBody
from gmmapro.navigation.se3_planner import triangle_distance_to_origin


def main():
    root=Path('/runs/navigation-free-equations-full-v1');inputs=Path('/runs/navigation-ground-field-v1/inputs');out=Path('/runs/navigation-free-equations-contact-audit-v1');out.mkdir(exist_ok=True)
    chosen=[]
    for scene in ['hard_02_serpentine_baffles','medium_02_serpentine_baffles']:
        for path in sorted((root/'workers'/scene/'splat_free_conic_metric').glob('query-*.json')):
            row=json.loads(path.read_text())
            if not row['success']:chosen.append(path);break
    # First pure-SOCP failure rescued by the fixed registered metric extension.
    for path in sorted((root/'workers/hard_02_serpentine_baffles/splat_free_conic').glob('query-*.json')):
        r=json.loads(path.read_text());paired=path.parent.parent/'splat_free_conic_metric'/path.name
        if not r['success'] and json.loads(paired.read_text())['success']:chosen.append(path);break
    records=[]
    with PdfPages(out/'contacts.pdf') as pdf:
        for index,path in enumerate(chosen):
            r=json.loads(path.read_text());inp=inputs/r['scene'];tri=np.load(inp/'mesh.npz')['triangles'];scene=ray_scene(tri)
            spans=np.array(r['spans']);points,_=clearance_samples(spans,np.array(r['path']),spacing_bound=.002)
            dist=scene.compute_distance(o3d.core.Tensor(np.ascontiguousarray(points,np.float32)),nthreads=2).numpy();p=points[int(np.argmin(dist))]
            lo,hi=tri.min(1),tri.max(1);ids=np.flatnonzero(np.all(hi>=p-.4,1)&np.all(lo<=p+.4,1))
            precise=float(triangle_distance_to_origin(tri[ids]-p).min());occ=np.load(inp/'occupied_geometry.npz')
            collision=SE3Collision(EllipsoidBody([.23]*3),occ['means'],occ['covariances']*4);model_clear=collision(np.r_[p,[0,0,0,1]])
            base=Path('/runs/navigation-ground-full-v1/workers')/r['scene']/'splat_ground_free_corridor'/path.name
            record=dict(scene=r['scene'],method=r['method'],seed=r['seed'],task=r['task'],selection='first failure in scene, or first pure-SOCP failure rescued by metric; not maximal penetration',
                raw_prediction=str(path),prediction_sha256=sha(path),center=p.tolist(),exact_triangle_distance_m=precise,penetration_m=max(0.,.23-precise),
                positive_collision_witness=bool(precise<.23-1e-7),nominal_gaussian_point_clear=bool(model_clear),nominal_gaussian_curve_clear=r.get('model_validation',{}).get('valid'),
                paired_legacy_success=json.loads(base.read_text())['success'],planning_used_gt=False)
            records.append(record)
            fig=plt.figure(figsize=(17,8));ax=fig.add_subplot(1,2,1,projection='3d')
            local=np.flatnonzero(np.all(hi>=p-.8,1)&np.all(lo<=p+.8,1));ax.add_collection3d(Poly3DCollection(tri[local],facecolor='#a4aeb8',edgecolor='#5f6b76',linewidth=.25,alpha=.35))
            angles=np.linspace(0,2*np.pi,81)
            for a,b in [(0,1),(0,2),(1,2)]:
                q=np.zeros((len(angles),3));q[:,a]=.23*np.cos(angles);q[:,b]=.23*np.sin(angles);ax.plot(*(q+p).T,c='crimson',lw=1.4)
            nearby=np.flatnonzero(np.linalg.norm(points-p,axis=1)<.8);ax.plot(*points[nearby].T,c='black',lw=2)
            ax.scatter(*p,c='crimson',s=25);ax.set_xlim(p[0]-.65,p[0]+.65);ax.set_ylim(p[1]-.65,p[1]+.65);ax.set_zlim(p[2]-.65,p[2]+.65);ax.set_box_aspect([1,1,1]);ax.view_init(28,-60)
            ax.set_xlabel('x / m');ax.set_ylabel('y / m');ax.set_zlabel('z / m');ax.set_title('Actual complete mesh + actual sphere body\nLocal crop is visualization only, no inflated collision margin')
            ax=fig.add_subplot(1,2,2);ax.axis('off')
            lines=[r['scene'],r['method'],f"seed {r['seed']} / task {r['task']}",'',f"Exact 3D point/triangle distance: {precise:.9f} m",f"Sphere radius: .230000000 m",f"Sampled positive penetration: {record['penetration_m']*1000:.3f} mm",'',f"Nominal occupied-2sigma point clear: {model_clear}",f"Whole curve nominal-model certificate: {record['nominal_gaussian_curve_clear']}",f"Same-query legacy physical success: {record['paired_legacy_success']}",'','The candidate point is on the actual Bezier curve.','Open3D finds candidates; final distance uses float64 triangles.','This is a positive collision witness, not the global minimum.','No GT was supplied to optimization; sigma remains frozen.']
            ax.text(.02,.95,'\n'.join(lines),va='top',fontsize=12)
            fig.suptitle('Model / physical support gap: post-hoc witness, no parameter retuning',fontsize=16);fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(out/f'contact-{index}.png',dpi=145);pdf.savefig(fig);plt.close(fig)
    save(out/'contacts.json',dict(records=records,source_sha256=sha(__file__),valid=True,nominal_sigma=2.,radius=.23,all_predictions_retained=True))
    print(json.dumps(records,indent=2))


if __name__=='__main__':main()
