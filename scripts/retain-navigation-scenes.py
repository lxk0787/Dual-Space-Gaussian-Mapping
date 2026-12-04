#!/usr/bin/env python3
"""Keep all previous non-pipe scenes/tasks, no score-based scene selection."""
import json
from pathlib import Path
from gmmapro.navigation.ompl_common import save,sha

ROOT=Path('/runs/navigation-narrow-v1/inputs')
OLD=Path('/runs/official-so3-complete-v5')
cfg=json.loads((OLD/'config.json').read_text())
excluded=['pipedream','pipedream_ring','spirelli']
for name in cfg['scenes']:
    if name.startswith('ground__') or name in excluded:continue
    packet=json.loads((OLD/'tasks'/name/'tasks.json').read_text());source=Path(packet['source']);out=ROOT/name;out.mkdir(parents=True,exist_ok=True)
    for f in ['occupied_geometry.npz','free_geometry.npz','map.gmmap','mesh.npz','manifest.json','observed_points.npz','observations.npz']:
        target=out/f
        if not target.exists():target.symlink_to(source/f)
    # Previous seeds share task endpoints; preserve their order and identities.
    tasks=packet['tasks_by_seed']['0']
    assert all(v==tasks for v in packet['tasks_by_seed'].values())
    new=[dict(task=t['task'],start=t['start']+[0,0,0,1],goal=t['goal']+[0,0,0,1],reference_straight=None,kind=t['query']) for t in tasks]
    value=dict(tasks=new,expected=len(new),body_axes=cfg['body_axes_m'],bounds=packet['bounds'],cohort='retained_legacy',
               original_task_source=str(OLD/'tasks'/name/'tasks.json'),original_task_sha256=sha(OLD/'tasks'/name/'tasks.json'),reuse_splat_root=str(OLD),
               note='unchanged legacy endpoints/body; direct and invalid/disconnected tasks retained, never silently filtered')
    if (out/'tasks.json').exists():assert json.loads((out/'tasks.json').read_text())==value
    else:save(out/'tasks.json',value)
save(ROOT.parent/'retained_inventory.json',dict(excluded=excluded,reason='explicit user-requested thin-pipe exclusions, not performance selection',
    old_source=str(OLD),retained=[s for s in cfg['scenes'] if not s.startswith('ground__') and s not in excluded],
    ground_qualitative_source='reports/latest/navigation_so3_complete_20261026/visual_gallery'))
print('Retained 30 non-pipe configurations; 13 new fixtures remain; ground qualitative panel unchanged and version-labelled.')
