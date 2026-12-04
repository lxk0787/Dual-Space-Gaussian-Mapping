"""Validated fixed-endpoint task input; never silently snaps or replaces goals."""
import json
from pathlib import Path
import numpy as np


def load_fixed_tasks(path):
    value=json.loads(Path(path).read_text())
    tasks=value.get('tasks') if isinstance(value,dict) else value
    if not isinstance(tasks,list) or not tasks:raise ValueError('Nonempty fixed task list required')
    seen=set()
    for row in tasks:
        if not isinstance(row,dict):raise ValueError('Task must be an object')
        q=row.get('query_id');policy=row.get('arrival_policy')
        if not isinstance(q,str) or not q or not all(c.isalnum() or c=='_' for c in q):raise ValueError('Unsafe task ID')
        if policy not in ['observed_viewpoint','object_approach']:raise ValueError('Unknown arrival policy')
        key=(q,policy)
        if key in seen:raise ValueError('Duplicate task would overwrite its curve')
        seen.add(key)
        for k in ['start','goal']:
            v=np.asarray(row.get(k),float)
            if v.shape!=(3,) or not np.isfinite(v).all():raise ValueError('Finite 3D start/goal required')
    return tasks
