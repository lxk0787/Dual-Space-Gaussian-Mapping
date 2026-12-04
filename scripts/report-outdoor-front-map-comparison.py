#!/usr/bin/env python3
"""Plot saved diagnostic-only same-visible-query front/map audits."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from gmmapro.outdoor.findanything_gt_input import record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name in ('U7','U18'):
        path=a.runs/('front-map-'+name+'.json');d=json.loads(path.read_text())
        if d['frames']!=4071:raise ValueError('incomplete front/map audit')
        rows.append(dict(method=name,source=record(path),**{k:d[k] for k in ('frontend','final_map','classes','scope','interpretation')}))
    if [c['target_points'] for c in rows[0]['classes']] != [c['target_points'] for c in rows[1]['classes']]:
        raise ValueError('different visible GT queries')
    result=dict(status='complete',frames=4071,identical_class_query_counts=True,rows=rows,
                headline_metric=False,limitation='These are camera-visible z-buffer returns, not all official full-scan points. Do not substitute this easier subset for the main table.')
    (a.output/'front_map_diagnostic.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    fig,ax=plt.subplots(figsize=(13,4));x=np.arange(len(rows[0]['classes']));j=0
    for row in rows:
        for key in ('frontend','final_map'):
            ax.bar(x+(j-1.5)*.2,row[key]['class_iou'],width=.2,label=row['method']+' '+key);j+=1
    ax.set_xticks(x);ax.set_xticklabels([c['name'] for c in rows[0]['classes']],rotation=65,ha='right')
    ax.set(ylabel='IoU on identical camera-visible queries',ylim=(0,1),title='SemanticKITTI08 — diagnostic only, NOT full-scan headline')
    ax.legend();fig.tight_layout();fig.savefig(a.output/'front-map-class-diagnostic.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
