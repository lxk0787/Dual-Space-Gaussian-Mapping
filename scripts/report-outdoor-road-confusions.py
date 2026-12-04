#!/usr/bin/env python3
"""Decompose frozen road-scene confusion matrices; never rerun or alter mapping."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.unified_candidate import CITY_NAMES, SK_NAMES


def read(path):
    return json.loads(Path(path).read_text())


def decompose(matrix, class_indices, names, *, prediction_rows, unknown_indices):
    cm=np.asarray(matrix,np.float64)
    if cm.ndim!=2 or cm.shape[0]!=cm.shape[1] or not np.all(np.isfinite(cm)) or np.any(cm<0):
        raise ValueError('invalid confusion matrix')
    if len(class_indices)!=len(names) or len(set(class_indices))!=len(names):
        raise ValueError('invalid class correspondence')
    if prediction_rows:cm=cm.T
    rows=[]
    for index,name in zip(class_indices,names):
        mass=float(cm[index].sum());tp=float(cm[index,index])
        unknown=float(cm[index,list(unknown_indices)].sum())
        pred_mass=float(cm[list(class_indices),index].sum())
        union=mass+pred_mass-tp
        competitors=[(j,float(cm[index,j])) for j in range(len(cm)) if j!=index and cm[index,j]>0]
        competitors.sort(key=lambda x:(-x[1],x[0]))
        false_positive_sources=[(j,float(cm[j,index])) for j in class_indices if j!=index and cm[j,index]>0]
        false_positive_sources.sort(key=lambda x:(-x[1],x[0]))
        rows.append(dict(name=name,target_mass=mass,predicted_mass_on_evaluated_gt=pred_mass,
                         tp=tp,recall=tp/mass if mass else None,
                         precision=tp/pred_mass if pred_mass else None,
                         iou_from_unrounded_mass=tp/union if union else None,
                         unknown_fraction=unknown/mass if mass else None,
                         wrong_known_fraction=(mass-tp-unknown)/mass if mass else None,
                         top_confusions=[dict(pred_index=j,mass=v,fraction_of_gt=v/mass) for j,v in competitors[:3]],
                         top_false_positive_sources=[dict(gt_index=j,mass=v,fraction_of_predictions=v/pred_mass)
                                                     for j,v in false_positive_sources[:3]]))
    return rows,cm


def raw_source(row):
    candidates=[]
    for source in row.get('sources',[]):
        p=Path(source['path'])
        if p.name in ('resultPixelLevelSemanticLabeling.json','metrics.json'):candidates.append(p)
        candidates.extend((p.parent/'evaluation/metrics.json',
                           p.parent/'official_predictions/semantic/eval/resultPixelLevelSemanticLabeling.json',
                           p.parent/'evaluation/official_predictions/semantic/eval/resultPixelLevelSemanticLabeling.json'))
    required='confMatrix' if row['scene']=='kitti360_0000' else 'semantic_official'
    for p in dict.fromkeys(candidates):
        if p.is_file():
            value=read(p)
            if required in value:return p,value
    raise FileNotFoundError('no saved confusion matrix for '+row['method']+' '+row['scene'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    results=[];failures=[]
    for row in read(args.report)['rows']:
        if not row.get('metrics'):continue
        try:
            path,value=raw_source(row)
            if row['scene']=='kitti360_0000':
                names=[k for k,v in value['classScores'].items() if np.isfinite(v)]
                indices=[value['labels'][n] for n in names]
                details,cm=decompose(value['confMatrix'],indices,names,prediction_rows=False,unknown_indices=(255,))
                label_names={i:n for i,n in enumerate(CITY_NAMES)};label_names[255]='unknown'
                official={n:value['classScores'][n] for n in names}
                note='KITTI official confidence-weighted masses; diagnostic uses unrounded mass, not integer-cast official IoU'
            else:
                sem=value['semantic_official'];names=list(SK_NAMES);indices=list(range(len(names)))
                details,cm=decompose(sem['confusion'],indices,names,prediction_rows=True,unknown_indices=(len(names),))
                label_names=dict(enumerate(names));label_names[len(names)]='unknown'
                official=dict(zip(names,sem['class_iou']))
                note='SemanticKITTI official-valid LiDAR queries; original matrix is prediction-row, GT-column'
            for item in details:
                item['official_iou']=official[item['name']]
                for other in item['top_confusions']:
                    other['pred_name']=label_names.get(other['pred_index'],str(other['pred_index']))
                for other in item['top_false_positive_sources']:
                    other['gt_name']=label_names.get(other['gt_index'],str(other['gt_index']))
            results.append(dict(scene=row['scene'],method=row['method'],source=record(path),note=note,classes=details))
            # Full target class set shown, not cherry-picked failures.
            fig,ax=plt.subplots(figsize=(max(10,len(names)*.45),4))
            x=np.arange(len(names))
            correct=np.array([d['recall'] or 0. for d in details])
            wrong=np.array([d['wrong_known_fraction'] or 0. for d in details])
            unknown=np.array([d['unknown_fraction'] or 0. for d in details])
            ax.bar(x,correct,color='seagreen',label='Correct')
            ax.bar(x,wrong,bottom=correct,color='coral',label='Wrong class')
            ax.bar(x,unknown,bottom=correct+wrong,color='dimgray',label='Unknown')
            ax.set_xticks(x);ax.set_xticklabels(names,rotation=65,ha='right')
            ax.set(ylim=(0,1),ylabel='Fraction of GT class mass',title=row['scene']+' / '+row['method'])
            ax.legend();fig.tight_layout()
            fig.savefig(args.output/('errors-'+row['scene']+'-'+row['method']+'.png'),dpi=145);plt.close(fig)
        except Exception as error:
            failures.append(dict(scene=row['scene'],method=row['method'],error=str(error)))
    result=dict(source_report=record(args.report),rows=results,failures=failures,
                interpretation='Unknown does not prove missing geometry; wrong class does not uniquely identify classifier versus instance association error. GT used only to diagnose frozen predictions.')
    (args.output/'confusions.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines=['# Frozen prediction error decomposition','',result['interpretation'],'',
           '| Scene | Method | Class | IoU | Recall | Wrong class | Unknown | Largest confusion |',
           '|---|---|---|---:|---:|---:|---:|---|']
    for row in results:
        for c in sorted(row['classes'],key=lambda c:(c['official_iou'],c['name'])):
            if not c['target_mass']:continue
            largest=c['top_confusions'][0]['pred_name'] if c['top_confusions'] else 'none'
            lines.append('| '+' | '.join([row['scene'],row['method'],c['name']]+[f'{c[k]:.4f}' for k in ('official_iou','recall','wrong_known_fraction','unknown_fraction')]+[largest])+' |')
    lines+=['','Missing sources/failures: '+json.dumps(failures)]
    (args.output/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(completed=len(results),failures=failures)))


if __name__=='__main__':main()
