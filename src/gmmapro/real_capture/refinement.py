"""Immutable input revisions for third-capture RGB-D-only reconstruction."""
import json,shutil
from pathlib import Path
from .io import atomic_json,sha256


def extend_quality(processed,output,checkpoint):
    """Reuse verified masks and infer only previously unprocessed return frames.

    RGB/depth point to existing lossless exports. Mask copies are independent,
    not writable hard links into the previous experiment.
    """
    processed,output,checkpoint=map(Path,[processed,output,checkpoint])
    output.mkdir(parents=True,exist_ok=False)
    export=json.loads((processed/'export_manifest.json').read_text())
    quality=json.loads((processed/'quality_manifest.json').read_text())
    if quality['checkpoint']['sha256']!=sha256(checkpoint):raise ValueError('Quality model changed')
    known={r['frame_id']:r for r in quality['frames']};missing=[];rows=[]
    destination=output/'quality_masks';destination.mkdir()
    for frame in export['frames']:
        fid=frame['frame_id'];source=processed/'quality_masks'/f'{fid:06d}.png'
        if fid not in known:missing.append(frame);continue
        if not source.is_file() or sha256(source)!=known[fid]['mask_sha256']:raise ValueError('Unverified old quality mask')
        shutil.copy2(source,destination/source.name);rows.append(known[fid])
    if missing:
        tail=output/'quality_extension';tail.mkdir();atomic_json(tail/'export_manifest.json',dict(export,frames=missing))
        from .quality import prepare_quality
        added=prepare_quality(tail,checkpoint,contamination=bool(quality['contamination_roi_normalized']))
        for row in added['frames']:
            source=tail/'quality_masks'/f"{row['frame_id']:06d}.png";shutil.copy2(source,destination/source.name)
        rows+=added['frames']
    rows.sort(key=lambda r:r['frame_id'])
    result=dict(quality,frames=rows,last_time_s=None,
        revision=dict(parent=str(processed),parent_quality_sha256=sha256(processed/'quality_manifest.json'),
            reused_masks=len(known),new_masks=len(missing),raw_images_copied=False,original_masks_modified=False))
    atomic_json(output/'export_manifest.json',export);atomic_json(output/'quality_manifest.json',result)
    return result


def seed_indoor_frontend(previous_profiles,profiles,previous_run,output):
    """Only image-dependent artifacts; NEVER poses, identity or VLM history."""
    previous_profiles,profiles,previous_run,output=map(Path,[previous_profiles,profiles,previous_run,output])
    if (output/'pipeline.json').exists():raise ValueError('Do not seed a started map run')
    output.mkdir(parents=True,exist_ok=True)
    old=json.loads(previous_profiles.read_text())['profiles']['indoor'];new=json.loads(profiles.read_text())['profiles']['indoor']
    by_id={r['source_frame_id']:r for r in old['frames']};receipt=[]
    cf=previous_run/'cache/cropformer/scannet/indoor';depth=previous_run/'cache/depth_segments/scannet/indoor'
    cf_meta={r['frame_id']:r for r in json.loads((cf/'cropformer_manifest.json').read_text())['records']}
    depth_meta={r['frame_id']:r for r in json.loads((depth/'depth_segments_manifest.json').read_text())['records']}
    for row in new['frames']:
        source=by_id.get(row['source_frame_id'])
        if source is None:continue
        i,j=source['frame_id'],row['frame_id'];record=dict(source_frame_id=row['source_frame_id'],old_index=i,new_index=j)
        if sha256(source['rgb'])==sha256(row['rgb']):
            a=cf/f'{i}.png';b=output/f'cache/cropformer/scannet/indoor/{j}.png'
            if sha256(a)!=cf_meta[i]['sha256']:raise ValueError('CropFormer artifact hash mismatch')
            b.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a,b);record['cropformer_reused']=True
        if sha256(source['depth'])==sha256(row['depth']):
            a=depth/f'{i:05d}_mask.png';b=output/f'cache/depth_segments/scannet/indoor/{j:05d}_mask.png'
            if sha256(a)!=depth_meta[i]['sha256']:raise ValueError('Depth artifact hash mismatch')
            b.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a,b);record['depth_reused']=True
        receipt.append(record)
    result=dict(parent=str(previous_run),parent_profiles_sha256=sha256(previous_profiles),profiles_sha256=sha256(profiles),
        records=receipt,pose_identity_language_state_reused=False)
    atomic_json(output/'verified_frontend_seed.json',result);return result


def complete_proposals(previous_profiles,profiles,previous_run,output):
    """Reuse masked FastSAM output only if RGB AND exclusion pixels match."""
    previous_profiles,profiles,previous_run,output=map(Path,[previous_profiles,profiles,previous_run,output])
    output.mkdir(parents=True,exist_ok=False)
    old=json.loads(previous_profiles.read_text())['profiles']['outdoor'];data=json.loads(profiles.read_text());new=data['profiles']['outdoor']
    lookup={r['source_frame_id']:r for r in old['frames']};parent=json.loads((previous_run/'proposals/manifest.json').read_text())
    cache={r['frame_id']:r for r in parent['frames']};missing=[];rows={}
    for row in new['frames']:
        source=lookup.get(row['source_frame_id']);i=row['frame_id']
        if source is not None and all(sha256(source[k])==sha256(row[k]) for k in ['rgb','quality_mask']):
            path=previous_run/f"proposals/{source['frame_id']:06d}.npz"
            if sha256(path)!=cache[source['frame_id']]['sha256']:raise ValueError('FastSAM artifact hash mismatch')
            shutil.copy2(path,output/f'{i:06d}.npz');rows[i]=dict(cache[source['frame_id']],frame_id=i,reused=True)
        else:missing.append(row)
    if missing:
        from .mapping import proposals
        temporary=output/'missing_inputs.json';atomic_json(temporary,dict(data,profiles=dict(outdoor=dict(new,frames=missing))))
        folder=output/'generated_missing';proposals(temporary,folder)
        generated=json.loads((folder/'manifest.json').read_text())
        for source,record in zip(missing,generated['frames']):
            i=source['frame_id'];path=folder/f"{record['frame_id']:06d}.npz";shutil.copy2(path,output/f'{i:06d}.npz')
            rows[i]=dict(record,frame_id=i,reused=False)
    result=dict(parent,frames=[rows[i] for i in range(len(new['frames']))],parent=str(previous_run),profiles_sha256=sha256(profiles),
        reused_frames=len(rows)-len(missing),generated_frames=len(missing),mask_and_rgb_hashes_checked=True)
    atomic_json(output/'manifest.json',result);return result
