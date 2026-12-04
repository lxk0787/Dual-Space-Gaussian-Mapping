import json
from pathlib import Path
from gmmapro.real_capture.refinement import extend_quality,complete_proposals
from gmmapro.real_capture.io import sha256


def test_quality_revision_is_independent_and_uses_no_inference_for_verified_frames(tmp_path):
    p=tmp_path/'old';(p/'quality_masks').mkdir(parents=True)
    checkpoint=tmp_path/'model';checkpoint.write_bytes(b'unit checkpoint, not a model')
    mask=p/'quality_masks/000000.png';mask.write_bytes(b'unit mask bytes')
    (p/'export_manifest.json').write_text(json.dumps(dict(frames=[dict(frame_id=0)])))
    (p/'quality_manifest.json').write_text(json.dumps(dict(checkpoint=dict(sha256=sha256(checkpoint)),
        contamination_roi_normalized=None,frames=[dict(frame_id=0,mask_sha256=sha256(mask))])))
    result=extend_quality(p,tmp_path/'new',checkpoint)
    assert result['revision']['new_masks']==0 and not result['revision']['original_masks_modified']
    revised=tmp_path/'new/quality_masks/000000.png'
    assert revised.stat().st_ino!=mask.stat().st_ino
    revised.write_bytes(b'changed independently');assert mask.read_bytes()==b'unit mask bytes'


def test_verified_fastsam_reuse_has_no_model_forward_and_keeps_exclusion_pixels(tmp_path):
    rgb=tmp_path/'rgb';rgb.write_bytes(b'unit RGB bytes');mask=tmp_path/'mask';mask.write_bytes(b'unit exclusion bytes')
    row=dict(frame_id=0,source_frame_id=42,rgb=str(rgb),quality_mask=str(mask))
    old=tmp_path/'old.json';new=tmp_path/'new.json';payload=dict(profiles=dict(outdoor=dict(frames=[row])))
    old.write_text(json.dumps(payload));new.write_text(json.dumps(payload))
    run=tmp_path/'run';(run/'proposals').mkdir(parents=True);proposal=run/'proposals/000000.npz';proposal.write_bytes(b'unit cached artifact')
    (run/'proposals/manifest.json').write_text(json.dumps(dict(frames=[dict(frame_id=0,masks=2,sha256=sha256(proposal),rgb_sha256=sha256(rgb))])))
    result=complete_proposals(old,new,run,tmp_path/'output')
    assert result['generated_frames']==0 and result['reused_frames']==1
    assert sha256(tmp_path/'output/000000.npz')==sha256(proposal)
