"""An audit must refuse a different revision's geometry or support."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
import pytest


@pytest.mark.parametrize('mismatch',['geometry','support'])
def test_estimated_body_audit_rejects_mixed_map_revision(tmp_path,mismatch):
    repo=Path(__file__).resolve().parents[1];task=tmp_path/'task';task.mkdir()
    geometry=task/'native_geometry.npz';geometry.write_bytes(b'not-read-before-provenance-check')
    profile=tmp_path/'profiles.json';profile.write_text('{}')
    (task/'manifest.json').write_text(json.dumps(dict(profiles=str(profile))))
    support=tmp_path/'support';support.mkdir();(support/'ground_support.npz').write_bytes(b'also-not-read')
    nav=tmp_path/'nav.json';nav.write_text(json.dumps(dict(
        map_sha256='different' if mismatch=='geometry' else hashlib.sha256(geometry.read_bytes()).hexdigest(),
        support_sha256='different',support_path=str(support))))
    out=tmp_path/'audit'
    proc=subprocess.run([sys.executable,str(repo/'scripts/audit-go2w-estimated-ground.py'),
        '--task-map',str(task),'--navigation-json',str(nav),'--output',str(out)],
        env=dict(os.environ,PYTHONPATH=str(repo/'src'),CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True)
    assert proc.returncode!=0
    assert ('different map' if mismatch=='geometry' else 'Ground support changed') in proc.stderr
    assert not (out/'results.json').exists()
