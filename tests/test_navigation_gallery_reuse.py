import importlib.util
import json
from pathlib import Path

import pytest


def test_reuse_requires_matching_inputs_results_and_images(tmp_path):
    file=Path(__file__).resolve().parents[1]/'scripts/render-certified-navigation-gallery.py'
    spec=importlib.util.spec_from_file_location('gallery',file)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    source=tmp_path/'input'/'Easy';source.mkdir(parents=True)
    (source/'mesh.npz').write_bytes(b'frozen-mesh')
    result=tmp_path/'results.json';result.write_text('{}')
    old=tmp_path/'old'/'Easy';old.mkdir(parents=True)
    (old/'scene.png').write_bytes(b'checked-image')
    meta=dict(scene='Easy',seed=0,displayed_tasks=[0],
        input_hashes={'mesh.npz':mod.sha(source/'mesh.npz')},
        output_hashes={'scene.png':mod.sha(old/'scene.png')},
        results={'splat':{'path':str(result),'sha256':mod.sha(result)}})
    (old/'manifest.json').write_text(json.dumps(meta))
    manifest={'Easy':{'splat':[dict(path=str(result),sha256=mod.sha(result),manifest={'seed':0})]}}
    cfg=dict(input_root=str(source.parent),limit=1)
    assert mod.reuse_scene('Easy',old.parent,tmp_path/'out',manifest,cfg)==meta
    assert (tmp_path/'out'/'Easy'/'scene.png').read_bytes()==b'checked-image'
    (old/'scene.png').write_bytes(b'stale-image')
    with pytest.raises(AssertionError):mod.reuse_scene('Easy',old.parent,tmp_path/'bad',manifest,cfg)
    (old/'scene.png').write_bytes(b'checked-image')
    (source/'mesh.npz').write_bytes(b'changed-map')
    with pytest.raises(AssertionError):mod.reuse_scene('Easy',old.parent,tmp_path/'bad2',manifest,cfg)
