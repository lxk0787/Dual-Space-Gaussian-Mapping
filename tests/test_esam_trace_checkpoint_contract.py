from pathlib import Path
import hashlib
import pytest


def test_released_fast_trace_has_internal_resize_and_unscaled_boxes():
    path=Path('/checkpoints/FindAnything/esam-model-fast.pt')
    if not path.is_file():
        pytest.skip('released local checkpoint needed for independent trace audit')
    import torch
    from gmmapro.outdoor.esam_input_contract import FAST_SHA, EsamInputAdapter
    assert hashlib.sha256(path.read_bytes()).hexdigest()==FAST_SHA
    model=torch.jit.load(str(path),map_location='cpu')
    code,constants=model.code_with_constants
    assert 'False, [0.5, 0.5]' in code
    assert '[2., 2.]' in code
    x=constants.c159/512.;y=constants.c162/512.
    assert int(((x<160)&(y<120)).sum())==9
    assert int(((x<320)&(y<240)).sum())==36
    adapter=EsamInputAdapter(FAST_SHA,'trace-verified')
    assert adapter.size==(480,640) and adapter.box_to_external_scale==2.
