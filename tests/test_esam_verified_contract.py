import numpy as np
from gmmapro.outdoor.esam_input_contract import EsamInputAdapter, FAST_SHA


def test_fast_external_size_and_mask_box_coordinates():
    adapter = EsamInputAdapter(FAST_SHA, "trace-verified")
    assert adapter.size == (480, 640)
    assert adapter.prepare(np.zeros((370,1226,3),np.uint8)).shape==(480,640,3)
    # TorchScript computes boxes on the HALF-resolution grid, upsamples only
    # masks, then returns both.  Verify this distinction at the public boundary.
    masks=np.zeros((1,480,640),bool);masks[:,40:82,60:122]=True
    boxes=np.asarray([[30,20,60,40]],np.float32)
    restored,external=adapter.restore(masks,boxes,(480,640))
    assert np.array_equal(restored,masks)
    assert np.array_equal(external,[[60,40,120,80]])
    yy,xx=np.nonzero(restored[0])
    assert [xx.min(),yy.min()]==external[0,:2].tolist()
    assert [xx.max()-1,yy.max()-1]==external[0,2:].tolist()
    assert adapter.manifest()["contract_version"]==2


def test_legacy_fast_contract_remains_explicitly_reproducible():
    old=EsamInputAdapter(FAST_SHA,"traced-canonical")
    assert old.size==(240,320)
    assert old.manifest()["known_legacy_fast_contract_error"]
    assert old.box_to_external_scale==1.


def test_original_trace_has_no_internal_factor_two():
    sha="428d6c0409fffa6f9b5ce713ca635d22b2f4800817c1e4daed323d5c2e38735e"
    a=EsamInputAdapter(sha,"trace-verified")
    assert a.size==(480,640) and a.box_to_external_scale==1.
