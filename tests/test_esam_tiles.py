import numpy as np
import pytest
from gmmapro.outdoor.esam_input_contract import EsamInputAdapter, TRACE_INPUT_SIZES
from gmmapro.outdoor.esam_tiles import canonical_crop_boxes, restore_crop_proposals


@pytest.mark.parametrize("hw", [(370, 1226), (1226, 370), (240, 320)])
def test_crop_coverage_order_and_aspect(hw):
    boxes = canonical_crop_boxes(hw, (240, 320))
    assert boxes == canonical_crop_boxes(hw, (240, 320))
    assert boxes[0] == (0, 0, hw[1], hw[0])
    if len(boxes) == 1:
        return
    coverage = np.zeros(hw, bool)
    for x0, y0, x1, y1 in boxes[1:]:
        coverage[y0:y1, x0:x1] = True
        assert abs((x1-x0)/(y1-y0) - 4/3) < .01
    assert coverage.all()


def test_internal_seam_rejected_original_edge_preserved():
    sha = next(k for k,v in TRACE_INPUT_SIZES.items() if v == (240, 320))
    adapter = EsamInputAdapter(sha, "traced-canonical")
    masks = np.ones((3, 240, 320), bool)
    boxes = np.array([[0, 30, 100, 200], [30, 30, 319, 200], [30, 30, 200, 200]], np.float32)
    original_boxes = boxes.copy()
    restored, result_boxes, keep = restore_crop_proposals(adapter, masks, boxes, (0,0,320,240), (240,640))
    assert keep.tolist() == [True, False, True]
    assert not restored[:, :, 320:].any()
    np.testing.assert_array_equal(boxes, original_boxes)
    np.testing.assert_array_equal(result_boxes, boxes[keep])


def test_empty_crop_and_shift():
    sha = next(k for k,v in TRACE_INPUT_SIZES.items() if v == (240, 320))
    adapter = EsamInputAdapter(sha, "traced-canonical")
    masks, boxes, keep = restore_crop_proposals(adapter, np.empty((0,240,320),bool),
        np.empty((0,4),np.float32), (100,0,420,240), (240,640))
    assert masks.shape == (0,240,640) and boxes.shape == (0,4) and keep.shape == (0,)
    with pytest.raises(ValueError): canonical_crop_boxes((370, 1226), (240,320), overlap=1)
