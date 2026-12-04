import numpy as np
import pytest

from gmmapro.outdoor import OviOutdoorProtocol, encode_depth_uint16
from gmmapro.outdoor.ovi_adapter import decode_ovi_colors


def test_palette_decoder_matches_original_full_scan_loop_exactly():
    rng=np.random.RandomState(7)
    colors=rng.randint(0,256,(300000,3)).astype(np.uint8)
    palette={tuple(map(int,color)):(i+1,i%19+1) for i,color in enumerate(colors[:500])}
    palette[(0,0,0)]=(900,3)
    colors[501]=[0,0,0]
    palette[tuple(map(int,colors[0]))]=(1001,5)  # same last-write collision rule
    labels=np.zeros(len(colors),np.uint16);ids=np.zeros(len(colors),np.uint32)
    for color,(iid,label) in palette.items():
        mask=np.all(colors==np.asarray(color,np.uint8),axis=1)
        labels[mask]=label;ids[mask]=iid
    actual=decode_ovi_colors(colors,palette)
    np.testing.assert_array_equal(actual[0],labels)
    np.testing.assert_array_equal(actual[1],ids)
    empty=decode_ovi_colors(colors,{})
    assert not empty[0].any() and not empty[1].any()


def test_outdoor_protocol_records_all_adapted_ovi_parameters():
    protocol = OviOutdoorProtocol(
        max_depth_m=100.0,
        depth_units_per_m=100.0,
        tsdf_voxel_size_m=0.2,
        visible_area_threshold_pixels=256,
        view_bbox_voxel_m=0.2,
    )
    assert protocol.ovi_arguments() == {
        "depth_scale": 100.0,
        "raycast_max_depth_m": 100.0,
        "tsdf_max_ray_length_m": 100.0,
        "tsdf_voxel_size_m": 0.2,
        "visible_area_threshold_pixels": 256,
        "view_bbox_voxel_m": 0.2,
    }
    assert protocol.depth_resolution_m == pytest.approx(0.01)


def test_depth_encoding_is_deterministic_and_excludes_invalid_samples():
    protocol = OviOutdoorProtocol(max_depth_m=100.0, depth_units_per_m=100.0)
    depth = np.asarray(
        [[np.nan, -1.0, 0.0, 0.014, 1.234, 99.994, 100.0]], dtype=np.float32
    )
    encoded = encode_depth_uint16(depth, protocol)
    np.testing.assert_array_equal(
        encoded,
        np.asarray([[0, 0, 0, 1, 123, 9999, 0]], dtype=np.uint16),
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_depth_m": 0.0},
        {"depth_units_per_m": 0.0},
        {"max_depth_m": 100.0, "depth_units_per_m": 1000.0},
        {"tsdf_voxel_size_m": 0.0},
        {"visible_area_threshold_pixels": 0},
        {"view_bbox_voxel_m": 0.0},
    ],
)
def test_outdoor_protocol_rejects_invalid_or_overflowing_values(kwargs):
    with pytest.raises(ValueError):
        OviOutdoorProtocol(**kwargs)
