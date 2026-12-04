import struct
import numpy as np
import pytest
from gmmapro.real_capture.io import RGB,DEPTH,decode_image,pair_images,stamp_ns


def image_blob(image,encoding,frame='optical'):
    data=bytearray(b'\x00\x01\x00\x00'+struct.pack('<iI',100,123))
    def u32(v):
        data.extend(b'\0'*((-(len(data)-4))%4));data.extend(struct.pack('<I',v))
    def string(s):
        b=s.encode()+b'\0';u32(len(b));data.extend(b)
    string(frame);u32(image.shape[0]);u32(image.shape[1]);string(encoding)
    data.extend(b'\0');u32(image.strides[0]);u32(image.nbytes);data.extend(image.tobytes())
    return bytes(data)


def test_decode_cdr_different_string_alignment_rgb_depth():
    for frame in ['a','optical','camera_color_optical_frame']:
        for image,encoding in [(np.arange(24,dtype=np.uint8).reshape(2,4,3),'rgb8'),
                               (np.arange(8,dtype=np.uint16).reshape(2,4),'16UC1')]:
            t,result,metadata=decode_image(image_blob(image,encoding,frame))
            np.testing.assert_array_equal(result,image);assert t==100000000123
            assert metadata['frame']==frame


def test_truncated_or_wrong_payload_is_rejected():
    b=image_blob(np.ones((2,2),np.uint16),'16UC1')
    with pytest.raises(ValueError):decode_image(b[:-1])
    with pytest.raises(ValueError):stamp_ns(b'bad')


def test_pair_headers_not_message_order_and_startup_depth_outlier():
    rows=[dict(topic=DEPTH,stamp_ns=-90_000_000_000),dict(topic=RGB,stamp_ns=100_000_000),
          dict(topic=DEPTH,stamp_ns=99_900_000),dict(topic=RGB,stamp_ns=200_000_000),
          dict(topic=DEPTH,stamp_ns=199_900_000)]
    paired,rejected=pair_images(rows[::-1]);assert not rejected
    assert [r['delta_ns'] for r in paired]==[-100000,-100000]


def test_no_reused_depth_or_fake_associations():
    rows=[dict(topic=DEPTH,stamp_ns=100),dict(topic=RGB,stamp_ns=101),dict(topic=RGB,stamp_ns=102)]
    paired,rejected=pair_images(rows);assert len(paired)==len(rejected)==1


def test_manual_sensor_occlusion_not_applied_to_third_session():
    from gmmapro.real_capture.quality import contamination_mask
    assert not contamination_mask((400,640),False).any()
    mask=contamination_mask((400,640),True)
    assert mask[196,243]>0
    assert .08 < (mask>0).mean() < .15


def test_source_output_must_not_modify_capture(tmp_path):
    from gmmapro.real_capture.io import audit
    with pytest.raises(ValueError,match='inside source'):
        audit(tmp_path,tmp_path/'derived')


def test_real_scene_adapter_cannot_sneak_into_benchmark_scoring(tmp_path):
    import json
    from gmmapro.real_capture.mapping import validate_sensor_mapping_manifest
    path=tmp_path/'profiles.json'
    path.write_text(json.dumps(dict(schema='go2w_domain_inputs_v1',evaluation_ground_truth_available=False,
        profiles=dict(indoor=dict(root=str(tmp_path/'indoor'),frames=[dict(frame_id=0)])))))
    args=dict(scenes=['indoor'],data_root=tmp_path,start=0,end=1,step=1,stop_after='mapping')
    record=validate_sensor_mapping_manifest(path,**args)
    assert record['benchmark_dataset'] is None and not record['accuracy_evaluated']
    with pytest.raises(ValueError,match='benchmark evaluation'):
        validate_sensor_mapping_manifest(path,**dict(args,stop_after='evaluate'))
    with pytest.raises(ValueError,match='grid'):
        validate_sensor_mapping_manifest(path,**dict(args,end=2))
