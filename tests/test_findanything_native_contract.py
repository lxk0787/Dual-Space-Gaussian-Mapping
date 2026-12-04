"""Native source/CPU contracts; optional only when external build is unavailable."""
from pathlib import Path
import importlib.util
import subprocess
import pytest
from gmmapro.outdoor.semantic_kitti import SemanticKittiDatasetConfig
from gmmapro.outdoor.findanything_gt_input import export_gt_input
from test_semantic_kitti_adapter import _write_fixture

UPSTREAM=Path("/data/external/OKVIS2-X")
BINARY=Path("/data/build/OKVIS2-X-findanything/findanything_gt_rgbd")
ROOT=Path(__file__).resolve().parents[1]


def test_smoke_gpu_uuid_not_cuda_fastest_first_ordinal():
    spec=importlib.util.spec_from_file_location("find_gt_smoke",ROOT/"scripts/run-findanything-gt-smoke.py")
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    query="index, uuid, name\n4, GPU-blackwell, Blackwell\n6, GPU-ada, RTX 4090\n"
    assert module.gpu_uuid(query,6)=="GPU-ada"
    with pytest.raises(ValueError): module.gpu_uuid(query,9)


@pytest.mark.skipif(not (UPSTREAM/".git").exists(),reason="optional pinned native source")
def test_native_integration_kernel_remains_identical():
    relative="okvis_multisensor_processing/src/SubmappingInterface.cpp"
    original=subprocess.check_output(["git","-C",str(UPSTREAM),"show",f"fc8513fd:{relative}"],text=True)
    current=(UPSTREAM/relative).read_text()
    def kernel(source):
        start=source.index("          if (visualizeSubmaps_) {",source.index("void SubmappingInterface::processSupereightFrames"))
        end=source.index("          timingProcessSeFrame.stop();",start)
        return source[start:end]
    assert kernel(current)==kernel(original)


@pytest.mark.skipif(not (UPSTREAM/".git").exists(),reason="optional pinned native source")
def test_adapter_mask_audit_does_not_edit_native_object_or_network_algorithms():
    for relative in ("okvis_mapping/src/ObjectMapping.cpp",
                     "okvis_deep_learning/src/VisionLanguageProcessor.cpp"):
        original=subprocess.check_output(["git","-C",str(UPSTREAM),"show",
            f"2268d3e:{relative}"],text=True)
        assert (UPSTREAM/relative).read_text()==original
    application=(UPSTREAM/"okvis_apps/src/findanything_gt_rgbd.cpp").read_text()
    assert 'input_mask_audit.jsonl' in application
    # Input audit is after integration completion; it cannot provide evidence
    # to this or subsequent association calls. Its own elapsed time is exposed.
    assert application.index('const auto stop=Clock::now();')<application.index('auditMasks(maskAudit,')
    assert 'input_audit_s' in application
    assert 'std::isnan(depth.at<float>(y,x))' in application


@pytest.mark.skipif(not BINARY.is_file(),reason="optional native CPU build")
def test_native_exactly_once_and_gt_world_cpu(tmp_path):
    _write_fixture(tmp_path)
    (tmp_path/"dataset/sequences/08/times.txt").write_text("0.0\n0.1\n")
    output=tmp_path/"input"
    export_gt_input(SemanticKittiDatasetConfig(root=tmp_path,end=2),output,
        camera_template=UPSTREAM/"config/replica/okvis2.yaml",
        mapping_template=UPSTREAM/"config/vbr/se2-driving.yaml")
    import os
    env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1")
    command=[str(BINARY),str(output/"camera.yaml"),str(output/"mapping.yaml"),
             str(output/"input.json"),str(tmp_path/"unused")]
    for mode in ("--validate-inputs","--geometry-contract-test"):
        result=subprocess.run(command+[mode],env=env,text=True,capture_output=True,timeout=30)
        assert result.returncode==0, result.stdout+result.stderr
    assert "2 exactly-once" in result.stdout
    assert "native range gate admits all NaNs" in result.stdout
    assert not (tmp_path/"unused").exists()
