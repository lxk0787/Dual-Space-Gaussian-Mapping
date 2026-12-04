from types import SimpleNamespace
import pytest
from gmmapro.outdoor.foundation_stereo_runtime import offline_backbone_constructors


def test_only_expected_constructors_are_routed_and_restored(tmp_path):
    (tmp_path/"dinov2").mkdir(); (tmp_path/"dinov2/hubconf.py").touch()
    calls=[]
    def load(*args,**kwargs): calls.append((args,kwargs)); return "backbone"
    torch=SimpleNamespace(hub=SimpleNamespace(load=load));timm=SimpleNamespace(create_model=load)
    with pytest.raises(RuntimeError):
        with offline_backbone_constructors(torch,timm,tmp_path):
            torch.hub.load("facebookresearch/dinov2","dinov2_vits14",pretrained=False)
            timm.create_model("edgenext_small",pretrained=True)
            with pytest.raises(ValueError):torch.hub.load("different/model","unknown")
            with pytest.raises(ValueError):timm.create_model("different")
            raise RuntimeError("fixture constructor failure")
    assert torch.hub.load is load and timm.create_model is load
    assert calls[0][1] == {"source":"local","pretrained":False}
    assert calls[1][1] == {"pretrained":False}


def test_vendored_source_required(tmp_path):
    with pytest.raises(FileNotFoundError):
        with offline_backbone_constructors(None,None,tmp_path):pass
