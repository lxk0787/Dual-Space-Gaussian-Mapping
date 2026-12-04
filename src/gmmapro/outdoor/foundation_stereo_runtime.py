"""Offline constructor routing for the pinned complete FoundationStereo checkpoint.

Only used by a standalone inference process. No forward/network functions are
patched. Every parameter/buffer is subsequently loaded with strict=True.
"""
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def offline_backbone_constructors(torch_module, timm_module, upstream):
    upstream = Path(upstream).resolve()
    local_dino = upstream / "dinov2"
    if not (local_dino / "hubconf.py").is_file():
        raise FileNotFoundError("pinned vendored DINOv2 hubconf required")
    hub_load, create = torch_module.hub.load, timm_module.create_model

    def local_hub(repository, model, *args, **kwargs):
        if repository != "facebookresearch/dinov2" or kwargs.get("pretrained", False):
            raise ValueError("unexpected pretrained/network hub constructor")
        return hub_load(str(local_dino), model, *args, source="local", **kwargs)

    def no_duplicate_pretraining(name, *args, **kwargs):
        if name != "edgenext_small":
            raise ValueError("unexpected backbone constructor")
        kwargs["pretrained"] = False
        return create(name, *args, **kwargs)

    torch_module.hub.load, timm_module.create_model = local_hub, no_duplicate_pretraining
    try:
        yield
    finally:
        torch_module.hub.load, timm_module.create_model = hub_load, create


def load_offline_model(upstream, checkpoint_root):
    import sys
    import torch
    import timm
    from omegaconf import OmegaConf

    upstream, checkpoint_root = Path(upstream).resolve(), Path(checkpoint_root).resolve()
    sys.path.insert(0, str(upstream))
    from core.foundation_stereo import FoundationStereo
    config = OmegaConf.load(checkpoint_root / "cfg.yaml")
    with offline_backbone_constructors(torch, timm, upstream):
        model = FoundationStereo(config)
    # Author checkpoint contains NumPy scalar training metadata. Input is the
    # user-supplied author checkpoint, not an untrusted arbitrary pickle URL.
    checkpoint = torch.load(checkpoint_root / "model_best_bp2.pth", map_location="cpu", weights_only=False)
    result = model.load_state_dict(checkpoint["model"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError("complete checkpoint contract failed")
    return model.eval(), config, {"strict_state_load": True, "tensor_entries": len(checkpoint["model"]),
        "global_step": int(checkpoint["global_step"]), "epoch": int(checkpoint["epoch"]),
        "constructor_only_changes": ["vendored DINOv2 source, pretrained=False", "skip overwritten EdgeNeXt pretraining"],
        "torch": torch.__version__, "timm": timm.__version__}
