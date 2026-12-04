import pytest
import torch
from clip.model import CLIP

from gmmapro.evaluation.findanything_text import ReleasedCLIPText, text_state_dict


def test_restored_text_tower_matches_official_clip_encode_text_without_visual_weights():
    torch.manual_seed(3)
    full = CLIP(embed_dim=32, image_resolution=16, vision_layers=1, vision_width=64,
                vision_patch_size=8, context_length=8, vocab_size=256,
                transformer_width=64, transformer_heads=1, transformer_layers=2).eval()
    state = text_state_dict({"model." + name: value for name, value in full.state_dict().items()})
    assert not any(key.startswith("visual") for key in state)
    restored = ReleasedCLIPText(state)
    tokens = torch.tensor([[254, 20, 31, 255, 0, 0, 0, 0], [254, 100, 255, 0, 0, 0, 0, 0]])
    with torch.inference_mode():
        assert torch.equal(full.encode_text(tokens), restored(tokens))
    with pytest.raises(ValueError, match="token shape"):
        restored(tokens[:, :-1])


def test_restored_text_rejects_missing_state_instead_of_random_initialization():
    with pytest.raises(ValueError, match="lacks"):
        ReleasedCLIPText({})
