from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gmmapro.outdoor.dense_clip_regions import (
    DenseMaskedOpenCLIPRegionEncoder,
    fractional_patch_mask_weights,
    gaussian_attention_addition,
    interpolate_visual_position_embedding,
    naclip_reduced_final_attention,
    pool_masked_patch_descriptors,
)
from gmmapro.outdoor.proposals import OutdoorProposalFrame, save_proposal_frame
from gmmapro.outdoor.semantic_map import SemanticFrame
from gmmapro.outdoor.segmentation import ProposalCLIPSemanticProvider


def test_gaussian_addition_has_exact_distances_and_zero_cls_support():
    addition = gaussian_attention_addition(
        (2, 3), 5.0, dtype=torch.float64, device=torch.device("cpu")
    )
    assert addition.shape == (7, 7)
    assert torch.count_nonzero(addition[0]) == 0
    assert torch.count_nonzero(addition[:, 0]) == 0
    assert addition[1, 1] == 1.0
    assert addition[1, 2] == pytest.approx(np.exp(-1.0 / 50.0))
    assert addition[1, 6] == pytest.approx(np.exp(-5.0 / 50.0))
    torch.testing.assert_close(addition, addition.T)


def test_reduced_attention_matches_direct_kk_gaussian_projection():
    torch.manual_seed(4)
    attention = torch.nn.MultiheadAttention(4, 2, batch_first=True)
    block = SimpleNamespace(attn=attention, ln_1=torch.nn.LayerNorm(4))
    tokens = torch.randn(2, 5, 4, dtype=torch.float32)

    actual = naclip_reduced_final_attention(block, tokens, (2, 2), 5.0)

    normalized = block.ln_1(tokens)
    _, keys, values = torch.nn.functional.linear(
        normalized, attention.in_proj_weight, attention.in_proj_bias
    ).chunk(3, dim=-1)
    keys = keys.reshape(2, 5, 2, 2).transpose(1, 2)
    values = values.reshape(2, 5, 2, 2).transpose(1, 2)
    logits = keys @ keys.transpose(-1, -2) * (2 ** -0.5)
    logits += gaussian_attention_addition(
        (2, 2), 5.0, dtype=logits.dtype, device=logits.device
    )[None, None]
    expected = torch.softmax(logits, dim=-1) @ values
    expected = expected.transpose(1, 2).reshape(2, 5, 4)
    expected = attention.out_proj(expected)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_position_embedding_preserves_cls_and_native_grid_exactly():
    position = torch.arange(5 * 3, dtype=torch.float32).reshape(5, 3)
    visual = SimpleNamespace(
        grid_size=(2, 2), positional_embedding=torch.nn.Parameter(position)
    )
    native = interpolate_visual_position_embedding(
        visual, (2, 2), torch.float32, torch.device("cpu")
    )
    torch.testing.assert_close(native, position[None], rtol=0.0, atol=0.0)
    resized = interpolate_visual_position_embedding(
        visual, (3, 4), torch.float32, torch.device("cpu")
    )
    assert resized.shape == (1, 13, 3)
    torch.testing.assert_close(resized[0, 0], position[0])


def _explicit_fractional_weights(mask, patch_shape, padded_shape):
    result = []
    patch_height, patch_width = patch_shape
    for row in range(0, padded_shape[0], patch_height):
        for column in range(0, padded_shape[1], patch_width):
            support = mask[row:row + patch_height, column:column + patch_width]
            result.append(float(support.sum()) / (patch_height * patch_width))
    return result


def test_fractional_mask_pool_preserves_thin_pixels_and_padded_boundaries():
    masks = torch.zeros((3, 3, 5), dtype=torch.bool)
    masks[0, 0, 0] = True
    masks[1, 2, 4] = True
    masks[2, :, :] = True
    weights = fractional_patch_mask_weights(masks, (2, 2), (4, 6))
    for index in range(3):
        expected = _explicit_fractional_weights(
            masks[index].numpy(), (2, 2), (4, 6)
        )
        np.testing.assert_allclose(weights[index].numpy(), expected)
    assert weights[0, 0] == 0.25
    assert weights[1, -1] == 0.25
    # The bottom-right source patch has one real pixel and three padded pixels.
    assert weights[2, -1] == 0.25


def test_fractional_mask_pool_rejects_cropping_and_misaligned_padding():
    masks = torch.ones((1, 3, 5), dtype=torch.bool)
    with pytest.raises(ValueError, match="cannot crop"):
        fractional_patch_mask_weights(masks, (2, 2), (2, 6))
    with pytest.raises(ValueError, match="align"):
        fractional_patch_mask_weights(masks, (2, 2), (4, 5))


def test_spherical_mask_pool_filters_empty_and_preserves_permutation():
    patches = torch.tensor([[3.0, 0.0], [0.0, 4.0], [-5.0, 0.0]])
    weights = torch.tensor([
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0],
    ])
    pooled, valid = pool_masked_patch_descriptors(patches, weights)
    assert valid.tolist() == [True, False, True]
    torch.testing.assert_close(
        pooled[0], torch.tensor([2 ** -0.5, 2 ** -0.5])
    )
    permutation = torch.tensor([2, 0, 1])
    permuted, permuted_valid = pool_masked_patch_descriptors(
        patches, weights[permutation]
    )
    torch.testing.assert_close(permuted, pooled[permutation])
    torch.testing.assert_close(permuted_valid, valid[permutation])


def test_dense_encoder_rejects_masks_outside_image_contract():
    encoder = object.__new__(DenseMaskedOpenCLIPRegionEncoder)
    encoder.visual = SimpleNamespace(
        proj=torch.empty((4, 2)),
        conv1=SimpleNamespace(weight=torch.empty(1)),
    )
    rgb = np.zeros((3, 5, 3), np.uint8)
    with pytest.raises(ValueError, match="align"):
        encoder.encode_regions(rgb, np.zeros((1, 4, 5), bool))


def test_real_dense_forward_on_tiny_vit_preserves_mask_order():
    from open_clip.transformer import VisionTransformer
    torch.manual_seed(11)
    visual = VisionTransformer(image_size=8, patch_size=4, width=16,
                               layers=2, heads=2, mlp_ratio=2, output_dim=8).eval()
    visual.image_mean = (0.48145466, 0.4578275, 0.40821073)
    visual.image_std = (0.26862954, 0.26130258, 0.27577711)
    encoder = DenseMaskedOpenCLIPRegionEncoder(SimpleNamespace(visual=visual))
    rgb = np.random.default_rng(3).integers(0, 256, (7, 13, 3), dtype=np.uint8)
    masks = np.zeros((3, 7, 13), bool)
    masks[0, :, 0] = True
    masks[2, :, 8:] = True
    vectors, kept = encoder.encode_regions(rgb, masks)
    assert kept.tolist() == [0, 2]
    assert vectors.shape == (2, 8)
    assert torch.isfinite(vectors).all()
    torch.testing.assert_close(vectors.norm(dim=1), torch.ones(2))
    again, kept_again = encoder.encode_regions(rgb, masks)
    torch.testing.assert_close(again, vectors, rtol=0, atol=0)
    np.testing.assert_array_equal(kept, kept_again)
    text = torch.nn.functional.normalize(torch.randn(3,8), dim=-1)
    classes, confidence, gap = encoder.predict_local_classes(rgb, text)
    assert classes.shape == confidence.shape == gap.shape == (7,13)
    assert np.all((confidence >= 0) & (confidence <= 1))
    assert np.all(gap >= 0)
    for actual, expected in zip(encoder.predict_local_classes(rgb, text), (classes,confidence,gap)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('runner', ['run-semantickitti-outdoor-benchmark.py',
                                  'run-kitti360-semantic-benchmark.py'])
def test_dataset_runners_forward_descriptor_configuration(runner):
    import ast
    path = Path(__file__).resolve().parents[1] / 'scripts' / runner
    tree = ast.parse(path.read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == 'ProposalCLIPSemanticProvider']
    assert len(calls) == 1
    kwargs = {kw.arg for kw in calls[0].keywords}
    assert {'region_descriptor_provider', 'dense_gaussian_sigma',
            'retain_region_class_scores', 'dense_local_completion'}.issubset(kwargs)


def _frame(frame_id=0):
    return SemanticFrame(
        frame_id=frame_id,
        rgb=np.zeros((4, 4, 3), np.uint8),
        depth_m=np.ones((4, 4), np.float32),
        world_from_camera=np.eye(4),
        intrinsics=np.eye(3),
    )


@pytest.mark.parametrize('local_completion', [False, True])
def test_dense_provider_dispatch_uses_one_frame_encoder_not_crop_calls(
    tmp_path, monkeypatch, local_completion
):
    import open_clip
    import gmmapro.outdoor.segmentation as segmentation
    import gmmapro.outdoor.native_local_clip as native_local

    class FakeLocal:
        def __init__(self, *args, **kwargs):
            self.calls = 0

        def provenance(self):
            return {'provider': 'independent-unit-test-local'}

        def predict_local_classes(self, rgb, unused_text):
            self.calls += 1
            return np.ones((4, 4), int), np.ones((4, 4)), np.ones((4, 4))

    monkeypatch.setattr(native_local, 'NativeNACLIPLocalEncoder', FakeLocal)

    class FakeModel:
        def __init__(self):
            self.image_calls = 0

        def eval(self):
            return self

        def encode_text(self, tokens):
            return torch.eye(2, dtype=torch.float32)

        def encode_image(self, _batch):
            self.image_calls += 1
            raise AssertionError("dense provider must not issue crop encode_image calls")

    class FakeDenseEncoder:
        def __init__(self, model, *, gaussian_sigma):
            self.model = model
            self.calls = 0
            model.dense_encoder = self
            assert gaussian_sigma == 5.0

        def provenance(self):
            return {"algorithm": "unit-test-dense", "mask_pool": "fractional"}

        def encode_regions(self, rgb, masks):
            self.calls += 1
            assert rgb.shape == (4, 4, 3)
            assert masks.shape == (2, 4, 4)
            return torch.tensor([[1.0, 0.0], [0.0, 1.0]]), np.asarray([0, 1])

    model = FakeModel()
    monkeypatch.setattr(
        open_clip,
        "create_model_and_transforms",
        lambda *args, **kwargs: (model, None, lambda image: torch.ones((3, 4, 4))),
    )
    monkeypatch.setattr(
        open_clip,
        "get_tokenizer",
        lambda *args, **kwargs: lambda names: torch.zeros((len(names), 4), dtype=torch.long),
    )
    monkeypatch.setattr(segmentation, "DenseMaskedOpenCLIPRegionEncoder", FakeDenseEncoder)
    monkeypatch.setattr(
        segmentation,
        "cached_openclip_checkpoint_record",
        lambda *args, **kwargs: {
            "checkpoint_sha256": "a" * 64,
            "checkpoint_path": "/cached/unit-test.safetensors",
            "checkpoint_size_bytes": 1,
            "checkpoint_revision": "unit-test",
        },
    )
    masks = np.zeros((2, 4, 4), bool)
    masks[0, :2, :2] = True
    masks[1, 2:, 2:] = True
    save_proposal_frame(
        tmp_path / "000000.npz",
        OutdoorProposalFrame(
            masks=masks,
            scores=np.asarray([1.0, 0.9], np.float32),
            boxes_xyxy=np.asarray([[0, 0, 2, 2], [2, 2, 4, 4]], np.float32),
            source_categories=np.full(2, -1, np.int16),
            source="unit-test",
        ),
    )
    provider = ProposalCLIPSemanticProvider(
        ("car", "road"),
        tmp_path,
        (10, 40),
        device="cpu",
        cache_dir=tmp_path / "weights",
        region_descriptor_provider="dense_mask_naclip_reduced_kk_gaussian_v1",
        persist_region_features=True,
        dense_local_completion=local_completion,
        local_encoder_provider='native_naclip',
        local_encoder_checkpoint='/unused/unit-test.pt',
    )
    prediction = provider.predict(_frame())
    assert model.image_calls == 0
    assert model.dense_encoder.calls == 1
    np.testing.assert_array_equal(prediction.labels[:2, :2], 10)
    np.testing.assert_array_equal(prediction.labels[2:, 2:], 40)
    assert [feature.entity_id for feature in provider.last_region_features] == [1, 2]
    assert provider.feature_provenance["checkpoint_sha256"] == "a" * 64
    assert provider.feature_provenance["bank_compatibility"].startswith("distinct")
    if local_completion:
        assert provider.local_encoder.calls == 1
        assert provider.local_encoder is not provider.dense_region_encoder
        assert not provider.feature_provenance['local_semantic_completion']['object_bank_injection']
        assert provider.last_local_class_evidence is not None
        # Independent scalar local output never overwrites region feature vectors.
        np.testing.assert_array_equal(provider.last_region_features[0].feature, [1, 0])
        np.testing.assert_array_equal(provider.last_region_features[1].feature, [0, 1])


def test_masked_crop_provider_remains_default_and_does_not_require_checkpoint_hash(
    tmp_path, monkeypatch
):
    import open_clip
    import gmmapro.outdoor.segmentation as segmentation

    class FakeModel:
        def eval(self):
            return self

        def encode_text(self, _tokens):
            return torch.eye(2)

    monkeypatch.setattr(
        open_clip,
        "create_model_and_transforms",
        lambda *args, **kwargs: (FakeModel(), None, lambda image: torch.ones((3, 4, 4))),
    )
    monkeypatch.setattr(
        open_clip,
        "get_tokenizer",
        lambda *args, **kwargs: lambda names: torch.zeros((len(names), 4), dtype=torch.long),
    )
    monkeypatch.setattr(
        segmentation,
        "cached_openclip_checkpoint_record",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must stay off")),
    )
    provider = ProposalCLIPSemanticProvider(
        ("car", "road"), tmp_path, (10, 40), device="cpu", cache_dir=tmp_path
    )
    assert provider.region_descriptor_provider == "masked_crop"
    assert provider.dense_region_encoder is None
    assert "checkpoint_sha256" not in provider.feature_provenance


def test_local_alias_changes_only_local_text_and_records_exact_prompts(tmp_path, monkeypatch):
    import open_clip
    import gmmapro.outdoor.segmentation as segmentation
    captured = []
    class Model:
        def eval(self): return self
        def encode_text(self, tokens): return tokens.float()
    def tokenize(names):
        captured.append(names)
        return torch.tensor([[1.,0.], [0.,1.]]) if len(captured)==1 else torch.tensor([[1.,0.], [1.,1.]])
    monkeypatch.setattr(open_clip, 'create_model_and_transforms', lambda *a,**k: (Model(),None,None))
    monkeypatch.setattr(open_clip, 'get_tokenizer', lambda *a,**k: tokenize)
    monkeypatch.setattr(segmentation, 'DenseMaskedOpenCLIPRegionEncoder', lambda *a,**k: SimpleNamespace(provenance=lambda: {}))
    p = ProposalCLIPSemanticProvider(('car','trunk'),tmp_path,(10,71),device='cpu',cache_dir=tmp_path,
        dense_local_completion=True, local_prompt_overrides={'trunk':'tree trunk'})
    assert captured == [['a photo of a car','a photo of a trunk'],['a photo of a car','a photo of a tree trunk']]
    torch.testing.assert_close(p.text, torch.eye(2))
    assert not torch.equal(p.local_text, p.text)
    assert p.target_class_names == ('car','trunk')
    assert p.feature_provenance['local_semantic_completion']['prompt_strings'] == captured[1]
