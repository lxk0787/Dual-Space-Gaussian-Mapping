"""Restore only the released FindAnything CLIP text tower, without new weights."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from clip.model import CLIP, LayerNorm, Transformer

from .findanything_native import sha256_file

OFFICIAL_VISION_SHA256 = "fbd6423f00f9389a3c9ada9d5b49205ac935afcc6a32230d2c061f057e3907fa"


class ReleasedCLIPText(nn.Module):
    """Use the installed official CLIP encode_text with strictly loaded state."""

    def __init__(self, state):
        super().__init__()
        required = ("token_embedding.weight", "positional_embedding", "text_projection")
        if any(name not in state for name in required):
            raise ValueError("checkpoint lacks the CLIP text tower")
        vocabulary, width = state["token_embedding.weight"].shape
        context = len(state["positional_embedding"])
        layers = sorted({int(name.split(".")[2]) for name in state
                         if name.startswith("transformer.resblocks.")})
        if not layers or layers != list(range(len(layers))) or width % 64:
            raise ValueError("unsupported CLIP text transformer layout")
        self.context_length = context
        self.token_embedding = nn.Embedding(vocabulary, width)
        self.positional_embedding = nn.Parameter(torch.empty(context, width))
        self.text_projection = nn.Parameter(torch.empty_like(state["text_projection"], dtype=torch.float32))
        self.ln_final = LayerNorm(width)
        causal = torch.full((context, context), float("-inf")).triu_(1)
        self.transformer = Transformer(width, len(layers), width // 64, causal)
        self.load_state_dict(state, strict=True)
        self.eval()

    @property
    def dtype(self):
        return self.token_embedding.weight.dtype

    def forward(self, tokens):
        if tokens.ndim != 2 or tokens.shape[1] != self.context_length:
            raise ValueError("token shape disagrees with released context length")
        return CLIP.encode_text(self, tokens)


def text_state_dict(state, prefix="model."):
    roots = ("transformer.", "token_embedding.", "ln_final.")
    direct = {"positional_embedding", "text_projection"}
    selected = {}
    for key, value in state.items():
        if not key.startswith(prefix):
            continue
        name = key[len(prefix):]
        if name in direct or name.startswith(roots):
            selected[name] = value.detach().cpu().float()
    return selected


def load_released_text_encoder(path: Path):
    digest = sha256_file(path)
    if digest != OFFICIAL_VISION_SHA256:
        raise ValueError("FindAnything vision checkpoint differs from pinned upstream SHA")
    # Do not invoke the scripted vision forward: it embeds a cuda:0 device.
    archive = torch.jit.load(str(path), map_location="cpu")
    encoder = ReleasedCLIPText(text_state_dict(archive.state_dict()))
    return encoder, digest
