"""Object-level SigLIP decisions shared by all map backends.

The released OVI rule remains the default.  The optional consensus-medoid rule
is a deterministic robust estimator over the *object table's* selected views;
it neither adds VLM queries nor copies language features into Gaussians.
"""

from typing import Mapping, Sequence

import torch


SEMANTIC_AGGREGATION_POLICIES = ("visibility", "consensus_medoid")
SEMANTIC_TEXT_PROMPT_POLICIES = ("bare", "indoor_confidence_gate")
_CANONICAL_PHRASES = ("object", "things", "stuff", "texture")
_INDOOR_TEMPLATES = (
    "{}",
    "a photo of a {} in a room",
    "an indoor {}",
    "a close-up photo of a {}",
)


def aggregate_object_features(features, visibility, policy="visibility"):
    """Aggregate selected object views without changing the selected view set.

    ``consensus_medoid`` first picks the visibility-weighted feature medoid,
    then attenuates views that disagree with it.  Square-root visibility avoids
    allowing one very large, context-heavy crop to erase several independent
    views of a small object.
    """
    if policy not in SEMANTIC_AGGREGATION_POLICIES:
        raise ValueError("unknown semantic aggregation policy: {}".format(policy))
    features = torch.as_tensor(features, dtype=torch.float32)
    visibility = torch.as_tensor(
        visibility, dtype=torch.float32, device=features.device
    ).reshape(-1)
    if features.ndim != 2 or len(features) != len(visibility) or not len(features):
        raise ValueError("semantic features and visibility must be non-empty rows")
    if policy == "visibility":
        weights = visibility / (visibility.sum() + 1.0e-6)
    else:
        normalized = features / torch.clamp(
            torch.linalg.norm(features, dim=-1, keepdim=True), min=1.0e-12
        )
        weights = torch.sqrt(torch.clamp(visibility, min=0.0))
        weights = weights / (weights.sum() + 1.0e-6)
        similarity = normalized @ normalized.T
        medoid = int(torch.argmax(similarity @ weights).item())
        consistency = torch.clamp(
            (similarity[:, medoid] + 1.0) * 0.5, min=0.0, max=1.0
        ).square()
        weights = weights * consistency
        weights = weights / (weights.sum() + 1.0e-6)
    return torch.sum(features * weights.unsqueeze(-1), dim=0)


def relative_canonical_match(feature, candidates, canonical) -> int:
    feature = feature / torch.clamp(torch.linalg.norm(feature), min=1.0e-12)
    candidates = candidates / torch.clamp(
        torch.linalg.norm(candidates, dim=-1, keepdim=True), min=1.0e-12
    )
    canonical = canonical / torch.clamp(
        torch.linalg.norm(canonical, dim=-1, keepdim=True), min=1.0e-12
    )
    relative = relative_canonical_scores(feature, candidates, canonical)
    return int(torch.argmax(relative).item())


def relative_canonical_scores(feature, candidates, canonical):
    """Return OVI's minimum relative score for every candidate label."""
    feature = feature / torch.clamp(torch.linalg.norm(feature), min=1.0e-12)
    candidates = candidates / torch.clamp(
        torch.linalg.norm(candidates, dim=-1, keepdim=True), min=1.0e-12
    )
    canonical = canonical / torch.clamp(
        torch.linalg.norm(canonical, dim=-1, keepdim=True), min=1.0e-12
    )
    query_similarity = candidates @ feature
    canonical_similarity = canonical @ feature
    relative = torch.exp(query_similarity).unsqueeze(0) / (
        torch.exp(query_similarity).unsqueeze(0)
        + torch.exp(canonical_similarity).unsqueeze(1)
    )
    return torch.min(relative, dim=0).values


def _prompt_ensemble(text_embedder, labels, templates):
    embeddings = []
    for template in templates:
        value = text_embedder.get_text_embed([
            template.format(label) for label in labels
        ])
        embeddings.append(value / torch.clamp(
            torch.linalg.norm(value, dim=-1, keepdim=True), min=1.0e-12
        ))
    mean = torch.stack(embeddings).mean(dim=0)
    return mean / torch.clamp(
        torch.linalg.norm(mean, dim=-1, keepdim=True), min=1.0e-12
    )


def confidence_gated_prompt_match(
    feature, bare_candidates, bare_canonical,
    contextual_candidates, contextual_canonical,
):
    """Choose context only when both its score and separation improve."""
    bare = relative_canonical_scores(feature, bare_candidates, bare_canonical)
    contextual = relative_canonical_scores(
        feature, contextual_candidates, contextual_canonical
    )
    bare_top = torch.topk(bare, k=min(2, len(bare)))
    contextual_top = torch.topk(contextual, k=min(2, len(contextual)))
    bare_margin = (
        bare_top.values[0] - bare_top.values[1]
        if len(bare_top.values) > 1 else bare_top.values[0]
    )
    contextual_margin = (
        contextual_top.values[0] - contextual_top.values[1]
        if len(contextual_top.values) > 1 else contextual_top.values[0]
    )
    use_context = bool(
        contextual_top.values[0] > bare_top.values[0]
        and contextual_margin > bare_margin
    )
    selected = contextual_top if use_context else bare_top
    return int(selected.indices[0].item()), use_context


def classify_ovi_instances(
    instance_semantics: Mapping,
    label_names: Sequence[str],
    valid_ids: Sequence[int],
    text_embedder,
    device,
    aggregation_policy="visibility",
    text_prompt_policy="bare",
):
    """Classify object-table features with a recorded aggregation policy."""
    if text_prompt_policy not in SEMANTIC_TEXT_PROMPT_POLICIES:
        raise ValueError("unknown semantic text prompt policy: {}".format(
            text_prompt_policy
        ))
    with torch.no_grad():
        candidate_embeddings = text_embedder.get_text_embed(label_names[1:])
        canonical_embeddings = text_embedder.get_canonical_text_embed()
        contextual_candidates = contextual_canonical = None
        if text_prompt_policy == "indoor_confidence_gate":
            contextual_candidates = _prompt_ensemble(
                text_embedder, label_names[1:], _INDOOR_TEMPLATES
            )
            contextual_canonical = _prompt_ensemble(
                text_embedder, _CANONICAL_PHRASES, _INDOOR_TEMPLATES
            )
    mapping = {}
    skipped = []
    for instance_id in sorted(instance_semantics):
        record = instance_semantics[instance_id]
        if len(record["frame_id"]) < 2:
            skipped.append(int(instance_id))
            continue
        features = torch.as_tensor(
            record["feat"], dtype=torch.float32, device=device
        )[-8:]
        visibility = torch.as_tensor(
            record["vis_area"], dtype=torch.float32, device=device
        )[-8:]
        feature = aggregate_object_features(
            features, visibility, policy=aggregation_policy
        )
        if text_prompt_policy == "bare":
            match = relative_canonical_match(
                feature, candidate_embeddings, canonical_embeddings
            )
        else:
            match, _ = confidence_gated_prompt_match(
                feature, candidate_embeddings, canonical_embeddings,
                contextual_candidates, contextual_canonical,
            )
        mapping[int(instance_id)] = int(valid_ids[match + 1])
    return mapping, skipped
