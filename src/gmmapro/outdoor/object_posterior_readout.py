"""Query-time mixture of object class posteriors, never an identity update.

The fixed scale matches the frozen region frontend. Language vectors remain one
per object; no vocabulary probabilities are stored on objects or Gaussians.
"""
import numpy as np

from .provisional_language_readout import (
    ProvisionalLanguageView, apply_provisional_reliability)


LOGIT_SCALE = 100.0


def query_object_posteriors(responsibility, entity_ids, bank, text_features, label_ids,
                            *, top_k, reject_score=0., gradients=None):
    """Mix p(class|object) by retained p(object|x), preserving unknown mass.

    Confidence is the unconditional winning class mass. ``conditional_posterior``
    is diagnostic only and never used for publication or rejection.
    """
    if not np.isfinite(reject_score):
        raise ValueError('finite rejection score required')
    text = np.asarray(text_features, np.float64)
    raw_labels = np.asarray(label_ids)
    if (text.ndim != 2 or raw_labels.ndim != 1 or len(text) == 0
            or len(text) != len(raw_labels)
            or raw_labels.dtype.kind not in 'iu' or np.any(raw_labels <= 0)
            or np.any(raw_labels > np.iinfo(np.uint16).max)
            or len(set(map(int, raw_labels))) != len(raw_labels)):
        raise ValueError('unique positive uint16 query vocabulary required')
    labels = raw_labels.astype(np.uint16)
    norm = np.linalg.norm(text, axis=1, keepdims=True)
    if not np.isfinite(text).all() or np.any(norm <= 0):
        raise ValueError('finite nonzero text vectors required')
    text = text / norm
    order = np.argsort(labels); labels, text = labels[order], text[order]

    view = ProvisionalLanguageView(bank)
    probability, adjusted = apply_provisional_reliability(
        responsibility, entity_ids, view, top_k=top_k, gradients=gradients)
    ids = np.asarray(entity_ids, np.int64).reshape(-1)
    records = {int(row['track_id']): row for row in view.records(stable_only=True)}
    posterior = np.zeros((len(ids), len(labels)), np.float64)
    available = np.zeros(len(ids), bool)
    for row, entity in enumerate(ids):
        record = records.get(int(entity))
        if record is None:
            continue
        vector = np.asarray(record['prototype'], np.float64)
        if len(vector) != text.shape[1]:
            raise ValueError('image/text feature space mismatch')
        cosine = (vector / np.linalg.norm(vector)) @ text.T
        logits = LOGIT_SCALE * cosine
        weight = np.exp(logits - logits.max())
        posterior[row] = weight / weight.sum()
        available[row] = True

    score = np.asarray(probability @ posterior)
    available_mass = np.asarray(probability @ available.astype(float)).ravel()
    winner = np.argmax(score, axis=1)
    confidence64 = score[np.arange(len(score)), winner]
    output = np.where((available_mass > 0) & (confidence64 >= reject_score),
                      labels[winner], 0).astype(np.uint16)
    derivative = None
    if adjusted is not None:
        derivative = np.stack([gradient @ posterior for gradient in adjusted], axis=-1)
    conditional = np.divide(confidence64, available_mass,
                            out=np.zeros_like(confidence64), where=available_mass > 0)
    diagnostics = dict(available_mass=available_mass,
                       conditional_posterior=conditional,
                       class_scores=score, probability=probability,
                       gradients=adjusted)
    return output, confidence64.astype(np.float32), derivative, diagnostics
