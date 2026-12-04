import importlib.util
from pathlib import Path
import sys

import torch
import numpy as np

path = Path(__file__).resolve().parents[1] / 'scripts/requery-cf-supplement.py'
spec = importlib.util.spec_from_file_location('cf_supplement', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_valid_exact_and_invalid_not_contaminating_chunk():
    torch.manual_seed(4)
    text = torch.randn(3, 8)
    feats = torch.randn(17, 8)
    expected = module.eval_utils.compute_semseg_preds(feats, text, .5, .1, 100000)
    pred, score = module.query(feats, text)
    assert torch.equal(pred, expected)
    assert torch.isfinite(score).all()
    mixed = torch.cat([feats[:5], torch.zeros(1, 8), feats[5:]])
    pred2, score2 = module.query(mixed, text)
    assert pred2[5] == 0 and score2[5] == 0
    assert torch.equal(torch.cat([pred2[:5], pred2[6:]]), expected)
    assert torch.isfinite(score2).all()


def test_original_chunk_boundaries_and_finite_ap_events():
    torch.manual_seed(9)
    text = torch.randn(3, 8)
    feat = torch.randn(11, 8)
    feat[2] = 0
    pred, scores = module.query(feat, text, chunk_size=5)
    for start in range(0, len(feat), 5):
        part = feat[start:start+5]
        valid = torch.linalg.vector_norm(part, dim=1) > 0
        expected = module.eval_utils.compute_semseg_preds(part[valid], text, .5, .1, 100000)
        assert torch.equal(pred[start:start+5][valid], expected)
    from gmmapro.evaluation.outdoor_full import confidence_table, ap_events
    ids = np.ones(60, dtype=np.int32)
    confidence = confidence_table(ids, np.resize(scores.numpy(), 60))
    events = ap_events(ids, ids, ids, confidence, [.25, .5, .75])
    assert all(np.isfinite(event[0]) for group in events.values() for event in group['events'])
    assert all(not group.get('unavailable', False) for group in events.values())
