#!/usr/bin/env python3
"""Text retrieval from the paper's serialized object descriptors.

This entrypoint calls the original ranking and language-encoder modules; it
does not infer object identities, alter Gaussian maps or use ground truth.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np


def indoor(serialized, checkpoint, text, top_k):
    import torch
    from transformers import AutoModel, AutoProcessor
    from gmmapro.evaluation.gmm_compression import load_model
    from gmmapro.navigation.retrieval import rank_objects
    model = load_model(serialized / 'lineage_instance_gmm.bin')
    with np.load(serialized / 'object_table.npz', allow_pickle=False) as objects:
        ids = objects['instance_ids']
        descriptors = objects['semantic_embeddings']
    valid = np.isin(ids, np.unique(model.records['label']))
    encoder = AutoModel.from_pretrained(str(checkpoint), local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
    prompt = 'a photo of a ' + text
    inputs = processor(text=[prompt], padding='max_length', truncation=True,
                       return_tensors='pt')
    with torch.inference_mode():
        query = encoder.get_text_features(**inputs).float().numpy()[0]
    tick = time.perf_counter()
    ranked = rank_objects(ids, descriptors, query, top_k=top_k, eligible=valid)
    return dict(prompt=prompt, encoder='SigLIP large patch16 384', ranking=ranked,
                resident_ranking_s=time.perf_counter() - tick)


def outdoor(bank_path, text, top_k):
    from gmmapro.outdoor.object_language_bank import TrackLanguageBank
    from gmmapro.outdoor.language_query import encode_queries
    bank = TrackLanguageBank.load(bank_path)
    features, prompts, provenance = encode_queries(bank.feature_provenance, [text], device='cpu')
    tick = time.perf_counter()
    ranked = bank.query(features[0], top_k=top_k)
    return dict(prompts=prompts, encoder=provenance, ranking=ranked,
                resident_ranking_s=time.perf_counter() - tick)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--indoor-map', type=Path, help='serialized_map directory')
    group.add_argument('--outdoor-bank', type=Path, help='object_language_bank.npz')
    parser.add_argument('--siglip', type=Path,
                        default=Path('/checkpoints/huggingface/google/siglip-large-patch16-384'))
    parser.add_argument('--query', required=True)
    parser.add_argument('--top-k', type=int, default=5)
    args = parser.parse_args()
    if not args.query.strip() or args.top_k <= 0:
        parser.error('nonempty text and positive top-k required')
    result = indoor(args.indoor_map, args.siglip, args.query, args.top_k) if args.indoor_map else outdoor(args.outdoor_bank, args.query, args.top_k)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
