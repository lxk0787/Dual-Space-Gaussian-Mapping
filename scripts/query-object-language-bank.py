#!/usr/bin/env python3
"""Rank saved object tracks for new OpenCLIP text queries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.outdoor.object_language_bank import TrackLanguageBank  # noqa: E402


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--text", action="append", required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache-dir", type=Path, default=Path("/checkpoints/open_clip"))
    parser.add_argument("--prompt-template", default="a photo of a {text}")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--support-index", type=Path)
    parser.add_argument("--native-map", type=Path)
    parser.add_argument("--support-limit", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    bank = TrackLanguageBank.load(args.bank)
    support_index = None
    if args.support_index is not None:
        from gmmapro.outdoor.object_support_index import ObjectSupportIndex
        if args.native_map is None:
            raise ValueError("--support-index requires its matching --native-map")
        support_index = ObjectSupportIndex.load(
            args.support_index, native_map=args.native_map, language_bank=args.bank
        )
    provenance = bank.feature_provenance
    from gmmapro.outdoor.language_query import encode_queries
    encode_started = time.perf_counter()
    features, prompts, text_encoder = encode_queries(provenance, args.text,
        device=args.device, cache_dir=args.cache_dir, prompt_template=args.prompt_template)
    encode_elapsed = time.perf_counter() - encode_started
    query_started = time.perf_counter()
    rankings = [bank.query(feature, top_k=args.top_k) for feature in features]
    if support_index is not None:
        for ranking in rankings:
            for record in ranking:
                record["occupied_gaussian_support"] = support_index.for_track(
                    record["track_id"], limit=args.support_limit
                )
    query_elapsed = time.perf_counter() - query_started
    payload = {
        "schema_version": 1,
        "bank": str(args.bank.resolve()),
        "feature_provenance": provenance,
        "minimum_observations": bank.minimum_observations,
        "bank_statistics": bank.statistics(),
        "support_index_statistics": support_index.statistics() if support_index is not None else None,
        "timing_s": {"text_model_load_tokenize_encode": encode_elapsed, "bank_ranking_total": query_elapsed},
        "text_encoder": text_encoder,
        "limitations": "cosine rankings are not calibrated presence probabilities; no GT retrieval or navigation success is measured",
        "queries": [
            {
                "text": text,
                "prompt": prompt,
                "tracks": ranked,
            }
            for text, prompt, ranked in zip(args.text, prompts, rankings)
        ],
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
