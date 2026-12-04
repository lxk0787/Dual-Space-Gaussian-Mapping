#!/usr/bin/env python3
"""Execute the pinned RayFronts semantic evaluator without source edits.

RayFronts imports its optional Rerun visualizer eagerly.  The container's
Python 3.8 cannot import the current Rerun wheel, although official headless
evaluation never uses it.  This wrapper provides an empty module only when the
caller explicitly selects ``vis=null`` and otherwise forwards every Hydra
argument to the pinned upstream script unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import types

import torch


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--rayfronts-root", type=Path, default=Path("/data/external/RayFronts")
    )
    parser.add_argument("--prediction-output", type=Path)
    options, upstream = parser.parse_known_args()
    return options, upstream


def main() -> None:
    options, upstream = parse_args()
    root = options.rayfronts_root.resolve()
    script = root / "scripts" / "semseg_eval.py"
    if not script.is_file():
        raise FileNotFoundError(script)
    if not any(argument in {"vis=null", "~vis"} for argument in upstream):
        raise ValueError("official wrapper requires explicit vis=null or ~vis")
    sys.modules["rerun"] = types.ModuleType("rerun")
    sys.path.insert(0, str(root / "scripts"))
    sys.path.insert(0, str(root))
    sys.argv = [str(script), *upstream]
    # Current upstream uses PEP-585 annotations (e.g. dict[str, ...]) but its
    # runtime dependencies in this container are pinned to Python 3.8.  Future
    # annotations defer those type expressions and do not alter executable
    # math or control flow.  The upstream file itself remains byte-for-byte
    # untouched and its real path is retained for Hydra's relative config.
    source = script.read_text(encoding="utf-8")
    relative_config = 'config_path="../rayfronts/configs"'
    if source.count(relative_config) != 1:
        raise RuntimeError("unexpected RayFronts Hydra entry-point layout")
    # Loading under a registered compatibility module would otherwise make
    # Hydra interpret the relative path as ``pkg://rayfronts.configs``.  Pin it
    # to the exact directory selected from the recorded upstream checkout.
    source = source.replace(
        relative_config,
        f'config_path={str(root / "rayfronts" / "configs")!r}',
    )
    code = compile(
        "from __future__ import annotations\n" + source,
        str(script),
        "exec",
    )
    # Register the compatibility-loaded evaluator as a real module.  Hydra and
    # OmegaConf resolve deferred dataclass annotations through
    # ``sys.modules[cls.__module__]``; executing into an anonymous dictionary
    # would therefore lose names imported by the upstream script (Tuple, Any,
    # ...).  A non-``__main__`` name also prevents the source's final guard
    # from invoking the evaluator twice, so call the decorated entry point
    # explicitly after loading it.
    module_name = "_gmmapro_rayfronts_semseg_eval"
    module = types.ModuleType(module_name)
    module.__file__ = str(script)
    module.__package__ = None
    module.__cached__ = None
    sys.modules[module_name] = module
    exec(code, module.__dict__)
    if options.prediction_output is not None:
      output = options.prediction_output.resolve()

      def predict_and_save(self, semseg_gt_xyz, semseg_gt_label,
                           feats_xyz, feats_feats, text_embeds, vis=True):
        if (self.feat_compressor is not None and
            not self.cfg.querying.compressed):
          feats_feats = self.feat_compressor.decompress(feats_feats)
        aligned = self.encoder.align_spatial_features_with_language(
          feats_feats.unsqueeze(-1).unsqueeze(-1)).squeeze(-1).squeeze(-1)
        pred_index = module.eval_utils.compute_semseg_preds(
          aligned, text_embeds, self.cfg.prompt_denoising_thresh,
          self.cfg.prediction_thresh, self.cfg.chunk_size)
        m = self.compute_semseg_metrics(
          semseg_gt_label, pred_index, semseg_gt_xyz, feats_xyz)
        if vis and self.vis is not None:
          self.vis.log_label_pc(feats_xyz, pred_index, layer="predictions/voxels")
        index_to_id = torch.as_tensor(
          self.dataset._cat_index_to_id, device=pred_index.device,
          dtype=torch.long)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
          "semseg_pred_xyz": feats_xyz.detach().cpu(),
          "semseg_pred_index": pred_index.detach().cpu(),
          "semseg_pred_nyu40_id": index_to_id[pred_index].detach().cpu(),
          "cat_index_to_id": index_to_id.detach().cpu(),
          "cat_index_to_name": list(self.dataset._cat_index_to_name),
        }, output)
        output.with_suffix(".json").write_text(json.dumps({
          "schema_version": 1,
          "prediction_output": str(output),
          "num_points": int(feats_xyz.shape[0]),
          "class_names": list(self.dataset._cat_index_to_name),
        }, indent=2, sort_keys=True), encoding="utf-8")
        return m

      module.SemSegEval.predict_and_semseg_eval = predict_and_save
    module.main()


if __name__ == "__main__":
    main()
