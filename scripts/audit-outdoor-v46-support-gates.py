#!/usr/bin/env python3
"""No-GT audit of committed-mode eligibility and local competition ceilings.

Reconstructs only the already-tested finalized evidence/local-mode path, not
geometry integration or tracking. Seeds are excluded and labeled separately.
"""
import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("report_v46", ROOT / "scripts/generate-outdoor-v46-report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)
from gmmapro.outdoor import residual_local_modes as replay
from gmmapro.outdoor.semantic_map import GaussianSemanticMap


def audit(run):
    g = report.sk.archive(run / "raw_predictions/gmmap_ellipsoids.npz")
    m = report.sk.archive(run / "maps/gmmap/semantic_local_modes.npz")
    r = report.sk.archive(run / "maps/gmmap/semantic_regions.npz")
    t = report.sk.archive(run / "maps/gmmap/semantic_table.npz")
    config = report.gaussian_semantic_config_from_mapping(report.load(run / "resolved_config.json")["gmmap"])
    if config.semantic_cosine_prototype_blend != 0 or config.graph_update_rule != "legacy":
        raise ValueError("this audit requires the frozen v22/v34 legacy context path")
    geometry = replay._occupied_geometry(g)
    evidence = replay._semantic_tables(t)
    evidence = replay._view_adjusted(evidence, m["parent_component_ids"], m["class_ids"], m["states"], m["view_masks"], config)
    evidence = replay._context_evidence(geometry, replay._globally_balanced(evidence, config), config)
    covariance = replay._covariances(m["spatial_mode_covariance_upper"])
    by_id = {int(cid): i for i, cid in enumerate(geometry["ids"])}
    region_by_mode = {int(mid): i for i in np.flatnonzero(r["committed"])
                      for mid in r["mode_ids"][r["mode_offsets"][i]:r["mode_offsets"][i+1]]}
    active, eligible = np.flatnonzero(m["states"] == 1), []
    dominant = {pid: min(table, key=lambda c: (-table[c], c)) for pid, table in evidence.items() if table}
    for i in active:
        pid = int(m["parent_component_ids"][i])
        if pid in by_id and pid in dominant and replay._mode_eligible(i, dominant[pid], m["class_ids"], m["weights"], m["observations"], covariance, config):
            eligible.append(int(i))
    decoded = replay._consensus_classes(eligible, m["mode_ids"], m["parent_component_ids"], m["class_ids"], m["weights"], m["observations"], m["view_masks"], m["spatial_mode_means"], covariance, config)
    counts = dict(active_modes=len(active), surface_eligible_modes=len(eligible),
                  uncommitted=0, same_dominant=0, consensus_region_mismatch=0,
                  minority_competitors=0, confidence_bound_rejection=0,
                  no_parent_sample_in_support=0, likelihood_margin_rejection=0,
                  modes_with_winning_sample=0)
    sampler = GaussianSemanticMap(None, config)
    for i in eligible:
        region = region_by_mode.get(int(m["mode_ids"][i]))
        if region is None:
            counts["uncommitted"] += 1
            continue
        pid = int(m["parent_component_ids"][i]); cls = decoded[i]
        if cls == dominant[pid]:
            counts["same_dominant"] += 1
            continue
        if cls != int(r["class_ids"][region]):
            counts["consensus_region_mismatch"] += 1
            continue
        counts["minority_competitors"] += 1
        confidence = evidence[pid][dominant[pid]] / sum(evidence[pid].values())
        # spatial likelihood cannot exceed 1; this rejection needs no sample.
        if confidence + config.region_surface_override_margin > 1:
            counts["confidence_bound_rejection"] += 1
            continue
        p = by_id[pid]
        points = sampler._sample_native_component({"mean": geometry["means"][p], "covariance": geometry["covariances"][p]})
        cov = covariance[i] + np.eye(3)*config.mode_covariance_floor_m**2
        vals, vec = np.linalg.eigh(cov)
        cov = (vec*np.maximum(vals,config.mode_covariance_floor_m**2)[None])@vec.T
        delta = points-m["spatial_mode_means"][i]
        d = np.einsum("ni,ij,nj->n",delta,np.linalg.inv(cov),delta)
        spatial = np.exp(-.5*d)
        valid = (d<=config.mode_support_sigma**2)&(spatial>=config.mode_min_likelihood)
        if not np.any(valid):
            counts["no_parent_sample_in_support"] += 1
        elif not np.any(valid & (spatial>=confidence+config.region_surface_override_margin)):
            counts["likelihood_margin_rejection"] += 1
        else:
            counts["modes_with_winning_sample"] += 1
    assert sum(counts[k] for k in ("uncommitted","same_dominant","consensus_region_mismatch","minority_competitors")) == len(eligible)
    assert sum(counts[k] for k in ("confidence_bound_rejection","no_parent_sample_in_support","likelihood_margin_rejection","modes_with_winning_sample")) == counts["minority_competitors"]
    return {"scope": "persisted mode-only ordered gates; seeds excluded; no GT; winning modes are not unique changed points",
            "counts": counts, "actual_surface_overrides_including_seeds": report.load(run/"scene_metrics.json")["gmmap"]["statistics"]["semantic_region_surface_overrides"],
            "source": str(run), "source_manifest": report.audit.record(run/"manifest.json")}


if __name__ == "__main__":
    result = {dataset: audit(runs["v46"]) for dataset,runs in report.RUNS.items()}
    report.write(report.OUT / "support_gate_audit.json", result)
    print(result)
