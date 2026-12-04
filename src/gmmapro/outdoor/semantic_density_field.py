"""Experimental immutable class-conditional Gaussian evidence decoder.

No native geometry, identity, language features or GT live here. This is an
opt-in surface-only experiment, not a replacement for the frozen default.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


def compact_support_kernel(normalized_distance):
    """S-BKI-inspired nonnegative compact taper, unit value at zero.

    Uses the scalar shape in the authors' covSparse; our Mahalanobis metric,
    coreset masses and density normalization are NOT their original mapper.
    Explicit support masking avoids floating-point tails beyond the boundary.
    """
    distance = np.asarray(normalized_distance, np.float64)
    if not np.isfinite(distance).all() or np.any(distance < 0):
        raise ValueError("finite nonnegative normalized distance required")
    local = np.minimum(distance, 1.)
    angle = 2*np.pi*local
    value = ((2+np.cos(angle))*(1-local)/3 + np.sin(angle)/(2*np.pi))
    return np.where(distance < 1., np.maximum(value, 0.), 0.)


def covariance_from_upper(upper):
    upper = np.asarray(upper, np.float64).reshape(-1, 6)
    result = np.zeros((len(upper), 3, 3), np.float64)
    result[:, (0,0,0,1,1,2), (0,1,2,1,2,2)] = upper
    result[:, (1,2,2), (0,0,1)] = upper[:, (1,2,4)]
    return result


@dataclass(frozen=True)
class SemanticDensityConfig:
    covariance_floor_m: float = .2
    support_sigma: float = 2.5
    posterior_margin: float = .1
    mode_observation_power: float = 1.0
    kernel_family: str = "truncated_gaussian"

    def __post_init__(self):
        if (not np.isfinite([self.covariance_floor_m, self.support_sigma,
                            self.posterior_margin, self.mode_observation_power]).all()
                or self.covariance_floor_m <= 0 or self.support_sigma <= 0
                or not 0 <= self.posterior_margin < 1
                or not 0 <= self.mode_observation_power <= 1):
            raise ValueError("positive finite kernel scales and posterior margin in [0,1) required")
        if self.kernel_family not in ("truncated_gaussian", "compact_taper"):
            raise ValueError("unknown semantic evidence kernel family")


class SemanticDensityField:
    """p(c|x) proportional to a compact class-conditional Gaussian mixture.

    Before optional temporal tempering, each parent/class contributes its
    existing observation mass exactly once.
    When active local modes exist, divide this mass among them; do not append
    the broad class Gaussian as another copy of the same evidence.
    """
    def __init__(self, means, covariance, class_ids, weights, *, config=SemanticDensityConfig()):
        self.means = np.asarray(means, np.float64).reshape(-1,3).copy()
        covariance = np.asarray(covariance, np.float64).reshape(-1,3,3)
        self.class_ids = np.asarray(class_ids)
        self.weights = np.asarray(weights, np.float64).reshape(-1).copy()
        n = len(self.means)
        if (len(covariance) != n or self.class_ids.shape != (n,) or len(self.weights) != n
                or self.class_ids.dtype.kind not in "iu" or np.any(self.class_ids <= 0)
                or not np.isfinite(self.means).all() or not np.isfinite(covariance).all()
                or not np.isfinite(self.weights).all() or np.any(self.weights <= 0)):
            raise ValueError("aligned finite positive labelled Gaussian evidence required")
        self.config = config
        self.classes = np.unique(self.class_ids)
        values, vectors = np.linalg.eigh(.5 * (covariance + covariance.transpose(0,2,1)))
        values = np.maximum(values, config.covariance_floor_m**2)
        self.inverse = (vectors / values[:,None,:]) @ vectors.transpose(0,2,1)
        self.radii = config.support_sigma * np.sqrt(values.max(axis=1))
        self.log_mass_density = np.log(self.weights) - .5*np.log(values).sum(axis=1)

    @classmethod
    def from_archives(cls, table, modes, occupied_component_ids, *, config=SemanticDensityConfig()):
        occupied = set(int(c) for c in occupied_component_ids)
        keys = list(zip(table["component_ids"].tolist(), table["class_ids"].tolist()))
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate parent/class evidence")
        active = {}
        for index in np.argsort(modes["mode_ids"], kind="stable"):
            parent = int(modes["parent_component_ids"][index])
            if parent not in occupied or int(modes["states"][index]) != 1:
                continue
            active.setdefault((parent, int(modes["class_ids"][index])), []).append(int(index))
        table_cov = covariance_from_upper(table["spatial_mode_covariance_upper"])
        mode_cov = covariance_from_upper(modes["spatial_mode_covariance_upper"])
        means, covariance, classes, masses = [], [], [], []
        for index in sorted(range(len(keys)), key=keys.__getitem__):
            parent, class_id = keys[index]
            if parent not in occupied:
                raise ValueError("free or absent parent cannot carry semantic evidence")
            weight = float(table["weights"][index])
            if not np.isfinite(weight) or weight <= 0:
                raise ValueError("invalid parent evidence mass")
            selected = active.get((parent,class_id), [])
            if selected:
                mode_weights = np.asarray(modes["weights"][selected], np.float64)
                if not np.isfinite(mode_weights).all() or np.any(mode_weights <= 0):
                    raise ValueError("invalid mode mass")
                fractions = mode_weights/mode_weights.sum()
                for j, fraction in zip(selected, fractions):
                    means.append(modes["spatial_mode_means"][j]); covariance.append(mode_cov[j])
                    mass = weight*fraction
                    if config.mode_observation_power != 1.0:
                        # Reuse online _mode_effective_weight at decoding only.
                        # Counts are update frames, not necessarily independent
                        # views. Parent fallback has no count in this archive
                        # schema and is explicitly left undiscounted.
                        count = modes["observations"][j]
                        if not np.isfinite(count) or count < 1 or int(count) != count:
                            raise ValueError("positive integer mode observations required")
                        mass *= int(count)**(config.mode_observation_power-1.)
                    classes.append(class_id); masses.append(mass)
            else:
                means.append(table["spatial_mode_means"][index]); covariance.append(table_cov[index])
                classes.append(class_id); masses.append(weight)
        return cls(means, covariance, np.asarray(classes,np.uint16), masses, config=config)

    def decode(self, points, base_labels, *, partition_ids=None, partition_distribution=False):
        points = np.asarray(points, np.float64).reshape(-1,3)
        base_labels = np.asarray(base_labels)
        if (base_labels.shape != (len(points),) or base_labels.dtype.kind not in "iu"
                or not np.isfinite(points).all()):
            raise ValueError("aligned finite surface and integer base labels required")
        if partition_ids is not None:
            partition_ids = np.asarray(partition_ids)
            if (partition_ids.shape != (len(points),) or partition_ids.dtype.kind not in "iu"
                    or np.any(partition_ids < 0)):
                raise ValueError("aligned nonnegative frozen partition IDs required")
        elif partition_distribution:
            raise ValueError("partition distribution requires frozen partition IDs")
        result = base_labels.copy()
        if not len(points) or not len(self.means):
            return result, {"kernels":len(self.means),"queried_points":len(points),"changed":0}
        tree = cKDTree(points)
        kernel_partition = None
        if partition_ids is not None and not partition_distribution:
            center_distance, center_nearest = tree.query(self.means,k=1,workers=1)
            kernel_partition = partition_ids[center_nearest].astype(np.int64)
            # Only attach a kernel whose center has actual local surface
            # support. This bound uses the existing noise floor and sigma,
            # not GT or the evaluation's kNN threshold. Zero is a genuine
            # uninstanced region; -1 is unsupported and cannot vote anywhere.
            supported = center_distance <= self.config.covariance_floor_m*self.config.support_sigma
            kernel_partition[~supported] = -1
        # Common rescaling avoids overflow and preserves every class ratio.
        mass_density = np.exp(self.log_mass_density-self.log_mass_density.max())
        score = np.zeros((len(points),len(self.classes)),np.float64)
        broad = exact = 0
        for index, (mean, radius) in enumerate(zip(self.means,self.radii)):
            candidates = np.asarray(tree.query_ball_point(mean,float(radius)),np.int64)
            broad += len(candidates)
            if not len(candidates):
                continue
            if kernel_partition is not None:
                candidates = candidates[partition_ids[candidates] == kernel_partition[index]]
                if not len(candidates):
                    continue
            delta = points[candidates]-mean
            distance = np.einsum("ni,ij,nj->n",delta,self.inverse[index],delta)
            keep = distance <= self.config.support_sigma**2
            candidates, distance = candidates[keep], distance[keep]
            exact += len(candidates)
            spatial = (compact_support_kernel(np.sqrt(np.maximum(distance,0.))/self.config.support_sigma)
                       if self.config.kernel_family == "compact_taper" else np.exp(-.5*distance))
            if partition_distribution and len(candidates):
                # Reverse local kernel contributions into a sparse distribution
                # over existing instance supports. Unlike a center top-1 owner,
                # a broad kernel may overlap several instances without becoming
                # permanently assigned to whichever lies nearest its mean.
                _, group = np.unique(partition_ids[candidates],return_inverse=True)
                mass = np.bincount(group,weights=spatial)
                spatial *= mass[group]/mass.sum()
            column = int(np.searchsorted(self.classes,self.class_ids[index]))
            score[candidates,column] += mass_density[index]*spatial
        total = score.sum(axis=1)
        winner = np.argmax(score,axis=1)
        winning_score = score[np.arange(len(points)),winner]
        base_score = np.zeros(len(points))
        for column, class_id in enumerate(self.classes):
            rows = base_labels == class_id
            base_score[rows] = score[rows,column]
        changed = ((total > 0) & (winning_score-base_score > self.config.posterior_margin*total)
                   & (base_labels > 0))
        result[changed] = self.classes[winner[changed]]
        return result, {"kernels":len(self.means),"queried_points":len(points),
            "broad_candidates":broad,"exact_support_pairs":exact,
            "supported_points":int(np.count_nonzero(total)),
            "partition_conditioned":partition_ids is not None,
            "partition_distribution":partition_distribution,
            "kernel_family":self.config.kernel_family,
            "kernels_with_supported_partition":int(np.count_nonzero(kernel_partition>=0)) if kernel_partition is not None else None,
            "changed":int(np.count_nonzero(result!=base_labels)),
            "kernel_array_bytes":int(sum(a.nbytes for a in
                (self.means,self.inverse,self.class_ids,self.weights,self.radii,self.log_mass_density))),
            "transient_score_bytes":score.nbytes}
