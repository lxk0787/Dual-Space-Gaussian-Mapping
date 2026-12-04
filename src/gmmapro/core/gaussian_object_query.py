"""One finite Gaussian -> object responsibility decoder for both domains.

No dataset, semantic vocabulary, GT or tracker enters the query algorithm.
Adapters may supply object-conditioned atoms or shared occupied geometry.
Snapshot IDs must never be mistaken for persistent online component IDs.
"""
from dataclasses import dataclass
import numpy as np

from .object_responsibility import ObjectResponsibilityTable


@dataclass(frozen=True)
class QuerySupport:
    indptr: np.ndarray
    columns: np.ndarray
    likelihood: np.ndarray
    gradient: np.ndarray
    source: object = None


class GaussianObjectQuery:
    def __init__(self, component_ids, means, covariances, responsibilities, *,
                 support_sigma=3., regularizer=0., minimum_likelihood=0., threads=4,
                 exclusion=None, support_index=None):
        import gmmap_cpp
        self.ids = np.array(component_ids, np.uint64, copy=True)
        if not np.array_equal(self.ids, responsibilities.component_ids):
            raise ValueError('responsibility/geometry ID mismatch')
        self.means = np.array(means, np.float64, copy=True)
        self.covariances = np.array(covariances, np.float64, copy=True)
        if (self.means.shape != (len(self.ids),3) or self.covariances.shape != (len(self.ids),3,3)
                or not np.isfinite(self.means).all() or not np.isfinite(self.covariances).all()
                or not np.allclose(self.covariances,self.covariances.transpose(0,2,1))
                or not np.isfinite([regularizer,support_sigma,minimum_likelihood]).all()
                or regularizer < 0 or support_sigma <= 0 or not 0 <= minimum_likelihood <= 1
                or not isinstance(threads,int) or threads < 1):
            raise ValueError('invalid occupied Gaussian support')
        cov = self.covariances + np.eye(3)[None]*regularizer
        if len(cov) and np.any(np.linalg.eigvalsh(cov) <= 0):
            raise ValueError('positive definite covariance required')
        self._support_index = support_index
        if support_index is not None:
            # Reuse only an exact, immutable native geometry index. Equal IDs
            # alone are insufficient: a fuse may keep an ID but change Sigma.
            if (support_index.native is None
                    or not np.array_equal(support_index.snapshot.ids, self.ids)
                    or not np.array_equal(support_index.snapshot.means, self.means)
                    or not np.array_equal(support_index.snapshot.covariances, self.covariances)
                    or not np.array_equal(support_index.covariance, cov)
                    or support_index.sigma != support_sigma
                    or support_index.minimum != minimum_likelihood):
                raise ValueError('incompatible shared occupied support index')
            self.operator = support_index.native
        else:
            self.operator = gmmap_cpp.EllipsoidSupportQuery(
                self.means, np.linalg.inv(cov),
                support_sigma*np.sqrt(np.diagonal(cov,axis1=1,axis2=2)),
                support_sigma, minimum_likelihood)
        self.responsibilities, self.threads = responsibilities, int(threads)
        if exclusion is not None and len(exclusion.owners)!=len(self.ids):
            raise ValueError('exclusion/component ID alignment mismatch')
        self.exclusion=exclusion
        for array in (self.ids,self.means,self.covariances):
            array.flags.writeable = False

    def support(self, points):
        points = np.asarray(points,np.float64).reshape(-1,3)
        if not np.isfinite(points).all(): raise ValueError('finite points required')
        if self._support_index is not None:
            return self._support_index.query(points, gradients=False)
        method = getattr(self.operator, 'query_values', self.operator.query)
        return QuerySupport(*method(points,self.threads,8000000), source=self)

    def query_from_support(self, support):
        """Consume frame-local support, never cache points across revisions."""
        if support.source is not self and (self._support_index is None
                                           or support.source is not self._support_index):
            raise ValueError('stale or foreign occupied support index')
        result=self.responsibilities.query(support,self.ids)
        if self.exclusion is not None:
            from .support_algebra import hard_sparse_support
            ids,_=hard_sparse_support(support.indptr,support.columns,support.likelihood,self.ids)
            columns=np.searchsorted(self.ids,ids).astype(np.int64)
            columns[ids==0]=-1
            result=self.exclusion.apply(result,columns)
        return result

    def query(self, points):
        return self.query_from_support(self.support(points))

    def decode(self, points, *, chunk_size=8192, return_parents=False):
        if chunk_size < 1: raise ValueError('positive query chunk size required')
        labels = np.zeros(len(points),np.int64)
        confidence = np.zeros(len(points),np.float64)
        unknown = np.zeros(len(points),np.float64)
        parents = np.zeros(len(points),np.uint64) if return_parents else None
        for begin in range(0,len(points),chunk_size):
            end = min(begin+chunk_size,len(points))
            support = self.support(points[begin:end])
            query = self.query_from_support(support)
            if return_parents:
                from .support_algebra import hard_sparse_support
                parents[begin:end], _ = hard_sparse_support(
                    support.indptr, support.columns, support.likelihood, self.ids)
            labels[begin:end] = query.labels(); unknown[begin:end] = query.unknown
            if query.probabilities.shape[1]:
                confidence[begin:end] = query.probabilities.max(axis=1).toarray().ravel()
        result = (labels,confidence,unknown)
        return result + (parents,) if return_parents else result


def from_object_model(model):
    """Read-only v25 snapshot adapter; row IDs are snapshot-local, not lineage."""
    from scipy.sparse import csr_matrix
    from gmmapro.evaluation.gmm_compression import _covariances_from_records
    records = model.records
    ids = np.arange(1,len(records)+1,dtype=np.uint64)
    objects,inverse = np.unique(records['label'].astype(np.int64),return_inverse=True)
    mass = np.asarray(records['weight'],np.float64)
    matrix = csr_matrix((mass,(np.arange(len(ids)),inverse)),shape=(len(ids),len(objects)))
    table = ObjectResponsibilityTable(ids,objects,matrix,top_k=1)
    return GaussianObjectQuery(ids,records['mean'],_covariances_from_records(records),table,
                               support_sigma=model.support_sigma)


def from_occupied_graph(snapshot, graph, config, *, causal_exclusion=False, support_index=None):
    """No new commit thresholds: retain graph's existing commitment gate.

    Within a committed row, all eligible positive hypotheses retain mass.
    Ineligible hypotheses stay unknown rather than boosting the winner.
    """
    evidence = {}
    owners = np.zeros(len(snapshot.ids), np.int64)
    for row, component in enumerate(snapshot.ids):
        component = int(component)
        owners[row] = graph.component_entity(component)
        if not owners[row]: continue
        scores = {int(obj):max(0.,graph.score(component,obj))
                  for obj in graph._positive.get(component,{})}
        total = sum(scores.values())
        if total > 0:
            evidence[component] = {
                obj:value/total for obj,value in scores.items() if value > 0 and
                len(graph._views.get((component,obj),())) >= graph.config.minimum_committed_views}
    records = [dict(component_id=int(c),is_free=False) for c in snapshot.ids]
    table = ObjectResponsibilityTable.from_records(
        records,evidence,top_k=graph.config.top_k_instances_per_component)
    exclusion=None
    if causal_exclusion:
        from .causal_exclusion import CausalExclusion
        views={}
        for (component,obj),frames in graph._views.items():
            views.setdefault(obj,set()).update(frames)
        exclusion=CausalExclusion(owners,views)
    return GaussianObjectQuery(snapshot.ids,snapshot.means,snapshot.covariances,table,
        support_sigma=config.support_sigma,regularizer=config.covariance_regularizer,
        minimum_likelihood=config.minimum_likelihood,threads=config.support_threads,
        exclusion=exclusion,support_index=support_index)
