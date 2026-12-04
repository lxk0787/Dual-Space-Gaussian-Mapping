import numpy as np
import pytest
from gmmapro.outdoor.semantic_density_field import SemanticDensityField, SemanticDensityConfig, compact_support_kernel


def test_gaussian_density_competition_margin_and_unknown_not_filled():
    field = SemanticDensityField([[0,0,0],[2,0,0]], [np.eye(3)*.04]*2,
        np.array([1,2]), [1.,1.])
    points = np.array([[0,0,0],[2,0,0],[8,0,0],[2,0,0]])
    original = np.array([2,1,1,0])
    result, stats = field.decode(points,original)
    assert result.tolist() == [1,2,1,0]
    assert original.tolist() == [2,1,1,0]
    assert stats["changed"] == 2


def test_class_mixture_mass_is_not_duplicated_and_free_parent_rejected():
    table = {"component_ids":np.array([10]), "class_ids":np.array([1]),"weights":np.array([100.]),
        "spatial_mode_means":np.array([[0,0,0]]),"spatial_mode_covariance_upper":np.array([[1,0,0,1,0,1]])}
    modes = {"mode_ids":np.array([2,1,3]), "parent_component_ids":np.array([10,10,20]),
        "class_ids":np.array([1,1,2]),"states":np.array([1,1,1]),"weights":np.array([1.,3.,99.]),
        "spatial_mode_means":np.array([[1,0,0],[-1,0,0],[0,0,0]]),
        "spatial_mode_covariance_upper":np.tile([.1,0,0,.1,0,.1],(3,1))}
    field = SemanticDensityField.from_archives(table,modes,[10])
    assert len(field.weights) == 2 and field.weights.tolist() == [75.,25.]
    assert field.weights.sum() == 100.
    with pytest.raises(ValueError,match="free or absent"):
        SemanticDensityField.from_archives(table,modes,[])


def test_index_matches_exhaustive_density_and_preserves_ties():
    rng = np.random.RandomState(0)
    means = rng.normal(size=(12,3)); cov = np.tile(np.eye(3)*.1,(12,1,1))
    classes = np.arange(12)%3+1; weights = rng.uniform(.1,2,12)
    points = rng.normal(size=(100,3)); base = rng.randint(1,4,100)
    cfg = SemanticDensityConfig(posterior_margin=0.)
    field = SemanticDensityField(means,cov,classes,weights,config=cfg)
    actual,_ = field.decode(points,base)
    delta = points[:,None,:]-means[None,:,:]
    distance = np.sum(delta**2,axis=2)/.1
    kernels = weights[None,:]*np.exp(-.5*distance)*(distance<=cfg.support_sigma**2)
    score = np.stack([kernels[:,classes==c].sum(axis=1) for c in (1,2,3)],axis=1)
    winner = score.argmax(axis=1)+1
    keep = score.max(axis=1)>score[np.arange(100),base-1]
    expected = np.where(keep,winner,base)
    assert np.array_equal(actual,expected)
    tied = SemanticDensityField([[0,0,0]]*2,[np.eye(3)]*2,np.array([1,2]),[1,1],config=cfg)
    assert tied.decode([[0,0,0]],np.array([2]))[0].tolist() == [2]


def test_partition_routes_spatial_support_not_class_and_rejects_unsupported_center():
    field = SemanticDensityField([[0,0,0],[.4,0,0],[8,0,0]], [np.eye(3)*.25]*3,
        np.array([1,2,3]), [1.,100.,1000.])
    points = np.array([[0,0,0],[.4,0,0]])
    base = np.array([1,2]); identity = np.array([8,0])
    assert field.decode(points,base)[0].tolist() == [2,2]
    result,stats = field.decode(points,base,partition_ids=identity)
    assert result.tolist() == [1,2]
    assert stats["kernels_with_supported_partition"] == 2
    # Labels are not locked to identity: within the SAME support, competing
    # evidence can change a semantic category without changing identity.
    assert field.decode(points,base,partition_ids=np.array([8,8]))[0].tolist() == [2,2]
    assert identity.tolist() == [8,0]
    with pytest.raises(ValueError):
        field.decode(points,base,partition_ids=np.array([-1,0]))


def test_soft_support_distribution_matches_joint_kernel_formula():
    points = np.array([[0,0,0],[.1,0,0],[.3,0,0],[.5,0,0]])
    identities = np.array([4,4,0,9]); base = np.array([1,1,1,1])
    means = np.array([[0,0,0],[.5,0,0]])
    covariance = np.array([np.eye(3)*.1,np.eye(3)*.04])
    weights = np.array([1.,1.])
    field = SemanticDensityField(means,covariance,np.array([1,2]),weights)
    expected_scores = np.zeros((len(points),2))
    for i in range(2):
        d = np.sum((points-means[i])**2,axis=1)/covariance[i,0,0]
        spatial = np.exp(-.5*d)*(d<=field.config.support_sigma**2)
        masses = {owner:spatial[identities==owner].sum() for owner in np.unique(identities)}
        assert sum(masses.values()) == pytest.approx(spatial.sum())
        q = np.array([masses[owner]/spatial.sum() for owner in identities])
        expected_scores[:,i] = weights[i]/np.sqrt(np.linalg.det(covariance[i]))*spatial*q
    winning = expected_scores.argmax(axis=1)
    replace = (expected_scores.max(axis=1)-expected_scores[:,0] > .1*expected_scores.sum(axis=1))
    expected = np.where(replace,winning+1,base)
    actual,stats = field.decode(points,base,partition_ids=identities,partition_distribution=True)
    assert np.array_equal(expected,actual) and stats["partition_distribution"]
    with pytest.raises(ValueError):
        field.decode(points,base,partition_distribution=True)


def test_temporal_tempering_is_decode_only_and_counts_are_not_invented():
    table = {"component_ids":np.array([10,11]),"class_ids":np.array([1,2]),
        "weights":np.array([100.,9.]),"spatial_mode_means":np.array([[0,0,0],[9,0,0]]),
        "spatial_mode_covariance_upper":np.tile([1,0,0,1,0,1],(2,1))}
    modes = {"mode_ids":np.array([1,2]),"parent_component_ids":np.array([10,10]),
        "class_ids":np.array([1,1]),"states":np.array([1,1]),"weights":np.array([1.,3.]),
        "observations":np.array([4,9]),"spatial_mode_means":np.array([[-1,0,0],[1,0,0]]),
        "spatial_mode_covariance_upper":np.tile([.1,0,0,.1,0,.1],(2,1))}
    snapshots=[{k:v.copy() for k,v in a.items()} for a in (table,modes)]
    historical=SemanticDensityField.from_archives(table,modes,[10,11])
    tempered=SemanticDensityField.from_archives(table,modes,[10,11],
        config=SemanticDensityConfig(mode_observation_power=.5))
    assert historical.weights.tolist()==[25.,75.,9.]
    assert tempered.weights.tolist()==[12.5,25.,9.]
    assert np.array_equal(tempered.means,historical.means)
    assert np.array_equal(tempered.inverse,historical.inverse)
    for a,snapshot in zip((table,modes),snapshots):
        assert all(np.array_equal(a[k],v) for k,v in snapshot.items())
    for value in (0,-1,1.5,float('nan')):
        modes['observations']=np.array([value,9])
        with pytest.raises(ValueError,match="observations"):
            SemanticDensityField.from_archives(table,modes,[10,11],
                config=SemanticDensityConfig(mode_observation_power=.5))
    with pytest.raises(ValueError):
        SemanticDensityConfig(mode_observation_power=1.1)


def test_compact_kernel_endpoints_and_no_support_tail():
    values=compact_support_kernel(np.array([0.,.5,1.,1.1,9.]))
    assert np.allclose(values,[1.,1/6,0.,0.,0.],atol=1e-15)
    grid=compact_support_kernel(np.linspace(0,1,1000))
    assert np.all(grid>=0) and np.all(np.diff(grid)<=1e-14)
    for bad in ([-.1],[np.nan],[np.inf]):
        with pytest.raises(ValueError): compact_support_kernel(bad)
    with pytest.raises(ValueError): SemanticDensityConfig(kernel_family="unknown")


def test_compact_index_matches_exhaustive_and_keeps_geometry_masses():
    rng=np.random.RandomState(31)
    means=rng.normal(size=(15,3));covariance=np.tile(np.eye(3)*.3,(15,1,1))
    classes=np.arange(15)%3+1;weights=rng.uniform(.1,2,15)
    points=rng.normal(size=(250,3));base=rng.randint(1,4,250)
    config=SemanticDensityConfig(kernel_family="compact_taper")
    compact=SemanticDensityField(means,covariance,classes,weights,config=config)
    control=SemanticDensityField(means,covariance,classes,weights)
    assert np.array_equal(compact.means,control.means)
    assert np.array_equal(compact.inverse,control.inverse)
    assert np.array_equal(compact.weights,control.weights)
    assert np.array_equal(compact.radii,control.radii)
    distance=np.linalg.norm(points[:,None,:]-means[None,:,:],axis=2)/np.sqrt(.3)/config.support_sigma
    kernel=compact_support_kernel(distance)*weights[None,:]
    score=np.stack([kernel[:,classes==c].sum(axis=1) for c in (1,2,3)],axis=1)
    replace=score.max(axis=1)-score[np.arange(250),base-1] > config.posterior_margin*score.sum(axis=1)
    expected=np.where(replace,score.argmax(axis=1)+1,base)
    actual,stats=compact.decode(points,base)
    assert np.array_equal(actual,expected) and stats["kernel_family"]=="compact_taper"
