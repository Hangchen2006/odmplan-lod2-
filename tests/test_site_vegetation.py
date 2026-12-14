import numpy as np
import pytest

from recon.site_vegetation import estimate_crowns


def test_crown_spacing_and_color():
    x,z = np.mgrid[-1:1.1:.25,-1:1.1:.25]
    cloud = np.c_[x.ravel(), (8-x*x-z*z).ravel(), z.ravel()]
    pts = np.vstack([cloud, cloud+[10,1,0], cloud+[22,4,0], cloud+[30,-6,0]])
    rgb = np.tile([40,80,30], (len(pts),1))
    rgb[2*len(cloud):3*len(cloud)] = [80,80,90]
    trees = estimate_crowns(pts, rgb, ground=0)
    assert len(trees)==2
    assert sorted(t.x for t in trees)==[.5,10.5]
    assert all(7<t.height<10 and t.radius>1 for t in trees)


def test_empty_sparse_and_invalid_inputs():
    assert estimate_crowns(np.empty((0,3)),np.empty((0,3)),ground=0)==[]
    assert estimate_crowns([[1,5,3]],[[10,80,10]],ground=0)==[]
    with pytest.raises(ValueError):
        estimate_crowns([[1,5,3]],[],ground=0)
