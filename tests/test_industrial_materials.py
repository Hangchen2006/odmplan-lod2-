"""Industrial finish selection must never move geometry or alter default materials."""
import numpy as np
from PIL import Image

from recon.industrial_materials import Finishes, consensus, dominant, regions
from recon.lod_detail import write_grouped_obj


def test_vegetation_highlights_and_dark_holes_are_not_finishes():
    bad = np.repeat([[40,100,30], [255,255,255], [0,0,0]], 12, axis=0)
    assert dominant(bad) is None
    metal = np.repeat([[128,140,150]], 70, axis=0)
    np.testing.assert_array_equal(dominant(np.vstack([metal, bad])), metal[0])


def test_one_vote_per_station_and_no_averaging_conflicting_paint():
    a, b = [120,130,140], [210,220,220]
    centers = {str(i):np.array([i,0.,0.]) for i in range(7)}
    assert not consensus({"0":[a]*20, "1":[a]}, centers)
    assert not consensus({"0":[a]*20, "4":[b]}, centers)
    result = consensus({"0":[a]*20, "4":[b], "6":[a]}, centers)
    assert result["rgb"] == a and set(result["sources"]) == {"0","6"}


def test_sample_inboard_of_lip_and_away_from_access_road():
    im = np.full((180,200,3), 200, np.uint8)
    im[75:95,20:120] = [81,91,113]
    _, area = next(regions(im, "canopy", [20,97,120,103]))
    assert dominant(area).tolist() == [81,91,113]
    im[60:100,35:105] = [43,58,60]
    _, area = next(regions(im, "door", [20,60,120,140]))
    assert dominant(area).tolist() == [43,58,60]
    assert not list(regions(im, "door", [-4,60,120,140]))


def test_missing_frame_preserves_prior_vote_and_distinct_glazing(tmp_path):
    cameras = [dict(name=str(i),center=[i*4.,0,0]) for i in range(3)]
    finish = Finishes(cameras)
    views = [dict(tile=str(i),image=str(i),box_px=[10,10,48,80]) for i in range(3)]
    openings = {(1,0):[dict(kind="window", views=views)]}
    palette = dict(wall=np.array([200,200,200]),glass=np.array([55,65,75]),
                   glass_b1=np.array([55,65,75]))
    report = {}
    im = Image.new("RGB",(64,96),(40,50,60))
    im.save(tmp_path/"0.jpg")
    assert finish.apply(palette, report, openings, tmp_path) == 0
    im.save(tmp_path/"2.jpg")
    assert finish.apply(palette, report, openings, tmp_path) == 1
    assert report["glass_b1"]["method"] == "rectified_component"
    assert palette["glass"].tolist() == [55,65,75]
    assert max(abs(palette["glass_b1"].astype(float)-[40,50,60])) <= 2


def test_wall_reveal_matches_native_surface_and_weak_modes_are_retained(tmp_path):
    cams = [dict(name=str(i),center=[i*3,0,0]) for i in range(2)]
    finish = Finishes(cams)
    for i,c in enumerate(cams):
        finish.observe(("wall",0),c,np.full((50,3),145))
        finish.observe(("roof",0),c,np.full((50,3),110+i*70))
    palette = {k:np.full(3,120) for k in ("wall","reveal","roof")}
    assert finish.apply(palette, {}, {}, tmp_path) == 1
    np.testing.assert_equal(palette["wall"],palette["reveal"])
    assert palette["roof"].tolist() == [120]*3


def test_finish_profiles_are_opt_in_without_atlas_or_geometry_changes(tmp_path):
    v=np.eye(3)
    f=np.array([[0,1,2]])
    a,ma=write_grouped_obj(tmp_path/"base.obj",v,f,["glass"])
    b,mb=write_grouped_obj(tmp_path/"factory.obj",v,f,["glass"],industrial=True)
    assert a.read_bytes().splitlines()[2:] == b.read_bytes().splitlines()[2:]
    assert "Ks 0.55 0.62 0.70" in ma.read_text()
    assert "Ns 72" in mb.read_text() and "map_Kd" not in mb.read_text()


def test_shadow_modes_only_merge_on_large_coherent_wall_sample():
    centers = {str(i):np.array([3*i,0,0]) for i in range(8)}
    votes = {name:[[92,108,122] if int(name)<4 else [132,148,162]] for name in centers}
    assert consensus(votes,centers) is None
    assert consensus(votes,centers,shaded_wall=True)["rgb"] == [112,128,142]
    votes["4"] = [[172,125,90]]
    assert consensus(votes,centers,shaded_wall=True) is None


def test_close_native_roof_preserves_supported_color_not_standard_fallback(tmp_path):
    cams = [dict(name=str(i),center=[i*3,0,0]) for i in range(2)]
    finish = Finishes(cams)
    for c in cams:
        finish.observe(("roof",0),c,np.full((40,3),151))
    for source,expected in [("photos",153),("standard",151)]:
        palette = {"roof":np.full(3,153)}
        report = {"roof":dict(source=source, rgb=[153]*3, sources=["0","1"])}
        finish.apply(palette,report,{},tmp_path)
        assert palette["roof"].tolist() == [expected]*3
