import numpy as np
import pytest

from recon import industrial_roof as roof
from recon.large_roof import _block
from recon.lod_buildings import build_mesh_from_buildings


def hall():
    def rect(x, z, u, v):
        return np.array([[x,z],[u,z],[u,v],[x,v]],float)
    return [_block(rect(0,0,84,120),0,12.5),
            _block(rect(9,25,15,85),12.5,15,'roof_structure'),
            _block(rect(90,20,105,100),0,22)]


def cloud():
    x,z = np.meshgrid(np.arange(-22,84)+.5,np.arange(1,120,2))
    y = np.interp(x,[-24,-12,0,12,24,36,48,60,72,84],
                  [11.5,13,11.5,13,11.5,13,11.5,13,11.5,13])
    return np.c_[x.ravel(),y.ravel(),z.ravel()]


def test_reject_flat_and_single_slope():
    x = cloud()[:,0]
    assert roof.fit_profile(x, np.ones_like(x), -22,84) is None
    assert roof.fit_profile(x, x*.04, -22,84) is None
    assert roof.fit_profile(x, 12-abs(x-20)*.05,-22,84) is None


def test_clipped_valleys_need_cross_roof_evidence():
    x,y,w = cloud().T
    cutoff = 11.75
    args = (120,cutoff+2,-22,84)
    # The nominal height filter removes the low points in each valley.
    high = y>cutoff
    recovered = roof._recover_clipped_profile(x,w,y,*args)
    assert recovered is not None
    knots,levels = recovered
    assert len(knots)==10
    assert min(levels)<cutoff
    for keep in (high, high|(w<30)):
        assert roof._recover_clipped_profile(x[keep],w[keep],y[keep],*args) is None
    assert roof._recover_clipped_profile(x,w,np.full_like(y,11.5),*args) is None


def test_no_retry_on_supported_roof(monkeypatch):
    def unexpected(*_):
        pytest.fail('original profile must take precedence')
    monkeypatch.setattr(roof,'_recover_clipped_profile',unexpected)
    monkeypatch.setattr(roof,'_edge',lambda *args: (1.,24.,['a','b']))
    assert roof.refine(hall(),cloud(),[],None,np.eye(3))[0].span_roof is not None


@pytest.mark.parametrize('opened',[False,True])
def test_repeated_profile_preserves_deck_under_cuts(monkeypatch,opened):
    original = hall()
    monkeypatch.setattr(roof,'_edge',lambda *args: (1.,24.,['first','second']))
    buildings = roof.refine(original,cloud(),[],None,np.eye(3))
    profile = buildings[0].span_roof
    assert profile is not None
    assert profile.knots[0]==-24
    assert original[0].footprint_xz[0,0]==0
    assert buildings[-1] is original[-1]
    assert len(profile.knots)==10
    if opened:
        profile.bands = [(24,26,['a','b']), (38,39,['a','b'])]
    owners = []
    openings = {(0,0):[dict(bounds=[4,2,6,5],kind='window')]} if opened else None
    v,f,_,t = build_mesh_from_buildings(buildings,use_default_envelope=False,
                                         face_owners=owners,wall_openings=openings)
    assert len(owners)==len(f)
    assert (t=='glass').sum()==2*int(opened)
    assert bool(np.any(t=='roof_band')) == opened
    patch = v[f[(np.asarray(owners)<2)&np.isin(t,['roof','roof_band'])]]
    normals = np.cross(patch[:,1]-patch[:,0],patch[:,2]-patch[:,0])
    assert np.all(normals[:,1]>0)
    assert normals[:,1].sum()/2==pytest.approx(107.6*119.6,abs=.01)


def test_can_fit_deck_but_not_expand_without_photos():
    b = hall()
    out = roof.refine(b,cloud(),[],None,np.eye(3))
    assert out[0].span_roof is not None
    np.testing.assert_allclose(out[0].footprint_xz,b[0].footprint_xz)
    assert roof.refine(out,cloud(),[],None,np.eye(3)) is out


def test_two_distinct_registered_views_needed(monkeypatch):
    # Synthetic orthographic projections, including an isolated stripe inside.
    image = np.full((600,900,3),180,np.uint8)
    image[315:]=40
    image[190:195]=35
    monkeypatch.setattr(roof.ortho,'resolve_image_path',lambda *a:'image')
    monkeypatch.setattr(roof.ortho,'_imread_rgb',lambda p:image)
    def project(p,cam):
        return p[:,2]*10, -p[:,0]*20-125, np.ones(len(p)),np.ones(len(p),bool)
    monkeypatch.setattr(roof.ortho,'project_points',project)
    def cam(name,offset):
        return dict(name=name,width=900,height=600,
                    R=[[1,0,0],[0,0,-1],[0,-1,0]],t=[offset,0,0])
    def edge(cams):
        return roof._edge(np.zeros(2),np.eye(2),80,12,20,cams,'.',np.eye(3),None)
    assert edge([cam('a',0)]) is None
    assert edge([cam('a',0),cam('b',0)]) is None
    result = edge([cam('a',0),cam('b',5)])
    assert result[1]==pytest.approx(22,abs=.2)
    image[315:]=180
    assert edge([cam('a',0),cam('b',5)]) is None


def test_sparse_or_disconnected_support_is_not_extrapolated():
    p = cloud()
    mask = (p[:,0]<-6)|(p[:,0]>-2)
    assert roof._support(p[mask,0],p[mask,2],120)==2
    assert roof._support(p[:,0],p[:,2],120)==22



def test_extension_preserves_world_location_and_discards_old_end_wall():
    from recon.industrial_facades import _wall_segments
    old = hall()
    new = hall()
    new[0].footprint_xz[[0,3],0] = -24
    shifts, extra = _wall_segments(old, new)
    assert shifts[0,0]==24
    assert shifts[0,2]==0
    assert (0,3) not in shifts
    assert extra[0,0]==[(0,24)]
    assert extra[0,2]==[(84,108)]
    assert extra[0,3]==[(0,120)]
    for (bi,ei),delta in shifts.items():
        original = old[bi].footprint_xz
        a = new[bi].footprint_xz[ei]
        axis = new[bi].footprint_xz[(ei+1)%4]-a
        axis /= np.linalg.norm(axis)
        np.testing.assert_allclose(original[ei]+5*axis, a+(5+delta)*axis)


def test_industrial_run_exports_profile_without_camera(tmp_path):
    import json
    from types import SimpleNamespace
    from recon.lod_buildings import run_mesh
    from recon.config import Settings

    pts = cloud()
    sfm = SimpleNamespace(up_vector=[0.,0.,1.],cameras=[],image_dir=tmp_path)
    dense = SimpleNamespace(points=pts,colors=np.full(pts.shape,120,np.uint8),cameras=[])
    settings = Settings(image_dir=tmp_path,output_root=tmp_path)
    mesh = run_mesh(sfm,tmp_path,dense,tmp_path,settings,
                    prepared_buildings=hall(),detect_prepared_openings=True)
    assert mesh is not None
    report = json.loads((tmp_path/'mesh_meta.json').read_text(encoding='utf8'))
    assert report['industrial_roof']['depth_m']==84
    assert report['buildings_detail'][0]['roof_style']=='multispan'
    assert len(report['industrial_roof']['profile_m'])>=6

def test_repeated_bands_require_distinct_cameras_and_support():
    from recon.industrial_bands import band_candidates, consensus
    rgb = np.full((20, 240, 3), 150, np.uint8)
    valid = np.ones(rgb.shape[:2], bool)
    for start in [16, 56, 96, 176, 216]:
        rgb[:, start:start+8, 0] += 35
    valid[:, 216:] = False
    strips = list(band_candidates(rgb, valid))
    assert strips == [(2,3), (7,8), (12,13), (22,23)]
    def observations(name, x):
        return [(a,b,np.array([x,0,0]),name) for a,b in strips]
    first = observations('a',0)
    assert not consensus(first + observations('b',0))
    assert not consensus(first + observations('a',5))
    # The last strip is isolated by a double gap. Do not extrapolate.
    assert [row[:2] for row in consensus(first + observations('b',5))] == strips[:3]


def test_repeated_windows_require_a_row_and_exclude_existing():
    from recon.industrial_frames import candidates, consensus
    rgb = np.full((200, 500, 3), 205, np.uint8)
    for x in [40,140,240,340]:
        rgb[40:94, x:x+30] = 60
    rgb[120:168, 410:440] = 60
    valid = np.ones(rgb.shape[:2], bool)
    boxes = candidates(rgb, valid, 10.)
    assert len(boxes) == 5
    def view(name, x):
        return [(b,np.array([x,0,0]),dict(image=name,contrast=c)) for b,_,c in boxes]
    assert not consensus(view('a',0)+view('a',4), [])
    assert not consensus(view('a',0)+view('b',1), [])
    found = consensus(view('a',0)+view('b',4), [dict(bounds=boxes[0][0])])
    assert len(found) == 3
    assert all(len(row['views']) == 2 for row in found)


def test_wall_preserves_aligned_rows_if_earcut_fails(monkeypatch):
    from recon import lod_buildings as lod
    pytest.importorskip('shapely', minversion='2.1')
    monkeypatch.setattr(lod, '_HAS_EARCUT', False)
    rows = [dict(bounds=[x,y,x+2,y+3],kind='window')
            for x in (4,8,12,16) for y in (2,6)]
    v,f,_,t = build_mesh_from_buildings(hall()[:1], use_default_envelope=False,
                                        wall_openings={(0,0):rows})
    assert (t == 'glass').sum() == 16
    walls = v[f[t == 'wall']]
    side = walls[np.all(np.isclose(walls[:,:,2],0),axis=1)]
    normals = np.cross(side[:,1]-side[:,0],side[:,2]-side[:,0])
    assert np.all(normals[:,2] < 0)
    assert -normals[:,2].sum()/2 == pytest.approx(84*12.5-8*6)


def test_pane_color_uses_independent_cameras_on_main_hall():
    from recon.industrial_frames import glass_color
    cameras = [dict(name=str(i),center=[i,0,0]) for i in range(3)]
    views = [dict(image=str(i),pane_rgb=[40+i,50,60]) for i in range(2)]
    views.append(dict(image='2',pane_rgb=[180,190,200]))
    windows = [dict(kind='window',views=views)]*2
    assert glass_color({(1,0):windows},cameras) is None
    assert glass_color({(0,0):windows},cameras[:1]) is None
    result = glass_color({(0,0):windows},cameras)
    assert result['sources']==['0','1']
    assert result['rgb']==[40,50,60]


def test_bad_extension_retries_measured_deck(monkeypatch):
    monkeypatch.setattr(roof, '_edge', lambda *args: (1., 80., ['a','b']))
    buildings = roof.refine(hall(), cloud(), [], None, np.eye(3))
    profile = buildings[0].span_roof
    assert profile is not None
    assert profile.knots[0] == 0
    assert profile.knots[-1] == 84
