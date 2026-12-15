import json
from types import SimpleNamespace

import pytest

from recon import sfm


def errors(*values):
    return {str(i): v for i,v in enumerate(values)}


def test_local_drift_triggers_retry_in_capture_order(tmp_path, monkeypatch):
    fixed = [dict(file=str(i), timestamp=f"2026-01-01T12:00:{i:02d}") for i in range(40)]
    drift = errors(*([.25]*37 + [3., 3., 3.]))
    drift = dict(sorted(drift.items(), key=lambda item: int(item[0]) % 3))
    assert not sfm._rtk_review(drift, 40, 40)["reasons"]
    good = errors(*([.25]*40))
    monkeypatch.setattr(sfm.dji, "align_reconstruction_to_gps",
                        lambda model, *args, **kw: dict(errors_m=model.errors))
    initial = SimpleNamespace(num_reg_images=lambda: 40, errors=drift)
    retry = SimpleNamespace(num_reg_images=lambda: 40, errors=good)
    selected, check, _ = sfm._validated_mapping(
        initial, fixed[::-1], lambda *a, **k: retry, tmp_path,
        forced=True, night=False, fix_focal=True, log=None, cancel=None)
    assert selected is retry and check["tag"] == "rtk_retry_auto"
    for value in (2., .25):
        drift["38"] = value
        assert not sfm._rtk_review(drift, 40, 40, fixed=fixed)["reasons"]


@pytest.mark.parametrize('values,reason',[
    ([.2]*219 + [50.]*9,'RMSE'),
    ([.2]*58 + [1.4]*12,'内点'),
    ([.2]*227 + [6.0],'单张'),
    ([.2]*20 + [float('nan')],'不可用'),
    ([.2]*20 + [float('inf')],'不可用'),
])
def test_independent_gates(values,reason):
    row=sfm._rtk_review(errors(*values),len(values),len(values))
    assert any(reason in r for r in row['reasons'])
    json.dumps(row,allow_nan=False)


def test_boundary_and_partial_strip():
    data=errors(*([1.]*18+[5.]*2))
    assert not sfm._rtk_review(data,20,20)['reasons']
    assert sfm._rtk_review(data,23,23)['reasons']
    assert sfm._rtk_review(data,20,26)['reasons']
    assert sfm._rtk_review({},20,20)['reasons']


def test_retry_rejects_lost_cameras_and_selects_valid_alternative(monkeypatch,tmp_path):
    def model(n,tail):
        return SimpleNamespace(num_reg_images=lambda:n,errors=errors(*([.25]*(n-1)+[tail])))
    def fit(candidate,metadata,*,apply_transform,include_errors):
        assert not apply_transform and include_errors
        return dict(errors_m=candidate.errors)
    monkeypatch.setattr(sfm.dji,'align_reconstruction_to_gps',fit)
    good=model(20,.2)
    candidates=iter([model(16,.2),good])
    calls=[]
    def attempt(tag,**opts):
        calls.append((tag,opts))
        return next(candidates)
    selected,check,fit=sfm._validated_mapping(model(20,8),[{}]*20,attempt,tmp_path,
        forced=True,night=False,fix_focal=True,log=None,cancel=None)
    assert selected is good
    assert fit["errors_m"] == good.errors
    assert calls[0][1]==dict(refine_focal=False,force_pair=False,seed=1)
    report=json.loads((tmp_path/'rtk_review.json').read_text(encoding='utf8'))
    assert report['accepted']==check['tag']=='rtk_retry_seed'
    assert report['attempts'][0]['errors_m']['19']==8
    assert report['attempts'][1]['reasons']


@pytest.mark.parametrize('night,total',[(True,4),(False,3)])
def test_unmeasurable_or_all_rejected_stops(monkeypatch,tmp_path,night,total):
    def broken(*args,**kwargs):
        raise ValueError('missing positions')
    monkeypatch.setattr(sfm.dji,'align_reconstruction_to_gps',broken)
    initial=SimpleNamespace(num_reg_images=lambda:21)
    with pytest.raises(RuntimeError,match='稠密重建前停止'):
        sfm._validated_mapping(initial,[{}]*21,lambda *a,**kw:None,tmp_path,
            forced=True,night=night,fix_focal=True,log=None,cancel=None)
    report=json.loads((tmp_path/'rtk_review.json').read_text(encoding='utf8'))
    assert report['accepted'] is None
    assert len(report['attempts'])==total
    assert 'missing positions' in report['attempts'][0]['reasons'][0]


def test_cancel_before_retry(monkeypatch,tmp_path):
    monkeypatch.setattr(sfm.dji,'align_reconstruction_to_gps',lambda *a,**kw:{})
    initial=SimpleNamespace(num_reg_images=lambda:21)
    cancel=SimpleNamespace(is_set=iter([False,True]).__next__)
    with pytest.raises(RuntimeError,match='用户取消'):
        sfm._validated_mapping(initial,[{}]*21,pytest.fail,tmp_path,
            forced=True,night=False,fix_focal=True,log=None,cancel=cancel)


def test_different_heading_only_fixed_images_and_circular_yaw(monkeypatch):
    rows=[dict(file=str(i),rtk_flag=50,gimbal_yaw=yaw)
          for i,yaw in enumerate([179,178,-179,80,81,-90])]
    rows[-1]['rtk_flag']=''
    monkeypatch.setattr(sfm.dji,'choose_initial_pair',lambda names,meta:names)
    pair=dict(image1='0',image2='1')
    assert sfm._alternate_heading_pair([r['file'] for r in rows],rows,pair)==['3','4']
    assert sfm._alternate_heading_pair([],[],pair)=={}


def test_alternate_heading_does_not_replace_original_retries(monkeypatch,tmp_path):
    calls=[]
    model=SimpleNamespace(num_reg_images=lambda:23)
    pair=dict(image1='first',image2='second',id1=6,id2=7)
    monkeypatch.setattr(sfm.dji,'align_reconstruction_to_gps',lambda *a,**kw:{})
    def attempt(tag,**opts):
        calls.append((tag,opts))
    with pytest.raises(RuntimeError,match='稠密重建前停止'):
        sfm._validated_mapping(model,[{}]*21,attempt,tmp_path,forced=True,night=True,
                               fix_focal=True,log=None,cancel=None,other_pair=pair,adaptive=True)
    assert [o['seed'] for _,o in calls]==[1,2,3,4,1,2]
    assert calls[3][1]['pair']==pair
    assert all('pair' not in o for _,o in calls[:3]+calls[4:])
    assert not calls[2][1]['force_pair']
    assert [tag for tag,_ in calls[-2:]]==['rtk_retry_sigma','rtk_retry_sigma_alt']


def test_apply_exact_reviewed_transform_and_measure_actual_centers(monkeypatch):
    import numpy as np
    py = pytest.importorskip('pycolmap')
    from recon import dji
    coords = np.array([[0.,0.,0.],[4.,1.,1.],[8.,7.,2.],[1.,9.,3.],[4.,5.,8.],[5.,0.,2.]])
    target = coords @ np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])*2 + [12.,-1.,8.]
    rows = [dict(file=str(i),lon=x/111320.,lat=y/110540.,abs_alt=z)
            for i,(x,y,z) in enumerate(target)]
    images = {i:SimpleNamespace(name=str(i),has_pose=True,projection_center=lambda i=i:coords[i])
              for i in range(len(coords))}
    images[99]=SimpleNamespace(has_pose=False)
    def transform(sim):
        coords[:] = sim * coords
    model = SimpleNamespace(images=images,transform=transform)
    fit = dji.align_reconstruction_to_gps(model,rows,apply_transform=False,include_errors=True)
    assert fit['scale']==pytest.approx(2.)
    monkeypatch.setattr(py,'estimate_sim3d_robust',lambda *args:pytest.fail('refit'))
    errors_m = dji.apply_reviewed_alignment(model,rows,fit)
    assert len(errors_m)==len(rows)
    assert max(errors_m.values())<1e-6
    assert errors_m==pytest.approx(fit['errors_m'],abs=1e-8)


@pytest.mark.parametrize('tracks,errors_px,passed',[
    (30,[.5,1.2],True),(29,[.5,1.2],False),(90,[],False),
    (90,[float('nan')],False),(90,[-1],False),(90,[1.6]*8,False),
    (90,[.3]*8+[4.,4.],False)])
def test_tight_priors_require_image_support(tracks,errors_px,passed):
    model=SimpleNamespace(images={1:SimpleNamespace(has_pose=True,num_points3D=tracks)},
                          points3D={i:SimpleNamespace(error=e) for i,e in enumerate(errors_px)})
    assert sfm._visual_support(model)['passed'] is passed
