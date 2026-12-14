from pathlib import Path
import json
import struct

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import box

from tools.v9_trials_report import alignment, match_footprints, outlines, check_tiles


def stations():
    return {str(i): np.array(p,float) for i,p in enumerate([(0,0),(10,0),(10,10),(0,10),(3,5)])}


def test_world_alignment_removes_camera_rotation_and_shift_only():
    source = stations()
    transform = np.array([[0.,-1.],[1.,0.]])
    target = {n:transform@p+[9.,7.] for n,p in source.items()}
    shapes = [box(0,0,4,6),box(10,10,20,12)]
    moved = [affinity.affine_transform(p,[0,-1,1,0,9,7]) for p in shapes]
    result = match_footprints(shapes, moved[::-1], source, target)
    assert result['minimum'] == pytest.approx(1)
    assert result['pairs'] == [[0,1],[1,0]]
    assert result['camera_fit']['rms_m'] < 1e-8
    moved[0] = affinity.translate(moved[0],2)
    assert match_footprints(shapes,moved,source,target)['minimum'] < .95


def test_omitted_building_and_rescaling_cannot_pass():
    c = stations()
    shapes = [box(0,0,4,6),box(10,10,20,12)]
    assert match_footprints(shapes,shapes[:1],c,c)['minimum'] == 0
    matrix, _ = alignment(c,{k:2*v for k,v in c.items()})
    assert np.linalg.det(np.reshape(matrix[:4],(2,2))) == pytest.approx(1)
    with pytest.raises(ValueError):
        alignment(c,{})


def test_ground_loop_does_not_bridge_a_recess_or_count_a_shed():
    ring=[(0,0),(5,0),(5,4),(3,4),(3,2),(2,2),(2,4),(0,4)]
    tris=np.array([[(x,0,z),(u,0,v),(u,5,v)] for (x,z),(u,v) in zip(ring,ring[1:]+ring[:1])])
    result=outlines({'wall':tris,'wall_b1':tris},dict(buildings_detail=[dict(kind='building'),dict(kind='shed')]))
    assert len(result)==1 and result[0].area==18
    with pytest.raises(ValueError):
        outlines({'wall':tris[:-1]},dict(buildings_detail=[dict(kind='building')]))


def test_truncated_tile_and_path_escape_are_rejected(tmp_path):
    root=tmp_path/'3dtiles'
    root.mkdir()
    def write(uri):
        (root/'tileset.json').write_text(json.dumps({'root':{'content':{'uri':uri}}}))
    write('t.b3dm')
    (root/'t.b3dm').write_bytes(struct.pack('<4sII',b'b3dm',1,1234))
    with pytest.raises(ValueError):
        check_tiles(tmp_path)
    write('../another.b3dm')
    with pytest.raises(ValueError):
        check_tiles(tmp_path)


def test_diagnostic_gap_cannot_silently_pass():
    meta = dict(buildings_detail=[dict(kind='building')])
    ring = [(0,0),(4,0),(4,4),(0,4),(0,.05)]
    wall = np.array([[(a,0,b),(c,0,d),(c,4,d)] for (a,b),(c,d) in zip(ring,ring[1:])])
    with pytest.raises(ValueError):
        outlines({'wall':wall},meta)
    gaps = []
    assert outlines({'wall':wall},meta,gaps)[0].area == 16
    assert gaps[0]['length_m']==pytest.approx(.05)
    wall[-1,1,2]=.5
    with pytest.raises(ValueError):
        outlines({'wall':wall},meta,[])
