"""Factory V4. Rebuild the south screen wall on the V3 coordinate frame."""
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
import shapely as sh

from tools.factory_roof_candidate import BASE, export, read_obj, viewer, materials
from tools.preview_mesh import render

OUT = Path('output/factory_v4')
V3 = Path('output/factory_v3')
SRC, = Path('output').glob('_gui_factory_shutter_20261211_003012/factory/*_20261211_003029/openmvs')
WALLS = json.loads((BASE/'facade_evidence/openings.json').read_text())


def frame(w):
    x,z = w['start_xz']
    t = np.array(w['end_xz']) - [x,z]
    a,b = t/np.linalg.norm(t)
    return np.array([x,w['ground_y'],z]), np.array([[a,0,b],[0,1,0],[-b,0,a]])


def mosaic(local, wall, ids, name):
    origin, axes = frame(wall)
    world = local.reshape(-1,3) @ axes + origin
    world = world[:,[0,2,1]] * [1,-1,1]
    image = np.zeros((*local.shape[:2],3),np.uint8)
    best = np.zeros(local.shape[:2])
    for camera in json.loads((SRC/'dense_cameras.json').read_text()):
        if int(camera['name'][-11:-7]) not in ids or camera['name'][10:12]!='23':
            continue
        d = (world-camera['center'])@np.array(camera['R']).T
        uv = d[:,:2]/d[:,2:]
        f,cx,cy,k = camera['params']
        uv = uv*(1+k*(uv**2).sum(1,keepdims=True))*f+[cx,cy]
        uv = uv.reshape(*local.shape[:2],2).astype('f')
        raw = cv2.imdecode(np.fromfile(Path('三维建模/工厂图')/camera['name'],np.uint8),1)
        pic = cv2.remap(raw,uv,None,cv2.INTER_LINEAR)
        score = np.minimum(cx-abs(uv[:,:,0]-cx),cy-abs(uv[:,:,1]-cy))
        mask = score > best
        image[mask] = pic[mask]
        best[mask] = score[mask]
    cv2.imwrite(str(OUT/name),image)
    return image


def evidence():
    OUT.mkdir(exist_ok=True)
    y,x = np.mgrid[0:504,0:1602]/18
    image = mosaic(np.stack([x,26-y,np.full_like(x,13.8)],2),WALLS[2],
                   [105,125,144],'south.jpg')
    for col in range(0,89,5):
        cv2.putText(image,str(col),(18*col,456),0,.65,(0,255,255),2)
    cv2.imwrite(str(OUT/'scale.jpg'),cv2.resize(image,(1246,392)))
    y,x = np.mgrid[0:320,0:1440]/8
    mosaic(np.stack([y-75,np.zeros_like(x),168-x],2),WALLS[0],
           list(range(1,50)),'north.jpg')
    y,x = np.mgrid[0:480,0:800]/32
    mosaic(np.stack([91-x, np.full_like(x,.55),-y],2),WALLS[0],[59,64,70],'entry.jpg')
    y,x = np.mgrid[0:200,0:400]/40
    crops = [mosaic(np.stack([88-x,4-y,np.full_like(x,-2.32)],2),WALLS[0],
                    [k],f'd{k}.jpg') for k in (59,64,70)]
    cv2.imwrite(str(OUT/'doors.jpg'),np.vstack(crops))
    p = np.load(SRC/'dense.npz')['points']
    origin,axes = frame(WALLS[2])
    u,h,d = ((p-origin)@axes.T).T
    for k in range(15,21):
        mask=(d>=k)&(d<k+1)&(u>39)&(u<56)&(h>4)&(h<4.9)
        print(k,mask.sum(),np.percentile(u[mask],[2,98]),np.median(h[mask]))



COLORS = dict(curtain=[54,78,89], aluminium=[186,196,200], blades=[213,216,214],
              canopy=[144,166,173], roof_band=[181,184,161], asphalt=[127,128,129],
              apron=[167,161,154], curb=[206,204,198], marking=[212,178,103])


def emit(groups, transform, material, corners, outward):
    origin, axes = transform
    a = np.array(corners, float)
    if np.cross(a[1]-a[0],a[2]-a[0]) @ outward < 0:
        a = a[::-1]
    v = a @ axes + origin
    groups.setdefault(material,[]).append(v[:3])
    if len(v)==4:
        groups[material].append(v[[0,2,3]])


def facade(groups):
    ref = frame(WALLS[2])
    origin,axes = ref
    old = np.array(groups['wall_b4'])
    local = (old-origin)@axes.T
    front = local[:,:,2].min(1)>14.99
    assert front.sum()==2
    groups['wall_b4'] = list(old[~front])
    height = local[:,:,1].max()

    def panel(key,x,y,r,t,z):
        emit(groups,ref,key,[(x,y,z),(r,y,z),(r,t,z),(x,t,z)],(0,0,1))

    def slab(key,x,y,r,t,z,d,back=False):
        panel(key,x,y,r,t,d)
        if back:
            emit(groups,ref,key,[(x,y,z),(r,y,z),(r,t,z),(x,t,z)],(0,0,-1))
        for k,sign in [(x,-1),(r,1)]:
            emit(groups,ref,key,[(k,y,z),(k,t,z),(k,t,d),(k,y,d)],(sign,0,0))
        for k,sign in [(y,-1),(t,1)]:
            emit(groups,ref,key,[(x,k,z),(r,k,z),(r,k,d),(x,k,d)],(0,sign,0))

    # Recessed glazing and solid cores. Fins and transoms are individual solids.
    for left,right,top,cols in [(0,3.3,height,3),(11.8,18,19.4,5),(18,77.2,22.2,49)]:
        panel('curtain',left,0,right,top,13.55)
        for x in np.linspace(left,right,cols+1)[1:-1]:
            slab('aluminium',x-.035,0,x+.035,top,13.55,13.67)
        for h in [3.65,6.1,9.4,12.8,16.7,19.3,20.65]:
            if h+.04<top:
                slab('aluminium',left,h-.04,right,h+.04,13.67,13.73)
    for x,r,b,t in [(3.3,11.8,0,height),(11.8,18,19.4,height),(77.2,89,0,height),
                    (18,77.2,22.2,height)]:
        slab('wall_b4',x,b,r,t,13.55,15)
    emit(groups,ref,'wall_b4',[(0,0,13.55),(0,height,13.55),(0,height,15),(0,0,15)],(1,0,0))
    emit(groups,ref,'wall_b4',[(0,height,13.55),(3.3,height,13.55),(3.3,height,15),(0,height,15)],(0,-1,0))
    for x in np.linspace(12,17.85,20):
        slab('aluminium',x-.045,0,x+.045,19.4,13.75,14.12,True)
    for h in [3.7,7.35,11.2,15.25]:
        slab('blades',11.8,h-.42,18,h+.42,13.56,14.18)

    # Outer frame and sloping louvres, set forward of the glazing.
    for x,b,r,t in [(18,3.9,72.5,5),(18,15.8,72.5,16.9),
                    (18,5,19,15.8),(70.1,5,72.5,15.8)]:
        slab('trim',x,b,r,t,13.74,14.62,True)
    for x in np.linspace(19,70.1,19)[1:-1]:
        slab('aluminium',x-.045,5,x+.045,15.8,13.74,14.16,True)
    for h in np.linspace(5.17,15.72,37):
        emit(groups,ref,'blades',[(19,h,14.16),(70.1,h,14.16),
             (70.1,h-.105,14.49),(19,h-.105,14.49)],(0,1,0))
        panel('blades',19,h-.165,70.1,h-.105,14.49)

    def ceiling(z):
        return 4.68-.055*(z-13.55)
    def pane(key,x,r,z,d,lift):
        emit(groups,ref,key,[(x,ceiling(z)+lift,z),(r,ceiling(z)+lift,z),
             (r,ceiling(d)+lift,d),(x,ceiling(d)+lift,d)],(0,1,0))
    pane('canopy',43,52,14.62,20.25,0)
    for x in np.linspace(43,52,6):
        pane('trim',x-.05,x+.05,14.62,20.25,.04)
    for z in np.linspace(14.68,20.2,5):
        pane('trim',43,52,z-.05,z+.05,.055)
    slab('aluminium',43,4.1,52,4.31,20.1,20.25,True)
    for x in [43.18,51.82]:
        slab('aluminium',x-.09,-.04,x+.09,4.12,19.98,20.16,True)


def bands(groups):
    im = cv2.imread('output/factory_audit/roof.jpg').astype(float)
    values = np.median(im[230:1190,:,2]-im[230:1190,:,0],axis=0)
    runs = np.where(np.diff(np.r_[0,values>-8,0]))[0].reshape(-1,2)
    spans = [(175-j/8,175-i/8) for i,j in runs if 3<j-i<24 and 160<i<1390]
    assert len(spans)==20
    ref = frame(WALLS[0])
    origin,axes = ref
    faces = (np.array(groups.pop('roof'))-origin)@axes.T
    # Each V2 slope panel was exported as a pair of triangles.
    expected = 0
    for pair in faces.reshape(-1,6,3):
        x,y,z = pair.T
        left,right = x.min(),x.max()
        low,high = z.min(),z.max()
        expected += (right-left)*(high-low)
        levels = [y[x.argmin()],y[x.argmax()]]
        cuts = sorted([low,high]+[v for span in spans for v in span if low+.001<v<high-.001])
        for a,b in zip(cuts,cuts[1:]):
            key = 'roof_band' if any(l<(a+b)/2<r for l,r in spans) else 'roof'
            emit(groups,ref,key,[(left,levels[0],a),(right,levels[1],a),
                 (right,levels[1],b),(left,levels[0],b)],(0,1,0))
    return spans,expected


def terrain(groups):
    ref = frame(WALLS[0])
    origin,axes = ref
    ground = -.258025
    old = (np.array(groups.pop('pavement'))-origin)@axes.T
    base = sh.union_all([sh.Polygon(f[:,[0,2]]) for f in old])
    patch = sh.box(76,-13,89.5,-2.32)
    assert base.covers(patch)

    def horizontal(key,shape,height):
        for tri in sh.constrained_delaunay_triangles(shape).geoms:
            if tri.area>1e-7:
                emit(groups,ref,key,[(x,height,z) for x,z in list(tri.exterior.coords)[:3]],(0,1,0))

    horizontal('pavement',base.difference(patch),ground)
    # Tie the new patch into V3 at its perimeter, interpolating under the parked vehicle.
    xcuts = [76,79,80.375,85.085,86.5,87,89.5]
    profile = [(-13,ground),(-11,.55),(-8,.58),(-4.8,.71),(-2.32,1.158)]
    for (z,h),(d,t) in zip(profile,profile[1:]):
        for x,r in zip(xcuts,xcuts[1:]):
            def y(u,value):
                if u in (76,89.5):
                    return ground
                if u==87 and d==-2.32 and value==t:
                    return ground
                return min(.61,value) if u in (79,86.5) else value
            key = 'apron' if x==80.375 and d>-8 else 'asphalt'
            emit(groups,ref,key,[(x,y(x,h),z),(r,y(r,h),z),(r,y(r,t),d),(x,y(x,t),d)],(0,1,0))
    # Northern road only where orthophotos show pavement. Avoid duplicating V3 surfaces.
    lane = sh.box(-62,-2.32,-47.2,155.55)
    horizontal('asphalt',lane,ground)
    for z in np.arange(32,152,6):
        horizontal('marking',sh.box(-56.4,z,-56.26,z+2.6),ground+.012)
    sides = sh.union_all([sh.box(-47.2,-10,18,-2.32),sh.box(-47.2,155.55,18,164)])
    horizontal('pavement',sides.difference(base),ground)

def draw(groups,palette):
    origin,axes = frame(WALLS[2])
    for mode in ['south','overview','site','detail']:
        points,colors = [],[]
        for key,faces in groups.items():
            if mode!='site' and key in ('grass','asphalt','marking','pavement','apron'):
                continue
            v = (faces-origin)@axes.T
            if mode in ('south','detail'):
                v = v[(v[:,:,2].mean(1)>12)&(v[:,:,0].mean(1)>-1)&(v[:,:,0].mean(1)<90)]
            if mode=='south':
                v[:,:,2] = (v[:,:,2]-14)*.16
            normal = np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
            normal /= np.linalg.norm(normal,axis=1)[:,None]
            brightness = .77+.36*(normal @ [.4,.68,.61])
            points.extend(v.reshape(-1,3))
            colors.extend(np.repeat(brightness[:,None]*palette[key],3,axis=0))
        if mode=='south':
            frame_from = [[0,0,0],[89,25,0]]
            az,el,size,fov = 90,0,1800,6
        elif mode=='detail':
            frame_from = [[0,0,13],[89,25,21]]
            az,el,size,fov = 74,13,1800,18
        else:
            frame_from = [[-49,-1,-151],[131,27,30]] if mode=='overview' else points
            az,el,size,fov = 61,34,1700,25
        im = render(points,np.arange(len(points)).reshape(-1,3),np.clip(colors,0,255),
                    az=az,el=el,size=size,fov=fov,frame_from=frame_from,bg=(23,31,40))
        yy,xx = np.where(np.any(im!=[40,31,23],axis=2))
        im = im[max(0,yy.min()-32):yy.max()+33,max(0,xx.min()-32):xx.max()+33]
        cv2.imwrite(str(OUT/(mode+'.png')),im)
        cv2.imwrite(str(OUT/(mode+'.jpg')),cv2.resize(im,(950,round(len(im)*950/im.shape[1])),interpolation=cv2.INTER_AREA))


def build():
    OUT.mkdir(exist_ok=True)
    old = read_obj(V3/'model_detailed.obj')
    groups = {k:list(v) for k,v in old.items()}
    facade(groups)
    spans,expected = bands(groups)
    terrain(groups)
    result = export({k:np.array(v) for k,v in groups.items()},OUT)
    palette = materials()
    with (OUT/'model_detailed.mtl').open('a') as f:
        for key,rgb in COLORS.items():
            if key in result:
                palette[key] = np.array(rgb)
                kd = ' '.join(f'{c/255:.5f}' for c in rgb)
                f.write(f'\nnewmtl {key}\nKd {kd}\nKs 0.05 0.05 0.05\nNs 10\nillum 2\n')
    for key in ('glass','glass_b4','door','trim','wall','reveal','roof_b4'):
        if key!='trim':
            np.testing.assert_array_equal(old[key],result[key])
        else:
            np.testing.assert_array_equal(old[key],result[key][:len(old[key])])
    roof = np.vstack([result[k] for k in ['roof','roof_band']])
    polys = [sh.Polygon(v[:,[0,2]]) for v in roof]
    assert abs(sh.union_all(polys).area-expected)<.01
    assert abs(sum(p.area for p in polys)-expected)<.01
    origin, axes = frame(WALLS[0])
    lip = ((result['apron']-origin)@axes.T).reshape(-1,3)
    sill = ((result['reveal']-origin)@axes.T).reshape(-1,3)
    for x in [80.375,85.085]:
        corner = [x,1.158,-2.32]
        for points in [lip,sill]:
            assert np.linalg.norm(points-corner,axis=1).min()<.00001
    viewer(result,OUT,palette=palette)
    with np.load(OUT/'viewer_data.npz') as data:
        np.testing.assert_allclose(data['mesh_vertices'][data['mesh_triangles']],np.vstack(list(result.values())),atol=1e-5)
        assert np.isfinite(data['mesh_normals']).all()
    report = json.loads((OUT/'report.json').read_text())
    report['source']=str(V3)
    report['mesh'].update(backend='Factory V4',texture_backend='mixed_colors')
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    summary = dict(roof_bands=spans, canopy_width=9,canopy_depth=5.63,louvres=37,
                   threshold_join_checked=True,roof_area_checked=True,
                   windows_preserved=88,triangles=sum(map(len,result.values())))
    (OUT/'checks.json').write_text(json.dumps(summary,indent=2))
    print(summary['triangles'])
    draw(result,palette)


if __name__=='__main__':
    evidence()
    build()
