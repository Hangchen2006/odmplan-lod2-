"""Survey-specific V5 evidence and site model. Run python -m tools.factory_v5."""
import json
from pathlib import Path
from dataclasses import asdict
from recon.site_vegetation import estimate_crowns
import numpy as np
import cv2
import shapely as sh
from tools.factory_v4 import SRC, WALLS, frame, emit, export, viewer, read_obj, render

OUT = Path('output/factory_v5')
OLD = Path('output/factory_v4')
REF = frame(WALLS[0])
GROUND = -.258025


def survey():
    OUT.mkdir(exist_ok=True)
    origin, axes = REF
    s,w = np.mgrid[-65:191, -30:201]
    q = np.stack([s,np.full_like(s,0),w],2).reshape(-1,3)@axes+origin
    q = q[:,[0,2,1]]*[1,-1,1]
    best = np.full(s.shape,1e6)
    maps = []
    names = []
    owner = np.full(s.shape,-1,np.int32)
    for c in json.loads((SRC/'dense_cameras.json').read_text()):
        d = (q-c['center'])@np.array(c['R']).T
        uv = d[:,:2]/np.maximum(1,d[:,2:])
        f,cx,cy,k = c['params']
        uv = uv*(1+k*(uv**2).sum(1,keepdims=True))*f+[cx,cy]
        uv = uv.reshape(*s.shape,2)
        score = np.linalg.norm(q-c['center'],axis=1).reshape(s.shape)
        valid = (abs(uv[:,:,0]-cx)<cx-42)&(abs(uv[:,:,1]-cy)<cy-42)&(score<best)
        owner[valid]=len(names)
        best[valid]=score[valid]
        maps.append(uv.astype('f'))
        names.append(c['name'])
    out = np.zeros((2040,1840,3),np.uint8)
    yy,xx=np.mgrid[:2040,:1840].astype('f')/8
    idx=cv2.remap(owner,xx,yy,cv2.INTER_NEAREST)
    for i in np.unique(idx):
        if i<0: continue
        y,x=np.where(idx==i)
        p=np.s_[min(y):max(y)+1,min(x):max(x)+1]
        raw=cv2.imdecode(np.fromfile(Path('三维建模/工厂图')/names[i],np.uint8),1)
        coords=cv2.remap(maps[i],xx[p],yy[p],cv2.INTER_LINEAR)
        image=cv2.remap(raw,coords,None,cv2.INTER_LINEAR)
        out[p][idx[p]==i]=image[idx[p]==i]
    out=out[:,::-1].copy()
    cv2.imwrite(str(OUT/'survey.jpg'),out)
    for i in range(-60,190,10):
        for j in range(-20,200,10):
            x,y=(200-j)*8,(65+i)*8
            cv2.drawMarker(out,(x,y),(0,240,255),0,6)
            if i%20==0 and j%20==0:
                cv2.putText(out,f'{i},{j}',(x+2,y-3),0,.47,(0,240,255),1)
    cv2.imwrite(str(OUT/'grid.jpg'),cv2.resize(out,(1104,1224),interpolation=cv2.INTER_AREA))



def local(faces):
    return (np.asarray(faces)-REF[0])@REF[1].T


def flat(g,key,shape,h):
    for tri in sh.constrained_delaunay_triangles(shape).geoms:
        if tri.area>1e-7:
            emit(g,REF,key,[(s,h,w) for s,w in list(tri.exterior.coords)[:3]],(0,1,0))


def window(g):
    # Cut one double-checked opening. Reuse the actual V3 jamb and frame profiles.
    faces = np.asarray(g['wall'])
    v = local(faces)
    front = np.max(abs(v[:,:,2]+2.32),axis=1)<1e-5
    strip = sh.union_all([sh.Polygon(t[:,:2]) for t in v[front]])
    hole = sh.box(-15.32,2.72,-13.68,5.66)
    assert strip.covers(hole)
    g['wall'] = list(faces[~front])
    for tri in sh.constrained_delaunay_triangles(strip-hole).geoms:
        emit(g,REF,'wall',[(x,h,-2.32) for x,h in list(tri.exterior.coords)[:3]],(0,0,-1))
    for key,count in [('trim',70),('glass',2),('reveal',8)]:
        t = local(g[key])
        mask = (abs(t[:,:,0]-29.4).max(1)<1)&(t[:,:,1].max(1)<5.7)&(t[:,:,2].max(1)<0)
        assert mask.sum()==count
        g[key].extend((t[mask]-[43.9,0,0])@REF[1]+REF[0])


def valleys(g):
    profile = json.loads(Path('output/factory_roof_v2/checks.json').read_text())['profile']
    x,h = np.asarray(profile).T
    im = cv2.imread('output/factory_audit/roof.jpg',0)
    observed = []
    for i in (2,4,6):
        row = round((x[i]+70)*8)
        levels = np.median(im[row-20:row+21,220:1360],axis=1)
        assert levels.min()<np.median(levels)*.55
        observed.append(float((row-20+levels.argmin())/8-70))
        # Fold the flashing to the actual two slopes, stopping at the inner parapet.
        for u,v in [(x[i]-.19,x[i]),(x[i],x[i]+.19)]:
            pts = [(s,np.interp(s,x,h)+.025,w) for s,w in
                   [(u,-2.12),(u,155.35),(v,155.35),(v,-2.12)]]
            emit(g,REF,'valley',pts,(0,1,0))
    return observed


def site(g):
    # Manual outlines in metres on the ground-plane mosaic.
    box = sh.box
    green = sh.union_all([
        box(87.4,1,105,33.4),box(87.4,126,105,132),box(87.4,134,106,158),
        box(124,-19,137,69),box(124,89,137,180),box(-57,178,133,190),
        box(-43,-22,120,-17.4),
        *[box(l,155.7,r,161) for l,r in [(-44,-28),(-24,-7),(-5,6),(12,27),
                                          (29,40),(46,62),(65,73),(75,85)]],
        *[box(l,-6.2,r,-2.45) for l,r in [(-44,-31),(-23,-14),(-5,4),
                                           (14,19),(27,39),(48,63),(72,75)]]])
    green = green.buffer(-.85).buffer(.85,quad_segs=2)
    patch = box(76,-13,89.5,-2.32)
    # Retain V4's sloping door approach, replace only the old flat pavement.
    old = np.array(g['asphalt'])
    g['asphalt'] = list(old[local(old)[:,:,0].min(1)>75])
    for key in ('pavement','grass','marking'):
        del g[key]
    domain = box(-62,-22,137,190)
    roads = sh.union_all([box(-62,-17.4,-47.2,178),box(-48,-17.4,120,-6.2),
                          box(-49,161,107,178),box(106,-17.4,124,177),
                          box(120,69,137,89)])
    flat(g,'asphalt',roads-green-patch,GROUND)
    flat(g,'pavement',domain-roads-green-patch,GROUND)
    flat(g,'grass',green,GROUND)
    flat(g,'curb',green.boundary.buffer(.10,quad_segs=2),GROUND+.018)
    # Twenty painted bays, total span measured from the two outer lines.
    lines = [sh.LineString([(109.5,z),(114.62,z)]) for z in np.linspace(-1.25,52.25,21)]
    lines.extend(sh.LineString([(x,-1.25),(x,52.25)]) for x in (109.5,114.62))
    flat(g,'parking',sh.union_all(lines).buffer(.064,cap_style='flat'),GROUND+.02)
    hatch = box(112.25,72,118.75,80.75)
    yellow = [hatch.boundary,sh.LineString([(112.25,72),(118.75,80.75)]),
              sh.LineString([(112.25,80.75),(118.75,72)]),
              sh.LineString([(115.5,72),(115.5,80.75)]),
              sh.LineString([(112.25,76.375),(118.75,76.375)])]
    for x in (115.1,-56.3):
        for z in np.arange(0,155,6):
            if x<0 or not 68<z<83:
                yellow.append(sh.LineString([(x,z),(x,z+2.55)]))
    for u in np.arange(-42,109,6):
        if not 73<u<90:
            yellow.append(sh.LineString([(u,-8.9),(u+2.5,-8.9)]))
    flat(g,'marking',sh.union_all(yellow).buffer(.07,cap_style='flat'),GROUND+.022)
    return green


def trees(g,green):
    cloud = np.load(SRC/'dense.npz')
    points = local(cloud['points'])
    keep = sh.contains_xy(green,points[:,0],points[:,2])
    crowns = estimate_crowns(points[keep],cloud['colors'][keep],ground=GROUND,spacing=5.5)
    rng = np.random.default_rng(51)
    buildings = sh.union_all([sh.box(-47.2,-2.32,87,155.55),sh.box(90,35,105,124)])
    retained = []
    for i,c in enumerate(crowns):
        x,z = c.x,c.z
        center = sh.Point(x,z)
        r = min(c.radius,buildings.distance(center)*.88)
        if r<1 or not green.contains(center):
            continue
        retained.append(dict(asdict(c),radius=float(r)))
        h = c.height
        def ring(y,radius,n,angle=0):
            a = np.arange(n)*2*np.pi/n+angle
            return np.c_[x+radius*np.cos(a),np.full(n,GROUND+y),z+radius*np.sin(a)]
        def join(lower,upper,key):
            for j in range(len(lower)):
                a,b = lower[j-1],lower[j]
                u,v = upper[j-1],upper[j]
                normal = (a+b)/2-[x,0,z]
                normal[1] = 0
                emit(g,REF,key,[a,b,v,u],normal)
        join(ring(0,.16,5),ring(h*.54,.105,5),'bark')
        angle = rng.uniform(0,6.28)
        keys = ['leaves','leaves_light','leaves_dark']
        key = keys[i%3]
        rings = [ring(h*y,r*f*rng.uniform(.84,1.09,7),7,angle+.16*k)
                 for k,(y,f) in enumerate([(.31,.48),(.56,1),(.79,.87),(.94,.45)])]
        for a,b in zip(rings,rings[1:]):
            join(a,b,key)
        for j in range(7):
            emit(g,REF,key,[rings[-1][j-1],rings[-1][j],(x,GROUND+h,z)],(0,1,0))
            emit(g,REF,key,[rings[0][j-1],rings[0][j],(x,GROUND+.25*h,z)],(0,-1,0))
    return retained

def palette_for_site():
    palette = {}
    for line in (OLD/'model_detailed.mtl').read_text().splitlines():
        if line.startswith('newmtl '):
            key=line.split()[1]
        if line.startswith('Kd '):
            palette[key]=np.array(line.split()[1:],float)*255
    image = cv2.imread('output/factory_v3/evidence/east44.jpg')
    def median(im):
        return np.median(im.reshape(-1,3),axis=0)[::-1]
    palette.update(wall=median(image[30:72,270:870]),glass=median(image[116:163,286:311]),
                   roof=median(cv2.imread('output/factory_audit/roof.jpg')[350:1090,250:570]),
                   asphalt=median(cv2.imread(str(OUT/'survey.jpg'))[1470:1510,1240:1570]),
                   leaves=[74,119,70],leaves_light=[105,141,72],leaves_dark=[49,93,65],
                   grass=[107,141,84],valley=[65,78,85],curb=[208,207,193],parking=[252,250,240],
                   bark=[106,83,65],pavement=[185,183,174])
    return {k:np.asarray(v) for k,v in palette.items()}


def save_materials(g,palette):
    with (OUT/'model_detailed.mtl').open('w') as f:
        for k in g:
            kd=' '.join(f'{v/255:.5f}' for v in palette[k])
            spec,shine = (.04,8)
            if k in ('glass','glass_b4','canopy','curtain'):
                spec,shine = .42,110
            if k.startswith('roof') or k in ('wall','aluminium','valley','blades'):
                spec,shine = .17,42
            f.write(f'newmtl {k}\nKd {kd}\nKs {spec} {spec} {spec}\nNs {shine}\nillum 2\nd 1\n\n')


def views(groups,palette):
    for name,az,el in [('site',59,42),('plan',90,89.99),('entry',72,31)]:
        pts,colors=[],[]
        for k,faces in groups.items():
            t=local(faces)
            v=t[:,:,[2,1,0]]*[-1,1,1]
            normal=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
            normal/=np.linalg.norm(normal,axis=1)[:,None]
            shade=.72+.41*(normal@np.array([.48,.76,.43]))
            pts.extend(v.reshape(-1,3))
            colors.extend(np.repeat(palette[k]*shade[:,None],3,axis=0))
        frame = [[-190,0,-62],[22,24,137]]
        if name=='entry':
            frame=[[-122,0,84],[-30,25,128]]
        img=render(pts,np.arange(len(pts)).reshape(-1,3),np.clip(colors,0,255),
                   az=az,el=el,size=2800 if name=="plan" else 2000,fov=8 if name=='plan' else 22,
                   frame_from=frame,perspective_depth=True,bg=(26,34,43))
        y,x=np.where(np.any(img!=[43,34,26],axis=2))
        img=img[max(0,y.min()-30):y.max()+31,max(0,x.min()-30):x.max()+31]
        cv2.imwrite(str(OUT/(name+'.png')),img)
        cv2.imwrite(str(OUT/(name+'.jpg')),cv2.resize(img,(960,round(len(img)*960/img.shape[1])),interpolation=cv2.INTER_AREA))


def build():
    old=read_obj(OLD/'model_detailed.obj')
    g={k:list(v) for k,v in old.items()}
    # V4's front panels have top caps coplanar with the continuous neighbour roof.
    top = old['roof_b4'][:,:,1].mean()
    caps = np.max(abs(old['wall_b4'][:,:,1]-top),axis=1)<1e-5
    assert caps.sum()==10
    g['wall_b4']=list(old['wall_b4'][~caps])
    window(g)
    seams=valleys(g)
    crowns=trees(g,site(g))
    palette=palette_for_site()
    res=export({k:np.asarray(v) for k,v in g.items()},OUT)
    save_materials(res,palette)
    for k in ('apron','door','roof','roof_band','glass','glass_b4','curtain','canopy'):
        np.testing.assert_array_equal(res[k][:len(old[k])],old[k])
    def surface(key):
        return sh.union_all([sh.Polygon(t[:,[0,2]]) for t in local(res[key])])
    ground=[surface(k) for k in ('asphalt','pavement','apron','grass')]
    assert abs(sh.union_all(ground).area-199*212)<.01
    assert abs(sum(a.area for a in ground)-199*212)<.01
    assert surface('parking').difference(ground[0]).area<.001
    viewer(res,OUT,palette=palette)
    with np.load(OUT/'viewer_data.npz') as data:
        np.testing.assert_allclose(data['mesh_vertices'][data['mesh_triangles']],np.vstack(list(res.values())),atol=1e-5)
        assert np.isfinite(data['mesh_normals']).all()
    report=json.loads((OUT/'report.json').read_text())
    report.update(source=str(OLD))
    report['mesh'].update(backend='Factory V5',texture_backend='mixed_colors')
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    stats=dict(triangles=sum(map(len,res.values())),crowns=len(crowns),
               windows=(len(res['glass'])+len(res['glass_b4']))//2,
               parking=20,roof_seams=seams,ground_area_m2=sh.union_all(ground).area)
    print(stats,flush=True)
    (OUT/'checks.json').write_text(json.dumps(stats,indent=2))
    (OUT/'crowns.json').write_text(json.dumps(crowns,indent=2))
    views(res,palette)


if __name__=='__main__':
    survey()
    build()

