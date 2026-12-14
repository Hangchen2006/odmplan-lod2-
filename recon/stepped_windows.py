"""Rectify partially visible stepped walls using the original camera poses."""
import cv2
import numpy as np

from .photo_windows import _cam_pose, _project, _load_by_name
from .windows import edge_key


def observe(cameras, directory, building):
    from .lod_detail import _ccw
    ring = _ccw(building.footprint_xz)
    scale = 50
    height = building.eaves_y - building.ground_y
    walls = {}
    for a,b in zip(ring,np.roll(ring,-1,axis=0)):
        length = np.linalg.norm(b-a)
        if length < 2.5 or a[0]-b[0] < .95*length:
            continue
        rows,cols = np.indices((round(height*scale), round(length*scale)))
        coords = a + (cols.ravel()/scale/length)[:,None]*(b-a)
        points = np.column_stack((coords[:,0],building.eaves_y-rows.ravel()/scale,coords[:,1]))
        walls[edge_key(a,b)] = (a, b, points, rows.shape, [])
    for cam in cameras:
        pose = _cam_pose(cam)
        if pose is None:
            continue
        K,R,t,k,w,h = pose
        center = -R.T@t
        image = None
        for key,(a,b,points,shape,views) in walls.items():
            delta = center[[0,1]]*[1,-1]-(a+b)/2
            if delta[1] < .42*np.linalg.norm(delta):
                continue
            uv,d = _project(K,R,t,k,points)
            valid = (d>.5)&(uv[:,0]>1)&(uv[:,0]<w-2)&(uv[:,1]>1)&(uv[:,1]<h-2)
            if valid.mean()<.28:
                continue
            if image is None:
                image = _load_by_name(directory,cam['name'])
                if image is None:
                    break
            uv[~valid]=-1
            uv *= [image.shape[1]/w,image.shape[0]/h]
            patch = cv2.remap(image,uv.reshape(*shape,2).astype('f'),None,cv2.INTER_LINEAR)
            gray = cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
            ok = valid.reshape(shape)
            mask = (ok & (gray<110)).astype('uint8')
            mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,5),'uint8'))
            mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,8),'uint8'))
            boxes=[]
            for x,y,ww,hh,area in cv2.connectedComponentsWithStats(mask)[2][1:]:
                if not (.7<ww/scale<3.6 and 1<hh/scale<2.15 and area>.57*ww*hh):
                    continue
                if min(x,y,shape[1]-x-ww,shape[0]-y-hh)<3:
                    continue
                if not ok[y-2:y+hh+2,x-2:x+ww+2].all():
                    continue
                boxes.append(((x+ww/2)/scale,height-(y+hh/2)/scale,ww/scale,hh/scale))
            views.append((cam['name'],boxes,np.where(ok,gray,np.nan).astype('f')))
    return {key:v[-1] for key,v in walls.items()}



def paired_spans(images, rows, scale):
    """Keep only coincident dark runs with independent evidence on both floors."""
    import warnings
    masks = []
    for row in rows:
        half = round(.42*scale)
        if row < half or row + half > images.shape[1]:
            return []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            lines = np.nanmedian(images[:,row-half:row+half], axis=1)
            typical = np.nanmedian(lines, axis=0)
        masks.append((typical<115) & ((lines<125).sum(axis=0)>=2))
    both = np.logical_and.reduce(masks)[None,:].astype("uint8")
    both = cv2.morphologyEx(both,cv2.MORPH_CLOSE,np.ones((1,9),"uint8"))
    spans=[]
    for x,_,width,_,_ in cv2.connectedComponentsWithStats(both)[2][1:]:
        if .70 <= width/scale <= 3.6:
            start=max(.10,x/scale)
            end=min((x+width)/scale,images.shape[-1]/scale-.10)
            spans.append(((start+end)/2,end-start))
    return spans


def detect_rows(cameras, directory, building, log=None):
    """Use a fully visible vertical pair to locate rows in partially occluded views."""
    from .photo_windows import _confirmed_windows
    observations=observe(cameras,directory,building)
    boxes={}
    for key,views in observations.items():
        confirmed=_confirmed_windows([v[1] for v in views])
        for lower in confirmed:
            for upper in confirmed:
                if (abs(lower[0]-upper[0])<.25 and abs(lower[2]-upper[2])<.30
                        and 2.3<upper[1]-lower[1]<4.2 and lower[1]-lower[3]/2>.5):
                    boxes.setdefault(key,[]).extend([lower,upper])
    if not boxes:
        return {}
    ref=max(boxes.values(),key=lambda b:b[0][2])
    height=building.eaves_y-building.ground_y
    rows=[round((height-r[1])*50) for r in ref[:2]]
    for key,views in observations.items():
        if key in boxes or len(views)<2:
            continue
        spans=paired_spans(np.stack([v[2] for v in views]),rows,50)
        if spans:
            boxes[key]=[(u,y,w,h) for u,w in spans for _,y,_,h in ref[:2]]
    if log:
        for key,values in boxes.items():
            log(f"立面多视复核 {key}，{len(observations[key])} 张，窗中心及宽高 {np.round(values,3).tolist()}")
    return boxes
