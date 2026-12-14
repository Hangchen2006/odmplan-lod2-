"""Verify repeated industrial windows on measured, rectified side walls."""


import cv2
import numpy as np

from . import lod2_ortho_tex as ortho

PPM = 20


def candidates(image, visible, height, fraction=.51):
    """Return dark vertical frames with bright jambs on a light industrial wall."""
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if visible.sum() < 20*PPM**2:
        return []
    level = np.percentile(grey[visible], 74)
    if level < 125:
        return []
    dark = (grey < min(level*fraction,127)) & visible
    # Remove continuous horizontal cladding joints before closing the pane grid.
    joint = cv2.morphologyEx(dark.astype('uint8'),cv2.MORPH_OPEN,np.ones((1,60),'uint8'))
    mask = cv2.morphologyEx((dark & (joint==0)).astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),'uint8'))
    _,_,stats,_ = cv2.connectedComponentsWithStats(mask)
    found = []
    for x,y,w,h,area in stats[1:]:
        if not (.85*PPM<w<2.65*PPM and 1.8*PPM<h<3.65*PPM and .35<w/h<.86):
            continue
        if min(x,y,grey.shape[1]-x-w,grey.shape[0]-y-h)<6 or area<.75*w*h:
            continue
        if not visible[y-5:y+h+5,x-5:x+w+5].all():
            continue
        box = grey[y:y+h,x:x+w]
        surround = [grey[y:y+h,x-5:x],grey[y:y+h,x+w:x+w+5],
                    grey[y-5:y,x:x+w],grey[y+h:y+h+5,x:x+w]]
        contrast = min(np.median(p) for p in surround)-np.median(box)
        if contrast<27 or dark[y:y+h,x:x+w].mean()<.66:
            continue
        bounds = np.array([x/PPM,height-(y+h)/PPM,(x+w)/PPM,height-y/PPM])
        if bounds[1] < 1.0:
            continue
        found.append((bounds,[int(x),int(y),int(x+w),int(y+h)],float(contrast)))
    return found


def consensus(detections, existing):
    """Require a second camera, agreement in size and a row of at least three."""
    from .industrial_facades import _iou
    records = []
    for bounds,center,view in sorted(detections,key=lambda item:-item[2]['contrast']):
        if any(_iou(bounds,p[0])>.4 for p in records):
            continue
        matches = {view['image']:(bounds,view)}
        for other,camera,source in detections:
            if (source['image'] not in matches and np.linalg.norm(center-camera)>2
                    and _iou(bounds,other)>.60):
                matches[source['image']] = (other,source)
        if len(matches)>=2:
            merged = np.median([b for b,v in matches.values()],axis=0)
            records.append((merged,[v for b,v in matches.values()]))
    result = []
    for bounds,views in records:
        w,h = bounds[2:]-bounds[:2]
        peers = [b for b,_ in records if abs(b[1]-bounds[1])<.32
                 and np.all(abs((b[2:]-b[:2])/[w,h]-1)<.22)]
        # Trees may leave only one complete frame in a pair of photographs.
        # Count already confirmed neighbours on this wall, never extrapolate.
        anchors = [p["bounds"] for p in existing if p.get("kind") == "window"
                   and not p.get("partial") and len({v["image"] for v in p.get("views", [])}) >= 2]
        nearby = [a for a in anchors if abs(a[1]-bounds[1]) < .32
                  and abs(a[3]-bounds[3]) < .35 and abs(a[0]-bounds[0]) < 12*w
                  and np.all(abs((np.subtract(a[2:],a[:2]))/[w,h]-1) < .22)]
        if len(peers)<3 and (len(nearby)<2 or min(v["contrast"] for v in views)<50):
            continue
        if any(np.all(np.minimum(bounds[2:],p['bounds'][2:]) >
                      np.maximum(bounds[:2],p['bounds'][:2])-.05) for p in existing+result):
            continue
        result.append(dict(kind='window',bounds=bounds.tolist(),observed_bounds=bounds.tolist(),
                           views=views,method='repeated_frame'))
    return result


def glass_color(openings, cameras):
    """Use the interior of confirmed panes on the measured wall plane."""
    from collections import defaultdict
    from .industrial_facades import _camera_center
    from .lod_materials import _consensus
    samples = defaultdict(list)
    for (owner, _), rows in openings.items():
        if owner != 0:
            continue
        for row in rows:
            for view in row.get('views', []):
                if row['kind'] == 'window' and 'pane_rgb' in view:
                    samples[view['image']].append(view['pane_rgb'])
    views = [(cam['name'], _camera_center(cam), np.median(samples[cam['name']], axis=0))
             for cam in cameras if len(samples[cam['name']]) >= 2]
    rgb, sources = _consensus(views)
    if sources:
        return dict(rgb=rgb.tolist(), views=len(views), sources=sources,
                    source='photos', method='rectified_panes')


def recover(building, cameras, rotation, image_dir, directory, offsets, openings, cancel=None,
            *, canopies=None, gradients=None):
    from .industrial_awnings import front_edges, stereo_canopies
    from .industrial_parallax import estimate_plane, recover_lips, check_apertures
    from .industrial_facades import _camera_center
    from .industrial_rows import dominant_row, lower_jambs, recover_row
    from .lod_detail import _ccw
    ring = _ccw(building.footprint_xz)
    height = building.eaves_y-building.ground_y
    counts = {}
    for ei,(a,b) in enumerate(zip(ring,np.roll(ring,-1,axis=0))):
        length = np.linalg.norm(b-a)
        unit = (b-a)/length
        if abs(unit@building.span_roof.axes[0])<.999:
            continue
        key = (0,ei)
        outside = np.array([unit[1],-unit[0]])
        offset = offsets.get(key,0.)
        start = a+outside*offset
        if key in (gradients or {}):
            # Only the sampling plane moves. The exported facade stays on
            # the regularized building, just as for a constant inset.
            shift, slope = gradients[key]
            start = a+outside*shift
            unit = (unit+slope*outside)/np.hypot(1,slope)
            outside = np.array([unit[1],-unit[0]])
            offset = 0.
        normal = np.array([outside[0],0.,outside[1]])@rotation
        mid = (a+b)/2
        midpoint = np.array([mid[0],building.ground_y+height/2,mid[1]])@rotation
        ranked = []
        oblique = []
        for i,camera in enumerate(cameras):
            center = _camera_center(camera)
            delta = center-midpoint
            distance = np.linalg.norm(delta)
            frontal = delta@normal/max(distance,1.)
            if frontal>.24:
                ranked.append((frontal/distance,i))
            elif frontal > .10:
                oblique.append((frontal/distance,i))
        xx,yy = np.meshgrid((np.arange(round(length*PPM))+.5)/PPM,
                             height-(np.arange(round(height*PPM))+.5)/PPM)
        xz = start+xx.reshape(-1,1)*unit
        world = np.insert(xz,1,building.ground_y+yy.ravel(),axis=1)@rotation
        records = []
        row = dominant_row(openings.get(key, []))
        projected = []
        lips = []
        planes, checks, approaches = {}, {}, []
        primary = sorted(ranked,reverse=True)[:24]
        extra = sorted(oblique,reverse=True)[:5] if row is not None and canopies is not None else []
        for rank,i in primary+extra:
            if cancel is not None and cancel.is_set():
                raise RuntimeError("用户取消")
            supplemental = (rank, i) in extra
            if supplemental and len(planes) < 2:
                break
            camera = cameras[i]
            u,v,z,ok = ortho.project_points(world,camera)
            visible = (ok & (u>6)&(v>6)&(u<camera['width']-6)&(v<camera['height']-6)).reshape(xx.shape)
            if visible.mean()<.12:
                continue
            path = ortho.resolve_image_path(image_dir,camera['name'])
            raw = ortho._imread_rgb(path) if path else None
            if raw is None:
                continue
            image = cv2.remap(raw,(u*raw.shape[1]/camera['width']).reshape(xx.shape).astype('f'),
                              (v*raw.shape[0]/camera['height']).reshape(xx.shape).astype('f'),
                              cv2.INTER_LINEAR)
            high = candidates(image,visible,height,.65)
            boxes = candidates(image,visible,height) + high
            tile = f'frame_{ei}_{i:04}'
            edges = []
            if row is not None:
                center = _camera_center(camera) @ rotation.T
                delta = center[[0,2]]-start
                station = np.array([delta@unit, center[1]-building.ground_y, delta@outside])
                if canopies is not None:
                    plane = estimate_plane(high, station, row, length)
                    if plane is not None:
                        planes[camera["name"]] = plane
                    if supplemental and plane is None:
                        continue
                    # The lip may project below the nominal wall on very oblique
                    # views. Extend the sampling plane, never the building.
                    pad = round((3*row.height if supplemental else .6)*PPM)
                    below = (world[-xx.shape[1]:][None,:,:] -
                             np.arange(1,pad+1)[:,None,None]/PPM * rotation[1])
                    pu,pv,_,good = ortho.project_points(below.reshape(-1,3),camera)
                    extra_valid = (good & (pu>6)&(pv>6)&(pu<camera['width']-6)
                                   &(pv<camera['height']-6)).reshape(pad,-1)
                    extension = cv2.remap(raw,(pu*raw.shape[1]/camera['width']).reshape(pad,-1).astype('f'),
                                          (pv*raw.shape[0]/camera['height']).reshape(pad,-1).astype('f'),
                                          cv2.INTER_LINEAR)
                    extended = np.vstack((image,extension))
                    mask = np.vstack((visible,extra_valid))
                    if supplemental:
                        checks[camera["name"]] = (extended,mask,tile)
                        continue
                    approaches.append((extended,mask,station,camera["name"],tile))
                    edges = list(front_edges(image, visible, height, PPM, station,
                                             camera["name"], tile))
            if not boxes and not edges:
                continue
            ok,jpeg = cv2.imencode('.jpg',image[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,94])
            if not ok:
                continue
            jpeg.tofile(directory/(tile+'.jpg'))
            lips.extend(edges)
            for bounds,box,contrast in boxes:
                x0,y0,x1,y1 = box
                pane = image[y0+4:y1-4, x0+4:x1-4]
                rgb = np.median(pane.reshape(-1,3), axis=0).round().astype(int)
                view = dict(image=camera['name'],tile=tile,box_px=box,contrast=contrast,
                            pane_rgb=rgb.tolist())
                records.append((bounds,_camera_center(camera),view))
                if row is not None:
                    lower = lower_jambs(image, visible, box, PPM)
                    projected.append((bounds, station, dict(view, lower=lower) if lower else view))
        recovered = consensus(records,list(openings.get(key,[])))
        if row is not None:
            recovered.extend(recover_row(row, projected, list(openings.get(key, []))+recovered,
                                         length, PPM))
        if recovered:
            openings.setdefault(key,[]).extend(recovered)
        if lips:
            roofs = stereo_canopies(lips, row, length)
            roofs += recover_lips(lips, planes, checks, row, length, height, PPM, roofs)
            for cap in roofs:
                cap["depth_m"] += offset
                l, btm, r, top = cap["bounds"]
                if cap["depth_m"] < .5 or any(
                        p["kind"] == "window" and p["bounds"][0] < r and p["bounds"][2] > l
                        and p["bounds"][1] < top and p["bounds"][3] > btm
                        for p in openings.get(key, [])):
                    continue
                canopies.setdefault(key, []).append(cap)
                if "row_planes" in cap:
                    proof = cap["views"][-1]
                    image = checks[proof["image"]][0]
                    cv2.imencode(".jpg", image[:,:,::-1], [cv2.IMWRITE_JPEG_QUALITY,94])[1].tofile(
                        directory/(proof["tile"]+".jpg"))
            check_apertures(canopies.get(key, []), openings.get(key, []), approaches,
                            height, PPM, directory)
        counts[ei] = (len(records),len(recovered))
    return counts


