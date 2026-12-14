"""Evidence-guided side elevations for the frozen factory V2 candidate."""
from pathlib import Path
import json

import cv2
import numpy as np
import shapely as sh
from shapely.geometry import box

from tools.factory_roof_candidate import BASE, OUT as V2, export, read_obj, viewer, preview, materials
from tools.preview_mesh import render

OUT = Path("output/factory_v3")
# Manual picks on the registered strips, in metres south of V1's north edge.
EAST_TOP = [-45.1, -39.3, -35.5, -31.5, -27.3, -23.1, -19, -14.5, -8.7, -4.5,
            -.5, 4, 9.8, 14, 17.9, 23, 29.4, 34, 38.6, 43.6, 48.5, 52.8,
            58.5, 62.8, 67.8, 72.8, 77.1]
EAST_LOW = [29.4, 34, 38.6, 48.5, 52.8, 58.5, 62.8, 72.8, 77.1]
WEST_TOP = [10, 14, 18.1, 23.1, 33.7, 43.5, 47.5, 52.6, 58.3, 67.5]
CANOPIES = [-27.3, -8.7, 9.8, 23, 43.6, 67.8]
PLANES = {"east": -2.32, "west": 155.55}


def construct():
    source = read_obj(V2 / "model_detailed.obj")
    record = json.loads((BASE / "facade_evidence/openings.json").read_text())[0]
    x, z = record["start_xz"]
    ex, ez = (np.array(record["end_xz"]) - [x, z]) / 87
    origin = np.array([x, record["ground_y"], z])
    axes = np.array([[ex, 0, ez], [0, 1, 0], [-ez, 0, ex]])
    groups = {}
    for key, faces in source.items():
        if key in ("glass", "reveal", "door"):
            continue
        local = (faces-origin) @ axes.T
        if key == "trim":
            faces = faces[local[:, :, 0].mean(1) > 89]
        if key in ("wall", "roof"):
            w = local[:, :, 2]
            if key == "wall":
                outer = (abs(w).max(1) < .001) | (abs(w-156).max(1) < .001)
                local = local[~outer]
                w = local[:, :, 2]
            for old, new in [(0, -2.32), (.2, -2.12), (155.8, 155.35), (156, 155.55)]:
                w[abs(w-old) < .001] = new
            faces = local @ axes + origin
        groups[key] = list(faces)

    schedule = []
    for side, plane in PLANES.items():
        sign = -1 if side == "east" else 1
        rows = []
        def opening(kind, center, width, bottom, top):
            bounds = [center-width/2, bottom, center+width/2, top]
            rows.append((kind, bounds))
            schedule.append(dict(side=side, kind=kind, bounds=bounds, center_s=center))

        for center in EAST_TOP if side == "east" else WEST_TOP:
            opening("window", center, 1.64, 6.65, 9.56)
        for center in EAST_LOW if side == "east" else [71.9]:
            opening("window", center, 1.64, 2.72, 5.66)
        if side == "east":
            opening("shutter", 82.73, 4.71, 1.158, 5.703)
            for center in (43.6, 67.8):
                opening("recess", center, 4.2, .55, 5.42)

        def emit(material, corners, normal):
            a = np.asarray(corners)
            if np.cross(a[1]-a[0], a[2]-a[0]) @ normal < 0:
                a = a[::-1]
            v = a @ axes + origin
            groups.setdefault(material, []).append(v[:3])
            if len(v) == 4:
                groups[material].append(v[[0, 2, 3]])

        def face(material, bounds, offset):
            l, b, r, t = bounds
            depth = plane + offset*sign
            emit(material, [(l,b,depth), (r,b,depth), (r,t,depth), (l,t,depth)], (0,0,sign))

        def shell(material, bounds, start, end, inward=False):
            l, b, r, t = bounds
            za, zb = plane+start*sign, plane+end*sign
            d = -1 if inward else 1
            for u, n in [(l,-d), (r,d)]:
                emit(material, [(u,b,za),(u,t,za),(u,t,zb),(u,b,zb)], (n,0,0))
            for h, n in [(b,-d), (t,d)]:
                emit(material, [(l,h,za),(r,h,za),(r,h,zb),(l,h,zb)], (0,n,0))

        holes = [box(*bounds) for _, bounds in rows]
        outline = box(-47.2, -.258025, 87, 13.54)
        surface = outline.difference(sh.union_all(holes))
        assert abs(surface.area + sum(h.area for h in holes) - outline.area) < 1e-6
        triangles = sh.constrained_delaunay_triangles(surface).geoms
        assert abs(sum(tri.area for tri in triangles)-surface.area) < 1e-6
        for tri in triangles:
            emit("wall", [(u,h,plane) for u,h in list(tri.exterior.coords)[:3]], (0,0,sign))

        for kind, bounds in rows:
            l,b,r,t = bounds
            depth = -.65 if kind == "recess" else -.14
            shell("reveal", bounds, 0, depth, True)
            if kind != "window":
                face("door" if kind == "shutter" else "wall_b3", bounds, depth)
                continue
            face("glass", bounds, depth)
            mid = (l+r)/2
            rail = (t+b)/2
            for frame in [(l,b,r,b+.08),(l,t-.08,r,t),(l,b+.08,l+.08,t-.08),
                          (r-.08,b+.08,r,t-.08),(mid-.025,b+.08,mid+.025,t-.08),
                          (l+.08,rail-.03,mid-.025,rail+.03),(mid+.025,rail-.03,r-.08,rail+.03)]:
                face("trim", frame, -.06)
                shell("trim", frame, -.14, -.06)
        if side == "east":
            for center in CANOPIES:
                bounds = [center-2.75,5.7,center+2.75,5.93]
                shell("roof_b2", bounds, 0, 2.8)
                face("trim", bounds, 2.8)
            for h in [6.1, 10.36]:
                bounds = [-42.6,h,79.9,h+.35]
                face("wall_b1", bounds, .04)
                shell("wall_b1", bounds, 0, .04)
    return {k: np.array(v) for k,v in groups.items()}, schedule, origin, axes


def elevation(groups, origin, axes, side):
    colors, vertices = [], []
    palette = materials()
    for key, faces in groups.items():
        v = (faces-origin) @ axes.T
        w = v[:,:,2].mean(1)
        selected = v[(abs(w-PLANES[side]) < 4) & (v[:,:,0].mean(1) < 88)]
        vertices.extend(selected.reshape(-1,3))
        colors.extend(np.tile(palette[key], (len(selected)*3, 1)))
    vertices = np.asarray(vertices)
    # Compress depth for a nearly orthographic check of alignment.
    vertices[:,2] = (vertices[:,2]-PLANES[side])*.08
    frame = np.array([[-47.2,0,0],[87,13.54,0]])
    img = render(vertices,np.arange(len(vertices)).reshape(-1,3),colors,
                 az=-90 if side=="east" else 90,el=0,size=2200,fov=8,frame_from=frame)
    return img[965:1235]


def main():
    groups, schedule, origin, axes = construct()
    result = export(groups, OUT)
    original = read_obj(V2/"model_detailed.obj")
    for name in ("wall_b4","roof_b4","glass_b4","reveal_b4","pavement","grass"):
        np.testing.assert_array_equal(original[name],result[name])
    roof = np.concatenate([result[k] for k in ("roof","roof_b1","roof_b2","roof_b3")])
    roof = roof[roof[:,:,1].min(1) > origin[1]+10]
    proj = sh.union_all([sh.Polygon(v[:,[0,2]]) for v in roof])
    assert abs(proj.area-(157.87-.4)*(134.2-.4)) < .005
    assert len(result["glass"]) == 2*sum(r["kind"]=="window" for r in schedule)
    viewer(result, OUT)
    frame = np.concatenate([result["wall"],result["wall_b4"]]).reshape(-1,3)
    frame = (frame-frame.mean(0))*1.12+frame.mean(0)
    preview(result,"after.png",frame,OUT)
    with np.load(OUT/"viewer_data.npz") as data:
        np.testing.assert_allclose(data["mesh_vertices"][data["mesh_triangles"]],
                                   np.concatenate(list(result.values())), atol=1e-5)
        assert np.isfinite(data["mesh_normals"]).all()
    photo = [cv2.imread(str(OUT/"evidence"/name))[:300] for name in
             ("east44.jpg", "east0.jpg", "east-47.jpg")]
    strip = np.hstack([photo[0][:,100:960],photo[1][:,80:960],photo[2][:,20:960]])
    check = elevation(result,origin,axes,"east")[:,55:2145]
    compare = np.vstack([strip,cv2.resize(check,(strip.shape[1],346))])
    cv2.imwrite(str(OUT/"east_check.jpg"),cv2.resize(compare,(1340,323),interpolation=cv2.INTER_AREA))
    img = np.vstack([elevation(result,origin,axes,s) for s in PLANES])
    cv2.imwrite(str(OUT/"elevations.png"),img)
    cv2.imwrite(str(OUT/"small.png"),cv2.resize(img,(1100,270),interpolation=cv2.INTER_AREA))
    summary = dict(planes=PLANES,canopies=CANOPIES,main_openings=schedule,
                   neighbor_windows=len(result["glass_b4"])//2,triangles=sum(map(len,result.values())))
    (OUT/"measurements.json").write_text(json.dumps(summary,indent=2))
    print(len(schedule),summary["triangles"])


if __name__=="__main__":
    main()

